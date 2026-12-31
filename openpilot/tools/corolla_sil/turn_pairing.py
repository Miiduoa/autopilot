"""Desktop-only audit of left-arrow and numeric readout association on a common image."""
import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import ceil
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import turn_agreement as ag
from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_direction as td
from openpilot.tools.corolla_sil import turn_remaining as tr
from openpilot.tools.corolla_sil.road_eval import write

METHODS = ("prior", "local", "unique")
STRESS = ("equal", "cover", "blank", "early", "late", "broken")
DIGITS = ("abcdef", "bc", "abdeg", "abcdg", "bcfg", "acdfg", "acdefg", "abc", "abcdefg", "abcdfg")
# Coordinates relative to each digit. a,b,c,d,e,f,g are standard seven-segment names.
TAPS = ((0, 3), (4, 7), (4, 15), (0, 19), (-4, 15), (-4, 7), (0, 11))
HEIGHT, WIDTH = td.SHAPE


@dataclass(frozen=True)
class Board(td.View):
  sheet: bytes


@lru_cache(maxsize=512)
def digits(values: tuple[int, int, int], phase: int, broken: int = -1) -> bytes:
  """World-side number row. Zero is an unlit field, positive counts have two digits."""
  if any(not 0 <= v <= 99 for v in values):
    raise ValueError("Two digits only")
  row, col = np.indices(td.SHAPE)
  pixels = ((7 * row + 19 * col + 13 * phase) % 38).astype(np.uint8)
  for i, value in enumerate(values):
    if not value:
      continue
    for dx, number in zip((-6, 6), divmod(value, 10), strict=True):
      for segment in DIGITS[number]:
        if broken == i and dx == 6 and segment == "a":
          continue
        x, y = TAPS[ord(segment) - ord("a")]
        x += 14 + 28 * i + dx
        y += (0, 1, 0, -1)[phase]
        w, h = (3, 1) if segment in "adg" else (1, 2)
        pixels[y-h:y+h+1, x-w:x+w+1] += 180
  return pixels.tobytes()


def attach(frame: td.View, start: float, end: float, reverse: bool, fault: str, effect: str) -> Board:
  """Only the simulator knows the plans. Never render numbers from decoded lamp labels."""
  t = frame.stamp / 10.
  age = t - start
  left_end = start + 6. if fault == "shared" and age < 1.5 else end

  def number(until):
    return max(0, ceil(until - t - 1e-8)) if age >= 0 else 0

  left, straight, distant = number(left_end), number(end + 3.), number(end + 5.)
  lamps = frame.lamps
  if effect == "equal":
    straight = left
    lamps = tuple(replace(m, seconds=left) if m.direction == "straight" else m for m in lamps)
  if effect == "echo":
    left = straight
  if effect == "cross":
    left, straight = straight, left
  if effect == "cover":
    straight = 0
  if effect == "blank" or (effect == "early" and 1.5 <= age < 1.8) or (effect == "late" and 2.4 <= age < 2.7):
    left = 0
  values = (left, straight, distant) if reverse else (straight, left, distant)
  lower = digits(values, frame.stamp // 3 % 4, int(not reverse) if effect == "broken" else -1)
  return Board(frame.stamp, lamps, frame.pixels, frame.centers, frame.pixels + lower)


@lru_cache(maxsize=1024)
def read_count(sheet: bytes, center: int) -> int | None:
  """Sample three pixel rows per segment at the claimed horizontal anchor."""
  if len(sheet) != HEIGHT * WIDTH * 2 or not 12 <= center <= WIDTH - 12:
    raise ValueError("Invalid board or anchor")
  pixels = np.frombuffer(sheet, np.uint8).reshape(HEIGHT * 2, WIDTH)[HEIGHT:]
  value = 0
  for dx in (-6, 6):
    active = "".join(segment for segment, (x, y) in zip("abcdefg", TAPS, strict=True)
                     if np.count_nonzero(pixels[y-1:y+2, center + dx + x] >= 128) >= 2)
    if active not in DIGITS:
      return None
    value = value * 10 + DIGITS.index(active)
  return value or None


def inspect(frame: Board, station: float) -> tuple[int, int | None, int | None]:
  selected = [(x, m.seconds) for x, m in zip(frame.centers, frame.lamps, strict=True)
              if m.direction == "left" and m.trusted and m.seconds > 0 and abs(m.station - station) <= 2.]
  if len(selected) != 1:
    raise ValueError("Prior display gate must run first")
  x, reported = selected[0]
  adjacent = [p for p in (x - 28, x + 28)
              if 12 <= p <= WIDTH - 12 and td.direction(frame.sheet[:HEIGHT * WIDTH], p) == "up"]
  peer = read_count(frame.sheet, adjacent[0]) if len(adjacent) == 1 else None
  return reported, read_count(frame.sheet, x), peer


class Pairing(td.Check):
  def __init__(self, *args, method: str):
    super().__init__(*args)
    self.pairing = method
    self.probe: tuple[int, int | None, int | None] | None = None

  def assess(self, tick: int, station: float, restarting: bool) -> str:
    reason = super().assess(tick, station, restarting)
    if self.pairing == "prior" or reason not in ("left", "hold"):
      return reason
    for frame in reversed(self.frames):
      assert isinstance(frame, Board)
      sample = inspect(frame, station)
      if self.probe is None:
        self.probe = sample
      reported, local, peer = sample
      if local is None:
        return "blank"
      if local != reported:
        return "wrong"
      if self.pairing == "unique" and (peer is None or peer == local):
        return "peer"
    return reason


def replay(v: float, road: str, scene: str, offset: float | None, fault: str, view: str, effect: str, arm: str, method: str) -> dict:
  if method not in METHODS or effect not in ("clear", "echo", "cross", *STRESS):
    raise ValueError("Invalid pairing experiment")
  plan, duration = {**tr.SCHEDULES, **ag.CUTS}[scene]
  image = td.image
  gates = []

  def board(panel, d, start, reverse, mode):
    end = (start if plan == "long" else tc.ty.LINE / v) + duration
    return attach(image(panel, d, start, reverse, mode), start, end, reverse, fault, effect)

  def make(*args):
    obj = Pairing(*args, method=method)
    gates.append(obj)
    return obj

  with patch.object(td, "Check", make), patch.object(td, "image", board):
    row = td.replay(v, road, scene, offset, fault, view, arm, "hold")
  gate, = gates
  reported, local, peer = gate.probe or (None, None, None)
  return {"v": v, "road": road, "scene": scene, "offset": offset, "fault": fault, "view": view, "effect": effect,
          "arm": arm, "method": method, "reported": reported, "local": local, "peer": peer,
          **{k: row[k] for k in ("outcome", "notice", "notice_s", "release_s", "withdraw_s", "cause", "entry_s", "color",
                                 "margin_m", "past_m", "contact_s")}}


def settings():
  for scene, offset in product(("rolling", "long"), (None, *tc.OFFSETS)):
    yield scene, offset, "ok", "lit", "clear"
  for scene, effect in product(("brief", *ag.CUTS, "long"), ("clear", "echo", "cross")):
    yield scene, None, "alias", "swap", effect
  for offset in tr.SUBSET:
    yield "brief", offset, "shared", "lit", "clear"
  yield "cut250", None, "alias", "lit", "clear"
  for view in ("gap12", "gap21"):
    yield "long", None, "ok", view, "clear"
  for effect in STRESS:
    yield "long", None, "ok", "lit", effect


def cases():
  for v, road, conditions, arm, method in product((3., 4.), tc.ty.ROADS, settings(), ag.EXTRA, METHODS):
    yield replay(v, road, *conditions, arm, method)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
