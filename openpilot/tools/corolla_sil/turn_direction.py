"""Desktop only: cross-check countdown association with sampled synthetic arrow pixels."""
import argparse
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import turn_agreement as ag
from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_remaining as tr
from openpilot.tools.corolla_sil.road_eval import write

MODES = ("prior", "pair", "hold")
GAPS = {f"gap{i:02d}": i / 10. for i in range(6, 25, 3)}
LOSSES = ("none", "one", "late", "three", "switch", "double", "drift", *GAPS)
SHAPE = (24, 84)


@dataclass(frozen=True)
class View(ag.Panel):
  pixels: bytes
  centers: tuple[int, ...]


@cache
def render(phase: int, reverse: bool, effect: str) -> bytes:
  """World only. Two physical directions at one junction, plus a distant decoy."""
  y, x = np.indices((24, 24))
  x = x - (-1, 0, 1, 0)[phase]
  y = y - (0, 1, 0, -1)[phase]
  up = (((2 <= y) & (y <= 10) & (abs(x - 12) <= y - 2))
        | ((abs(x - 12) <= 2) & (9 <= y) & (y <= 20)))
  left = (((2 <= x) & (x <= 10) & (abs(y - 12) <= x - 2))
          | ((abs(y - 12) <= 2) & (9 <= x) & (x <= 20)))
  strip = np.zeros(SHAPE, dtype=np.uint8)
  local = (left, up) if reverse else (up, left)
  for i, arrow in enumerate((*local, left)):
    if effect == "dark":
      continue
    if effect == "mixed" and i < 2:
      arrow = up | left
    strip[:, 2 + i * 28:26 + i * 28] = arrow * 185
  row, col = np.indices(SHAPE)
  return (strip + (row * 13 + col * 7 + phase * 11) % 37).astype(np.uint8).tobytes()


def image(panel: ag.Panel, d: float, start: float, reverse: bool, scene: str) -> View:
  """Attach horizontal number coordinates before the original transport queue.

  The fixture orders local readings straight then left, omitting unreadable
  numbers. Assign positions from physical slots, never from semantic tags.
  """
  phase = panel.stamp // 3 % 4
  age = panel.stamp / 10. - start
  drop = ((scene == "one" and 1.5 <= age < 1.8) or (scene == "late" and 2.4 <= age < 2.7)
          or (scene == "three" and 1.5 <= age < 2.4) or (scene in GAPS and GAPS[scene] <= age < GAPS[scene] + .6))
  effect = "dark" if drop or scene == "none" else "mixed" if scene == "double" else "lit"
  swap = scene == "swap" or (scene == "switch" and 2.4 <= age < 2.7)
  slots = (42, 14) if reverse != swap else (14, 42)
  centers = []
  for i, lamp in enumerate(panel.lamps):
    x = slots[i] if 3. <= tc.CORNER - d <= 32. and lamp.station < tc.CORNER + 6. else 70
    centers.append(x + (1, 0, -1, 0)[phase] + (6 if scene == "drift" and x < 70 else 0))
  return View(panel.stamp, panel.lamps, render(phase, reverse, effect), tuple(centers))


def direction(pixels: bytes, center: int) -> str:
  """A crude bright-pixel rule on the crop associated with one number."""
  if len(pixels) != SHAPE[0] * SHAPE[1] or not 12 <= center <= SHAPE[1] - 12:
    raise ValueError("Invalid crop")
  crop = np.frombuffer(pixels, np.uint8).reshape(SHAPE)[:, center - 12:center + 12] >= 128
  y, x = np.where(crop)
  if len(x) < 10:
    return "dark"
  horizontal, vertical = x.std(), y.std()
  if max(horizontal, vertical) <= 1.25 * min(horizontal, vertical):
    return "unclear"
  axis = x if horizontal > vertical else y
  if np.count_nonzero(axis == axis.min()) >= np.count_nonzero(axis == axis.max()):
    return "unclear"
  return "left" if horizontal > vertical else "up"


def inspect(frame: View, station: float) -> tuple[str, int]:
  selected = [x for x, m in zip(frame.centers, frame.lamps, strict=True)
              if m.direction == "left" and abs(m.station - station) <= 2. and m.trusted and m.seconds > 0]
  if len(selected) != 1:
    return "unclear", -1
  return direction(frame.pixels, selected[0]), selected[0]


class Check(ag.Agreement):
  """Always run every inherited veto before considering the added pixel evidence."""
  def __init__(self, speed, capture, report, arm, mode):
    super().__init__(speed, capture, report, arm)
    self.mode = mode
    self.anchor: int | None = None
    self.confirmed: int | None = None
    self.notice: tuple[int, str] | None = None

  def assess(self, tick: int, station: float, restarting: bool) -> str:
    old, new = self.frames
    if not isinstance(old, View) or not isinstance(new, View) or new.stamp - old.stamp != 3 or not 2 <= tick - new.stamp <= 4:
      return "invalid"
    a, x = inspect(old, station)
    b, y = inspect(new, station)
    if restarting or self.mode == "pair":
      if a != "left" or b != "left":
        return b if b != "left" else a
      if abs(x - y) > 2:
        return "jump"
    elif self.anchor is None or abs(y - self.anchor) > 2:
      return "jump"
    elif b != "left":
      if b == "dark" and self.confirmed is not None and tick - self.confirmed <= 7:
        return "hold"
      return b
    self.confirmed = new.stamp
    if restarting:
      self.anchor = y
    return "left"

  def act(self, tick: int, speed: float, station: float) -> str:
    stop, release, predicted = self.stop, self.release, self.predicted
    action = super().act(tick, speed, station)
    if self.mode == "prior" or action != "go" or stop is None:
      return action
    result = self.assess(tick, station, True)
    if result == "left":
      return action
    if self.notice is None:
      self.notice = tick, result
    self.stop, self.release, self.predicted = stop, release, predicted
    self.allow, self.check = None, None
    return "handoff" if tick - stop >= 60 else "brake"

  def receive(self, tick: int) -> None:
    super().receive(tick)
    if (self.mode != "prior" and self.station is not None and self.allow is not None and self.allow == self.release
        and self.motion.distance + tc.RADIUS + 1. < self.station):
      result = self.assess(tick, self.station, False)
      if result != "left" and self.notice is None:
        self.notice = tick, result
      if result not in ("left", "hold"):
        self.reason = result
        self.withdrawal = self.snapshot()
        self.cancel, self.allow, self.check = tick, None, None
        self.until = tick + self.hold


def replay(v: float, road: str, scene: str, offset: float | None, fault: str, view: str, arm: str, mode: str) -> dict:
  if arm not in ag.EXTRA or mode not in MODES or view not in (*LOSSES, "swap", "lit"):
    raise ValueError("Unsupported direction trial")
  observe = ag.observe
  gates = []

  def frames(stamp, d, start, scheduled, kind):
    return image(observe(stamp, d, start, scheduled, kind), d, start, road == "later", view)

  def gate(*args):
    obj = Check(*args, mode)
    gates.append(obj)
    return obj

  with patch.dict(tr.SCHEDULES, ag.CUTS), patch.object(ag, "observe", frames), patch.object(ag, "Agreement", gate):
    row = ag.replay(v, road, scene, offset, fault, arm)
  instance, = gates
  tick, reason = instance.notice or (None, "")
  return {"v": v, "road": road, "scene": scene, "offset": offset, "fault": fault, "view": view, "arm": arm, "mode": mode,
          "notice_s": tc.ts.seconds(tick), "notice": reason,
          **{k: row[k] for k in ("outcome", "release_s", "withdraw_s", "cause", "entry_s", "color", "margin_m", "past_m", "contact_s")}}


def settings():
  for scene in ("rolling", "long"):
    for offset in (None, *tc.OFFSETS):
      yield scene, offset, "ok", "lit"
  for scene in ("brief", "long", *ag.CUTS):
    for offset in tr.SUBSET if scene == "brief" else (None,):
      yield scene, offset, "alias", "lit"
    yield scene, None, "alias", "swap"
  for offset in tr.SUBSET:
    yield "brief", offset, "shared", "lit"
  for view in LOSSES:
    yield "long", None, "ok", view
  for fault in ("ghost", "blink"):
    yield "long", None, fault, "lit"


def cases():
  for v, road, conditions, arm, mode in product((3., 4.), tc.ty.ROADS, settings(), ag.EXTRA, MODES):
    yield replay(v, road, *conditions, arm, mode)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
