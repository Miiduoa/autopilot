"""Desktop audit of repeated countdowns at two spatially distinct synthetic junctions."""
import argparse
from collections import deque
from dataclasses import replace
from itertools import product
from math import ceil
from pathlib import Path
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_permutation as perm
from openpilot.tools.corolla_sil.road_eval import write

tp = perm.tp
POLICIES = ("prior", "exact", "lag")
NEAR = ("same", "close", "dark", "blink15", "blink24")
FAR = ("lag1", "lag4", "dark", "other")


def remote(frame: tp.Board, station: float) -> int | None:
  """Locate the distant display using its reported position, not a known pixel slot."""
  slots = [(x, m) for x, m in zip(frame.centers, frame.lamps, strict=True) if m.station >= station + 6.]
  if len(slots) != 1:
    return None
  x, label = slots[0]
  if not 12 <= x <= tp.WIDTH - 12 or not label.trusted or label.seconds <= 0 or tp.td.direction(frame.pixels, x) != "left":
    return None
  return label.seconds if tp.read_count(frame.sheet, x) == label.seconds else None


def check(older: int | None, old: int | None, new: int | None, own: tuple[int, int], peer: tuple[int, int]) -> str:
  if old is None or new is None:
    return "blind"
  if (old, new) in (own, peer):
    return "copy"
  if older is not None and (older, old) in (own, peer):
    return "delay"
  return ""


class Decoy(perm.Permutation):
  def __init__(self, *args, policy: str, **kwargs):
    super().__init__(*args, **kwargs)
    if self.rule != "watch" or policy not in POLICIES:
      raise ValueError("Expected original watch plus a valid comparison")
    self.policy_name = policy
    self.history: deque[tp.Board] = deque(maxlen=3)
    self.readings: tuple | None = None

  def receive(self, tick: int) -> None:
    # The original delivery queue appends to frames before calling receive.
    if self.frames and (not self.history or self.frames[-1].stamp != self.history[-1].stamp):
      latest = self.frames[-1]
      assert isinstance(latest, tp.Board)
      self.history.append(latest)
    super().receive(tick)

  def assess(self, tick: int, station: float, restarting: bool) -> str:
    original = super().assess(tick, station, restarting)
    if original not in ("left", "hold"):
      return original
    a, b = self.frames
    assert isinstance(a, tp.Board) and isinstance(b, tp.Board)
    _, x, y = tp.inspect(a, station)
    _, u, v = tp.inspect(b, station)
    assert x is not None and y is not None and u is not None and v is not None
    older = remote(self.history[0], station) if self.history and self.history[0].stamp == a.stamp - 3 else None
    old, new = remote(a, station), remote(b, station)
    reason = check(older, old, new, (x, u), (y, v))
    if self.readings is None:
      self.readings = tick / 10., x, u, y, v, older, old, new
    if self.policy_name == "prior" or (self.policy_name == "exact" and reason != "copy"):
      return original
    return reason or original


def alter(board: tp.Board, start: float, end: float, reverse: bool, variant: str) -> tp.Board:
  """Sensor fixture only. Change the third slot or the source of the near straight count."""
  if variant == "base":
    return board
  t = board.stamp / 10.
  age = t - start
  phase = board.stamp // 3 % 4
  values = [tp.read_count(board.sheet, x) or 0 for x in (14, 42, 70)]
  lamps = board.lamps
  if variant == "other":
    # Independent spurious count from outside the three visible slots.
    values[int(reverse)] = max(0, ceil(end + 8. - t - 1e-8)) if age >= 0 else 0
  elif variant in ("lag1", "lag4"):
    delay = int(variant[-1]) * .3
    values[int(reverse)] = max(0, ceil(end + 5. - (t - delay) - 1e-8)) if age >= delay else 0
  else:
    hidden = variant == "dark" or (variant == "blink15" and 1.5 <= age < 1.8) or (variant == "blink24" and 2.4 <= age < 2.7)
    if hidden:
      values[2] = 0
    elif variant in ("same", "close"):
      extra = 3. if variant == "same" else 2.7
      values[2] = max(0, ceil(end + extra - t - 1e-8)) if age >= 0 else 0
    lamps = tuple(replace(m, seconds=values[2], trusted=not hidden) if x > 55 else m
                  for m, x in zip(board.lamps, board.centers, strict=True))
  digits = tp.digits((values[0], values[1], values[2]), phase)
  return replace(board, lamps=lamps, sheet=board.pixels + digits)


def replay(v: float, road: str, scene: str, offset: float | None, group: str, mask: str, variant: str, arm: str, policy: str) -> dict:
  if variant != "base" and not ((group == "cross" and mask == "all" and variant in FAR) or (group == "ok" and variant in NEAR)):
    raise ValueError("Unexpected decoy fixture")
  parent, attr = (perm, "paired_image") if group in ("cross", "twin") else (tp, "attach")
  render = getattr(parent, attr)
  gates = []

  def draw(frame, start, end, reverse, *args):
    return alter(render(frame, start, end, reverse, *args), start, end, reverse, variant)

  def make(*args, **kwargs):
    gate = Decoy(*args, policy=policy, **kwargs)
    gates.append(gate)
    return gate

  with patch.object(parent, attr, draw), patch.object(perm, "Permutation", make):
    row = perm.replay(v, road, scene, offset, group, mask, arm, "watch")
  gate, = gates
  fields = ("probe_s", "left0", "left1", "peer0", "peer1", "far_prev", "far0", "far1")
  return {"v": v, "road": road, "scene": scene, "offset": offset, "group": group, "mask": mask, "variant": variant,
          "arm": arm, "policy": policy, **dict(zip(fields, gate.readings or (None,) * len(fields), strict=True)),
          **{k: row[k] for k in ("outcome", "notice", "notice_s", "release_s", "withdraw_s", "cause", "entry_s", "color",
                                 "margin_m", "past_m", "contact_s")}}


def settings():
  for scene, offset, group, mask in perm.settings():
    if mask != "none" or group not in ("cross", "twin") or (group == "cross" and scene in ("cut250", "long")):
      yield scene, offset, group, mask, "base"
  for variant in FAR:
    yield "cut250", None, "cross", "all", variant
  for variant in NEAR:
    yield "long", None, "ok", "none", variant


def cases():
  for v, road, conditions, arm, policy in product((3., 4.), tp.tc.ty.ROADS, settings(), tp.ag.EXTRA, POLICIES):
    yield replay(v, road, *conditions, arm, policy)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
