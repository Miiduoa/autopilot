"""Desktop-only test of treating both nearby countdowns as possible left-turn displays."""
import argparse
from dataclasses import replace
from itertools import product
from math import ceil
from pathlib import Path
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_pairing as tp
from openpilot.tools.corolla_sil.road_eval import write

RULES = ("prior", "launch", "watch")
SHORT = ("brief", *tp.ag.CUTS, "long")
MASKS = ("all", "12", "15", "21", "24")


def earliest(frames: tuple[tp.Board, ...], station: float, tick: int) -> int | None:
  """Earliest of the lower endpoints compatible with two reports for each fixed slot."""
  if len(frames) != 2 or frames[1].stamp - frames[0].stamp != 3 or not 2 <= tick - frames[1].stamp <= 4:
    return None
  ends = []
  for frame in frames:
    _, own, peer = tp.inspect(frame, station)
    if own is None or peer is None:
      return None
    ends.append((frame.stamp + 10 * own, frame.stamp + 10 * peer))
  bounds = []
  for a, b in zip(*ends, strict=True):
    lower = max(a, b) - 10
    if lower >= min(a, b):
      return None
    bounds.append(lower)
  return min(bounds)


class Permutation(tp.Pairing):
  def __init__(self, *args, method: str, rule: str):
    if method != "unique" or rule not in RULES:
      raise ValueError("Requires the previous two-column check")
    super().__init__(*args, method=method)
    self.rule = rule
    self.sample: tuple[int, int, int | None] | None = None

  def assess(self, tick: int, station: float, restarting: bool) -> str:
    reason = super().assess(tick, station, restarting)
    if reason not in ("left", "hold") or (not restarting and self.rule != "watch"):
      return reason
    assert self.predicted is not None
    frames = tuple(frame for frame in self.frames if isinstance(frame, tp.Board))
    low = earliest(frames, station, tick)
    need = self.predicted + (7 if restarting and self.comparison == "padding" else 0)
    if self.sample is None:
      self.sample = tick, need, low
    if self.rule == "prior":
      return reason
    if low is None:
      return "jump"
    return "short" if low <= need else reason


def paired_image(board: tp.Board, start: float, shorter: float, reverse: bool, twin: bool, mask: str) -> tp.Board:
  """World only. Both scenes show the longer count at the left-arrow location."""
  t = board.stamp / 10.
  if twin:
    # Same semantic observation as the swapped pair: only the left tag and the distant decoy.
    kept = [(m, x) for m, x in zip(board.lamps, board.centers, strict=True) if m.direction == "left"]
    lamps = tuple(replace(m, seconds=max(0, m.seconds - 3)) if x > 55 else m for m, x in kept)
    board = replace(board, lamps=lamps, centers=tuple(x for _, x in kept))

  def number(extra):
    return max(0, ceil(shorter + extra - t - 1e-8)) if t >= start else 0

  hidden = mask == "all" or (mask != "none" and t - start < int(mask) / 10.)
  left, peer, decoy = number(3.), number(5. if hidden else 0.), number(5.)
  values = (left, peer, decoy) if reverse else (peer, left, decoy)
  return replace(board, sheet=board.pixels + tp.digits(values, board.stamp // 3 % 4))


def replay(v: float, road: str, scene: str, offset: float | None, group: str, mask: str, arm: str, rule: str) -> dict:
  pair = group in ("cross", "twin")
  if (pair and scene not in SHORT) or group not in ("ok", "cross", "twin", "early", "late"):
    raise ValueError("Invalid world")
  if mask != "none" and (not pair or mask not in MASKS):
    raise ValueError("Invalid mask")
  twin = group == "twin"
  clock = {**tp.tr.SCHEDULES, **tp.ag.CUTS}[scene][1]
  schedules = {"twin": ("long", clock + 3.)} if twin else {}
  fault, view = ("alias", "swap") if group == "cross" else ("ok", "lit")
  effect = group if group in ("early", "late", "cross") else "clear"
  attach = tp.attach
  gates = []

  def board(frame, start, end, reverse, problem, change):
    raw = attach(frame, start, end, reverse, problem, change)
    if not pair:
      return raw
    return paired_image(raw, start, start + clock, reverse, twin, mask)

  def make(*args, method):
    obj = Permutation(*args, method=method, rule=rule)
    gates.append(obj)
    return obj

  with patch.dict(tp.tr.SCHEDULES, schedules), patch.object(tp, "attach", board), patch.object(tp, "Pairing", make):
    row = tp.replay(v, road, "twin" if twin else scene, offset, fault, view, effect, arm, "unique")
  gate, = gates
  first, need, lower = gate.sample or (None, None, None)
  seconds = tp.tc.ts.seconds
  return {"v": v, "road": road, "scene": scene, "offset": offset, "group": group, "mask": mask, "arm": arm, "rule": rule,
          "first_s": seconds(first), "need_s": seconds(need), "lower_s": seconds(lower),
          **{k: row[k] for k in ("outcome", "notice", "notice_s", "release_s", "withdraw_s", "cause", "entry_s", "color",
                                 "margin_m", "past_m", "contact_s")}}


def settings():
  for scene, offset in product(("rolling", "long"), (None, *tp.tc.OFFSETS)):
    yield scene, offset, "ok", "none"
  for group in ("cross", "twin"):
    for scene in SHORT:
      yield scene, None, group, "none"
    for mask in MASKS:
      yield "cut250", None, group, mask
  for group in ("early", "late"):
    yield "long", None, group, "none"


def cases():
  for v, road, conditions, arm, rule in product((3., 4.), tp.tc.ty.ROADS, settings(), tp.ag.EXTRA, RULES):
    yield replay(v, road, *conditions, arm, rule)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
