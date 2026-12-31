"""Offline-only timing and status integrity tests at an already observed stop.

Receipt time and health status may disagree with the camera input. Anonymous
selections come from the ordinary gate. No synthetic motion is given to the
controller or camera in the displacement readout fault experiments.
"""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crowd_score, moving_replay, moving_trace, receipt_trace, view_replay
from openpilot.tools.corolla_sil import view_restart, view_restart_hold, view_stream
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual


@dataclass(frozen=True)
class Pattern:
  name: str
  missing: tuple[int, ...]  # 10 Hz capture indices
  flags: tuple[int, ...]    # 10 Hz receipt indices with explicit failure reported
  noise: str = "none"

  def __post_init__(self):
    for frames in (self.missing, self.flags):
      if any(type(f) is not int or not 0 <= f <= 158 for f in frames) or tuple(sorted(set(frames))) != frames:
        raise ValueError("Invalid frame numbers")
    if self.noise not in ("none", "pulse", "alternating"):
      raise ValueError("Unknown displacement fault")

  def observation(self, tick, x):
    """Only the stationary test sees a perturbed displacement."""
    bad = tick//2 in self.flags
    if self.noise == "pulse" and tick == 100:
      x += .001
    if self.noise == "alternating" and bad:
      x += .001 * (-1 if tick % 2 else 1)
    return x, bad


def patterns():
  lost = tuple(range(30, 70))
  bad = tuple(range(35, 75))
  yield Pattern("normal", (), ())
  yield Pattern("unmarked", lost, ())
  for first in (30, 20, 21, 22, 23, 24, 25, 26, 29):
    yield Pattern(f"on{first}", tuple(range(first, 70)), tuple(range(first+5, 75)))
  for first in (46, 47, 48, 49, 50, 53, 59):
    yield Pattern(f"late{first}", lost, tuple(range(first, 75)))
  for n in (1, 2):
    yield Pattern(f"good{n}", lost, tuple(t for t in bad if not 50 <= t < 50+n))
  for noise in ("pulse", "alternating"):
    yield Pattern(noise, lost, bad, noise)
  for n in (1, 10):
    yield Pattern(f"false{n}", (), tuple(range(113, 113+n)))


class Pending:
  """A desktop hypothesis for a slightly late or interrupted health status.

  Admit a new hold only after equal successive positions. During standstill,
  remember the last ordinary choice for six decision ticks after it ceases to
  be selected. Clear the hold on movement or two distinct healthy receipts.
  The ordinary selector never sees this state.
  """
  def __init__(self):
    self.tick = 0
    self.distance = None
    self.last = None
    self.held = None
    self.healthy = 0

  def apply(self, candidates, x, invalid):
    selected = next((z for z in candidates if z > x), None)
    still = x == self.distance
    if not still:
      self.last, self.held = None, None
    if invalid:
      self.healthy = 0
      if still and self.last is not None and self.tick-self.last[0] <= 6:
        self.held = self.last[1]
    elif self.tick % 2 == 0:
      self.healthy += 1
      if self.healthy >= 2:
        self.held = None
    if selected is not None:
      self.last = self.tick, selected
    self.distance = x
    self.tick += 1
    if selected is None and self.held is not None and self.held > x:
      return (self.held,)
    return candidates


class Overlay(view_stream.LiveSelection):
  def __init__(self, empty, stream, pattern, policy):
    super().__init__(empty, stream)
    self.pattern = pattern
    self.guard = policy()
    self.raw = []

  def at(self, tick, distance):
    ordinary = super().at(tick, distance)
    self.raw.append(ordinary)
    return self.guard.apply(ordinary, *self.pattern.observation(tick, distance))


def simulate(case, pattern, policy):
  profile = replace(view_replay.PROFILES["live40"], missing=pattern.missing)
  stream = view_stream.Stream(case.world, profile, case.delay)
  empty = Virtual(((),)*len(case.world.actors), False, stopped_hold=12, recheck=True)
  selector = Overlay(empty, stream, pattern, policy)

  def factory(lines, speed, plant):
    replay = moving_replay.Replay(lines, speed, plant)
    replay.selection = selector
    return replay

  metrics, result, log = moving_replay.execute(case.world.scene, empty, case.plant, loop_factory=factory)
  # Independently reconstruct the raw history and original capture provenance.
  travel = result.cols["x"]
  raw = [replace(d, candidates=c, line=next((z for z in c if z > travel[i*5]), None))
         for i, (d, c) in enumerate(zip(log, selector.raw, strict=True))]
  plan = stream.audit(result, raw)
  if plan != selector.plan:
    raise ValueError("Disagreement on raw receipts")
  boxes = [[moving_trace.Box(i, -1, z, None) for z in row] for i, row in enumerate(plan.depths)]
  tagged = receipt_trace.tag(boxes, plan, travel, raw, result.t[-1])
  holds = []
  for tick, (old, new) in enumerate(zip(raw, log, strict=True)):
    if new.line == old.line:
      continue
    origin = next((j for j in range(tick-1, -1, -1) if raw[j].line == new.line), None)
    if (origin is None or old.line is not None or new.line is None or not tagged[origin].chosen or
        any(result.cols["v_true"][5*origin:5*tick+1] != 0.) or
        (tick//2 not in pattern.flags and tick//2-1 not in pattern.flags)):
      raise ValueError("Overlay changed an ordinary choice or used a moving or unmarked position")
    packet = tagged[origin].chosen[0]
    holds.append((tick, origin, packet.received-case.delay))
  return (stream, (metrics, result, log)), raw, holds


def sec(tick):
  return None if tick is None else tick/20.


def travel_m(value):
  """Normalize signed zero at the same precision as the CSV, reject rollback."""
  if value is None:
    return None
  if value < -1e-9:
    raise ValueError("Unexpected backwards displacement")
  return round(float(value), 5) or 0.


def evaluate(case, pattern, policy, replay, difference):
  (_, (metrics, result, log)), raw, holds = replay
  scene = case.world.scene
  c = result.cols
  stop = None if metrics["stop_s"] is None else round(metrics["stop_s"]*100)
  flag = pattern.flags[0] if pattern.flags else None
  for pose, gt in (("integrated", scene.gt), ("gps", scene.gps_gt)):
    score = crowd_score.score(gt, result, -BUMPER)
    end = int(np.searchsorted(result.t, score["end_s"]+1e-10)-1)
    present = [h for h in holds if 5*h[0] <= end]
    first, origin, source = present[0] if present else (None, None, None)
    start = stop if stop is not None and stop <= end else None
    start_tick = (start+4)//5 if start is not None else end+1
    lost = next((i for i in range(start_tick, end//5+1) if raw[i].line is None), None)
    launch, loss, back = None, None, None
    if start is not None:
      _, launch, loss, back = view_restart.events(c["v_true"], log, start, end)
    gas = None if start is None else next((i for i in range(start, end+1) if c["pcm_cmd"][i] > .05), None)
    yield {"run": case.name, "pattern": pattern.name, "policy": policy, "pose": pose,
           "capture_loss_s": pattern.missing[0]/10. if pattern.missing else None, "masked": len(pattern.missing),
           "status_s": None if flag is None else flag/10., "invalid": len(pattern.flags),
           "at_flag_kph": None if flag is None or 10*flag > end else float(c["v_true"][10*flag]*3.6),
           "first_diff_s": difference if difference is not None and difference <= score["end_s"]+1e-10 else None,
           "raw_loss_s": sec(lost), "hold_s": sec(first), "last_hold_s": sec(present[-1][0]) if present else None,
           "held_ticks": len(present), "held_good": sum(t//2 not in pattern.flags for t, _, _ in present),
           "last_raw_s": sec(origin), "source_s": None if source is None else source/10.,
           "loss_s": None if loss is None else loss/100., "back_s": None if back is None else back/100.,
           "positive_s": None if gas is None else gas/100., "launch_s": None if launch is None else launch/100.,
           "people": view_restart.ahead(gt, launch, c["x"]+BUMPER),
           "travel_m": travel_m(None if start is None else score["end_front"]-BUMPER-c["x"][start]),
           **{k: score[k] for k in ("stop_s", "restarts", "terminal_stop", "end_s", "contact_s", "contact_ids", "contact_type", "impact_kph")}}


def study(directory, reports):
  case, = [c for c in view_replay.study(directory, reports) if c.name == "107"]
  if case.delay != 5 or len(case.world.actors) != 159:
    raise ValueError("Expected the original case 107")
  rows = []
  for pattern in patterns():
    old = simulate(case, pattern, view_restart_hold.AtRest)
    new = simulate(case, pattern, Pending)
    pair = view_replay.compare(case, "original", "pending", old[0], new[0])
    for name, data in (("original", old), ("pending", new)):
      rows.extend(evaluate(case, pattern, name, data, pair["line_s"]))
    print(pattern.name, [(r["stop_s"], r["hold_s"], r["launch_s"], r["contact_ids"], r["impact_kph"]) for r in rows[-4::2]], flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.name != "view_onset.csv":
    parser.error("Expected view_onset.csv")
  moving_trace.write(args.csv, study(args.directory, args.reports))


if __name__ == "__main__":
  main()
