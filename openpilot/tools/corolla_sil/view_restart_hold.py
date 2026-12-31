"""Isolate an explicit image-health signal after a full stop. Desktop SIL only.

A receipt-side overlay may keep the last chosen line at rest during invalid
image status. It neither creates detection reports nor renews tracker history.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crowd_score, moving_replay, moving_trace, view_replay, view_restart, view_stream
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual

# Relative capture indices. The control never reads labels or the end of an outage.
START = 30
RETURN = 70
MODES = ("empty", "flag", "silent", "held")


class AtRest:
  def __init__(self):
    self.distance = None
    self.previous = None
    self.invalid = False
    self.line = None

  def apply(self, candidates, x, invalid):
    selected = next((v for v in candidates if v > x), None)
    if not invalid or x != self.distance:
      self.line = None
    elif not self.invalid:
      self.line = self.previous
    self.distance, self.invalid, self.previous = x, invalid, selected
    if invalid and selected is None and self.line is not None and self.line > x:
      return (self.line,)
    return candidates


class Overlay(view_stream.LiveSelection):
  def __init__(self, empty, stream, invalid):
    super().__init__(empty, stream)
    self.invalid = invalid
    self.hold = AtRest()
    self.raw = []

  def at(self, tick, distance):
    ordinary = super().at(tick, distance)
    self.raw.append(ordinary)
    capture = tick//2-self.stream.delay
    return self.hold.apply(ordinary, distance, capture in self.invalid)


def setup(mode, n):
  if mode not in MODES or n <= RETURN:
    raise ValueError("Unknown outage")
  blank = tuple(range(START, RETURN if mode in ("empty", "flag") else n))
  invalid = () if mode == "empty" else tuple(range(START, n if mode == "held" else RETURN))
  return blank, invalid


def simulate(case, mode):
  n = len(case.world.actors)
  blank, invalid = setup(mode, n)
  stream = view_stream.Stream(case.world, replace(view_replay.PROFILES["live40"], missing=blank), case.delay)
  empty = Virtual(((),)*n, False, stopped_hold=12, recheck=True)
  selector = Overlay(empty, stream, invalid)

  def factory(lines, speed, plant):
    replay = moving_replay.Replay(lines, speed, plant)
    replay.selection = selector
    return replay

  metrics, result, decisions = moving_replay.execute(case.world.scene, empty, case.plant, loop_factory=factory)
  if view_restart.onset(metrics["stop_s"], n) != START:
    raise ValueError("Different trigger")
  # Independently audit the unmodified gate on this exact trajectory.
  ordinary, held = [], []
  for i, (row, decision) in enumerate(zip(selector.raw, decisions, strict=True)):
    x = result.cols["x"][i*5]
    line = next((v for v in row if v > x), None)
    ordinary.append(replace(decision, candidates=row, line=line))
    if decision.line != line:
      anchor = (START+case.delay)*2-1
      if (i//2-case.delay not in invalid or line is not None or decision.line != decisions[anchor].line
          or (result.cols["v_true"][anchor*5:i*5+1] != 0.).any()):
        raise ValueError("Unexpected addition")
      held.append(i)
  if stream.audit(result, ordinary) != selector.plan:
    raise ValueError("Changed raw receipts")
  return (stream, (metrics, result, decisions)), invalid, ordinary, held


def trace(mode, trial, invalid, ordinary):
  """Each tenth of a second plus every 100 Hz stop and start, never past first contact."""
  stream, (metrics, result, log) = trial
  c = result.cols
  speed = c["v_true"]
  front = c["x"]+BUMPER
  end = view_replay.horizon(metrics)
  scene = stream.world.scene
  for i in np.flatnonzero((result.t <= end+1e-10) & (result.t >= metrics["stop_s"]-1e-10)):
    transition = (speed[i-1] == 0.) != (speed[i] == 0.)
    if i%10 and not transition:
      continue
    tick, t = i//5, i//10
    capture = t-stream.delay
    yield {"mode": mode, "time_s": i/100., "front_m": float(front[i]), "speed_kph": float(3.6*speed[i]),
           "pcm": float(c["pcm_cmd"][i]), "transition": ("stop" if speed[i] == 0. else "go") if transition else None,
           "input_boxes": len(stream.points[t]) if not i%10 else None, "invalid": capture in invalid,
           "reports": len(stream.reports[capture]) if not i%10 else None,
           "raw_m": ordinary[tick].line, "selected_m": log[tick].line,
           "integrated": view_restart.ahead(scene.gt, int(i), front), "gps": view_restart.ahead(scene.gps_gt, int(i), front)}


def rows(mode, trial, invalid, held):
  stream, (metrics, result, log) = trial
  scene = stream.world.scene
  speed = result.cols["v_true"]
  front = result.cols["x"] + BUMPER
  stop = round(metrics["stop_s"]*100)
  recovery = (RETURN + stream.delay)/10. if mode in ("flag", "silent") else None
  for pose, gt in (("integrated", scene.gt), ("gps", scene.gps_gt)):
    score = crowd_score.score(gt, result, -BUMPER)
    end = int(np.searchsorted(result.t, score["end_s"]+1e-10)-1)
    starts, _, _, _ = view_restart.events(speed, log, stop, end)
    active = [i for i in held if i*5 <= end]
    after = [i for i in starts if recovery is not None and i/100. >= recovery]
    yield {"mode": mode, "pose": pose, "stop_s": metrics["stop_s"], "status_loss_s": (START+stream.delay)/10. if invalid else None,
           "hold_s": active[0]/20. if active else None, "last_hold_s": active[-1]/20. if active else None,
           "recovery_s": recovery, "followup_s": score["end_s"]-recovery if recovery is not None else None,
           "lag_s": float(after[0])/100.-recovery if after and recovery is not None else None,
           "starts_s": "|".join(f"{i/100.:.2f}" for i in starts),
           "people": "|".join(view_restart.ahead(gt, int(i), front) or "-" for i in starts),
           "travel_m": score["end_front"]-front[stop],
           **{k: score[k] for k in ("restarts", "terminal_stop", "end_s", "contact_s", "contact_type", "contact_ids", "impact_kph")}}


def run(directory, reports):
  case, = [c for c in view_replay.study(directory, reports) if c.name == "107"]
  baseline, event, summary = None, [], []
  for mode in MODES:
    trial, invalid, ordinary, held = simulate(case, mode)
    if mode == "empty":
      baseline = trial
    else:
      pair = view_replay.compare(case, "empty", mode, baseline, trial)
      if not held or pair["line_s"] != held[0]/20.:
        raise ValueError("Differing pre-intervention history")
    event.extend(trace(mode, trial, invalid, ordinary))
    summary.extend(rows(mode, trial, invalid, held))
    print(summary[-2], flush=True)
  return event, summary


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  event, summary = run(args.directory, args.reports)
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"view_restart_hold.csv", summary)
  moving_trace.write(args.out/"view_restart_trace.csv", event)


if __name__ == "__main__":
  main()
