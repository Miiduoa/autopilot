"""Counterfactual timing transfer of stereo surface flags to a stationary desktop mock vehicle.

Only the original synthetic camera follows the plant. A positive stereo flag can
retain a valid stopped decision. It can never create a position or request motion.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_pedestrian, continuity as con, continuity_score as score
from openpilot.tools.corolla_sil import moving_replay, moving_trace, pixel_depth as pd, pixel_evidence, view_replay, view_restart, view_stream
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.recovery_single import check_prefix


@dataclass(frozen=True)
class Setting:
  keep: int
  lag: int = 0
  extra_delay: int = 0
  mapped: bool = True
  blackout: bool = False


SETTINGS = {
  "base": Setting(-1), "now": Setting(0), "one": Setting(10), "three": Setting(30), "late": Setting(10, extra_delay=5),
  "skew": Setting(10, lag=1), "raw": Setting(10, mapped=False), "black": Setting(10, blackout=True),
}
FAULTS = ("common", "unmarked", "clear")


def points(grid, pose, mapped):
  i, j = np.nonzero(grid >= pd.MIN_AREA)
  cloud = np.column_stack((pd.X[i], np.full(len(i), .45), pd.Z[j]))
  if mapped:
    return (cloud @ pose[:3, :3].T+pose[:3, 3])[:, (0, 2)]
  return cloud[:, (0, 2)]


def observations(scene, start, fault, config, grids):
  """Read-only timed inputs. The decision does not receive the fault clock, poses, or evaluation labels."""
  if len(grids[config.lag]) <= scene.end or fault not in FAULTS:
    raise ValueError("Missing stereo inputs or unknown episode")
  end = start+con.DURATION
  result = []
  for t, pose in enumerate(scene.poses):
    vacant = fault == "clear" and t >= end
    outage = config.blackout and start <= t < end
    if vacant or outage or config.keep < 0 or t < config.lag:
      result.append(np.empty((0, 2)))
    else:
      result.append(points(grids[config.lag, scene.start+t], pose, config.mapped))
  return result


def seen(cloud, x, mapped):
  offset = x+BUMPER if mapped else 0.
  return bool(np.any((np.abs(cloud[:, 0]) <= 1.2) & (cloud[:, 1] > offset) & (cloud[:, 1] <= offset+20.)))


class Retain:
  """Stop-only hold. A gap in continuous protection invalidates the remembered position."""
  def __init__(self, keep):
    self.keep = keep
    self.until = -1
    self.anchor = self.previous = self.position = None

  def step(self, tick, x, ordinary, signal):
    if signal and tick % 2:
      raise ValueError("No new image between deliveries")
    line = next((v for v in ordinary if v > x), None)
    if self.position != x:
      self.anchor, self.until = None, -1
    elif self.keep >= 0:
      if signal:
        if line is not None or self.previous is not None:
          self.anchor = line if line is not None else self.previous
        if self.anchor is not None:
          self.until = tick//2+self.keep
      if self.until < tick//2:
        self.anchor = None
      if self.anchor is not None and line is not None:
        self.anchor = line
    self.position, self.previous = x, line
    if line is None and self.anchor is not None:
      return (self.anchor,)
    return ordinary


class Overlay(con.AuditOverlay):
  def __init__(self, empty, stream, sensor, config, data):
    super().__init__(empty, stream, sensor, "monitor")
    self.data = data
    self.config = config
    self.delay = stream.delay+config.extra_delay
    self.monitor = Retain(config.keep)
    self.reference = []
    self.hits = []
    self.added = []

  def at(self, tick, distance):
    ordinary = super().at(tick, distance)
    frame = tick//2-self.delay
    signal = tick % 2 == 0 and frame >= 0 and seen(self.data[frame], distance, self.config.mapped)
    answer = self.monitor.step(tick, distance, ordinary, signal)
    self.reference.append(ordinary)
    self.hits.append(signal)
    self.added.append(ordinary != answer)
    return answer


def audit(trial, gate):
  stream, (_, result, log) = trial
  x, v = result.cols["x"], result.cols["v_true"]
  original = []
  last = origin = None
  for tick, (decision, ordinary, base, signal, extra) in enumerate(zip(log, gate.original, gate.reference, gate.hits, gate.added, strict=True)):
    i = tick*5
    line = next((l for l in ordinary if l > x[i]), None)
    prior = next((l for l in base if l > x[i]), None)
    original.append(replace(decision, candidates=ordinary, line=line))
    if gate.states[tick].extra != (prior != line):
      raise ValueError("Unexplained underlying change")
    if signal:
      last = tick
    if prior is not None:
      origin = tick
    if extra:
      if (not tick or last is None or origin is None or prior is not None or decision.line is None
          or tick//2-last//2 > gate.config.keep or last//2 < gate.delay or decision.line not in gate.reference[origin]
          or np.any(v[max(0, 5*min(last, origin)):i+1] != 0.) or not all(gate.added[origin+1:tick+1])):
        raise ValueError("Hold without a continuous standstill, delivered observation and a valid previous position")
    elif decision.line != prior:
      raise ValueError("Ordinary decision changed")
  if stream.audit(result, original) != gate.plan:
    raise ValueError("Independent base history mismatch")


def run(case, start, fault, config, grids, *, substitute=None):
  world = case.world if fault != "clear" else con.clear_world(case.world, start+con.DURATION)
  data = observations(world.scene, start, fault, config, grids)
  if substitute is not None:
    if fault != "clear" or config.mapped:
      raise ValueError("Substitutions only for raw, unoccupied timing controls")
    cut = start+con.DURATION
    if len(substitute) != len(data)-cut:
      raise ValueError("Incomplete negative control")
    data[cut:] = substitute
  return simulate(case, start, fault, config, world, data)


def simulate(case, start, fault, config, world, data):
  """Run the same desktop loop with precomputed observations, one finite x,z cloud per capture."""
  if len(data) != len(world.scene.poses) or any(a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() for a in data):
    raise ValueError("Incomplete stereo observations")
  sensor = con.Pair(world, fault, start)
  stream = view_stream.Stream(replace(world, camera=sensor), view_replay.PROFILES["live40"], case.delay)
  empty = Virtual(((),)*len(data), False, stopped_hold=12, recheck=True)
  gate = Overlay(empty, stream, sensor, config, data)

  def factory(lines, speed, plant):
    loop = moving_replay.Replay(lines, speed, plant)
    loop.selection = gate
    return loop

  trial = stream, moving_replay.execute(world.scene, empty, case.plant, loop_factory=factory)
  _, result, _ = trial[1]
  camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
  audit(trial, gate)
  return trial, gate


def summarize(case, start, fault, name, reports, trial, gate, baseline):
  row = score.score(case, start, fault, "monitor", trial, gate.states)
  stream, (m, result, log) = trial
  reference, (base, original, previous) = baseline
  diff = next((i for i, (a, b) in enumerate(zip(log, previous, strict=True)) if a.line != b.line), None)
  changed = None if diff is None else diff/20.
  check_prefix(result, original, changed)
  until = min(view_replay.horizon(base), row["until_s"])
  count = int(np.searchsorted(result.t, until+1e-10))
  images = min((count-1)//10+1, diff//2+1 if diff is not None else len(stream.poses))
  if reference.world.camera.receipts[:images] != stream.world.camera.receipts[:images]:
    raise ValueError("Different perceptions before decision divergence")
  if name == "base":
    saved, = [r for r in bound_report.read(reports/"continuity_replay.csv")
              if (r["run"], r["fault"], r["policy"]) == (case.name, fault, "monitor")]
    moving_trace.verify(row, saved)
    score.audit(case, start, fault, "monitor", trial, gate.states, reports)
  if view_restart.onset(m["stop_s"], len(stream.poses)) != start or m["stop_s"] != base["stop_s"]:
    raise ValueError("Initial stop changed")
  n = int(np.searchsorted(result.t, row["until_s"]+1e-10))
  stop = round(m["stop_s"]*100)
  added = np.flatnonzero(gate.added[:(n-1)//5+1])
  hits = np.flatnonzero(gate.hits[:(n-1)//5+1])
  after = hits[hits*5 >= stop]
  captures = after//2-gate.delay
  recorded = case.world.scene.poses[captures, 2, 3]
  dz = result.cols["x"][captures*10]-recorded
  trace = []
  if name in ("base", "one", "three") and fault != "clear":
    for i in range((stop+4)//5, (n-1)//5+1):
      if i%2:
        continue
      front = result.cols["x"][i*5]+BUMPER
      trace.append({"run": case.name, "fault": fault, "mode": name, "t": i/20., "capture": case.world.scene.start+i//2-gate.delay,
                    "signal": int(gate.hits[i]), "base_line": int(any(v > front-BUMPER for v in gate.reference[i])),
                    "extra": int(gate.added[i]), "speed": float(3.6*result.cols["v_true"][i*5])})
  fields = ("delay_s", "stop_s", "until_s", "starts", "launch_s", "move_s", "travel_m", "rear_s")
  columns = ("at_launch", "occupied", "contact_s", "contact_type", "contact_ids", "impact_kph")
  return {"run": case.name, "fault": fault, "mode": name, "shared_s": until,
          "changed_s": changed if changed is not None and changed <= until else None,
          "positive": len(after), "first_s": score.first(after, 20), "last_s": None if not len(after) else int(after[-1])/20.,
          "max_dz_m": float(abs(dz).max()) if len(dz) else None, "added": len(added), "first_hold_s": score.first(added, 20),
          **{k: row[k] for k in fields}, **{p+k: row[p+k] for p in ("", "gps_") for k in columns}}, trace


def study(case, reports, out, simulate=run):
  start = score.starts([case], reports)[case.name]
  grids = pixel_evidence.load(out, case.world.scene.key)
  rows, events = [], []
  for fault in FAULTS:
    baseline, gate = simulate(case, start, fault, SETTINGS["base"], grids)
    for name, config in SETTINGS.items():
      trial, overlay = (baseline, gate) if name == "base" else simulate(case, start, fault, config, grids)
      row, trace = summarize(case, start, fault, name, reports, trial, overlay, baseline)
      rows.append(row)
      events.extend(trace)
      print(case.name, fault, name, row["added"], row["launch_s"], row["impact_kph"], row["gps_impact_kph"], flush=True)
  return rows, events


def write(out, groups):
  for name, data in zip(("replay", "event"), zip(*groups, strict=True), strict=True):
    moving_trace.write(out/f"pixel_{name}.csv", [r for rows in data for r in rows])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a separate directory for generated results")
  lookup = {c.name: c for c in view_replay.study(args.directory, args.reports)}
  cases = [lookup[n] for n in view_restart.STOPS]
  with ProcessPoolExecutor(args.jobs) as pool:
    groups = list(pool.map(study, cases, [args.reports]*len(cases), [args.out]*len(cases)))
  write(args.out, groups)


if __name__ == "__main__":
  main()
