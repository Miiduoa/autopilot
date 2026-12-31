"""Desktop-only counterfactual request times on six recorded-input paths.

Keep each path's request queue. Request maximal modeled braking from a
hypothetical tick through clip end. Score against every observed person.
No labels reach the controller. Positive lag places all annotations later,
without retiming the detector or reassigning capture-time matches.

clear: no modeled contact through the common observation horizon.
short: clear and stationary for the last half second, front strictly
       upstream of the person's near edge at their first lateral entry.
clean: short and already stopped by that entry. The deadline is the
       last clean 10 ms request tick, without any extra safety margin.
any and selected denote the first chosen line and the first chosen line
matched to the named person, both censored at the earlier of first
baseline contact with anyone and the named person's lateral entry.
"""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, camera_pedestrian, crossing_forecast, crossing_labels, crossing_replay
from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, moving_eval, moving_projection, moving_replay
from openpilot.tools.corolla_sil import moving_trace, occupancy_time, occupancy_warnings, receipt_probe, receipt_trace
from openpilot.tools.corolla_sil.crowd_score import EPS, HIGH
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual

LAGS_MS = {104: (-300., 0., 261.11089, 297.47706, 300.), 111: (-300., -98.51289, 0., 229.26703, 300.)}
PEOPLE = {104: (86,), 111: (8, 7)}


def terminal(front: np.ndarray) -> int | None:
  """End of the last moving interval, requiring at least 0.5 s stationary thereafter.

  CorollaPlant integrates mean speed on each tick and never reverses, so
  a zero increment requires zero speed at both ends of the interval.
  """
  if front.ndim != 1 or not len(front) or not np.isfinite(front).all() or np.any(np.diff(front) < 0.):
    raise ValueError("Expected finite forward travel")
  moved = np.flatnonzero(np.diff(front) > 0.)
  stop = int(moved[-1]) + 1 if len(moved) else 0
  return stop if stop + 50 < len(front) else None


def summarize(fronts: dict[int, np.ndarray], clear: dict[int, bool], entry: float, z: float,
              first: int | None, selected: int | None) -> dict:
  """Sweep every eligible 100 Hz tick. No binary search or monotonicity assumption."""
  ticks = sorted(clear)
  if (not ticks or ticks != list(range(ticks[0], ticks[-1]+1)) or ticks[-1]/100. > entry + EPS or
      not np.isfinite([entry, z]).all() or not clear.keys() <= fronts.keys()):
    raise ValueError("Invalid sweep")
  # Never credit terminal positions after a contact with anyone.
  ends = {i: stop for i in ticks if clear[i] and (stop := terminal(fronts[i])) is not None}
  gaps = {i: float(z - HIGH[1] - fronts[i][-1]) for i in ends}
  short = {i: i in gaps and gaps[i] > EPS for i in ticks}
  clean = {i: short[i] and ends[i] / 100. <= entry + EPS for i in ticks}
  row: dict = {"enabled_s": ticks[0]/100., "through_s": ticks[-1]/100., "starts": len(ticks)}
  for name, mask in (("clear", clear), ("short", short), ("clean", clean)):
    successes = [i for i in ticks if mask[i]]
    row[name] = len(successes)
    row[name + "_reopened"] = bool(successes and successes[-1] - ticks[0] + 1 != len(successes))
    row["last_" + name + "_s"] = successes[-1]/100. if successes else None
  last = max((i for i in ticks if clean[i]), default=None)
  row["clean_stop_s"] = ends[last]/100. if last is not None else None
  row["clean_gap_m"] = gaps[last] if last is not None else None
  for name, i in (("any", first), ("selected", selected)):
    observed = i is not None and i <= ticks[-1]
    row[name + "_s"] = i/100. if observed else None
    row[name + "_slack_s"] = (last-i)/100. if observed and last is not None else None
    row[name + "_clear"] = clear.get(i)
    row[name + "_short"] = short.get(i)
    row[name + "_clean"] = clean.get(i)
  return row


def sweep(run, scene, plant, result, tags):
  """Crop the available prefix to the earlier of entry and baseline first contact."""
  base = result.cols["x"] + BUMPER
  enabled = int(np.flatnonzero(result.cols["enabled"])[0])
  first = next((5*i for i, t in enumerate(tags) if t.chosen), None)
  axes = np.broadcast_to(np.eye(4), (len(result.t[::10]), 4, 4))
  fronts: dict[int, np.ndarray] = {}
  rows = []
  for pose, gt in (("integrated", scene.gt), ("gps", scene.gps_gt)):
    spans = occupancy_time.windows(gt, base)
    for ms in LAGS_MS[run]:
      lag = ms / 1000.
      hit = occupancy_time.first_at(gt, base, lag)
      if (hit is not None) != occupancy_time.includes(spans, lag):
        raise ValueError("Baseline registration mismatch")
      cutoff = hit[0] if hit else result.t[-1]
      clear: dict[int, bool] = {}
      for person in PEOPLE[run]:
        _, when, z = crossing_labels.entry(gt[gt[:, 1] == person], axes, 0)
        if when is None or z is None:
          raise ValueError("Missing observed lateral entry")
        entry = when + lag
        last = int(np.floor(100.*min(entry, cutoff) + EPS))
        for i in range(enabled, last+1):
          if i not in fronts:
            fronts[i] = receipt_probe.response(result, plant, i)[0]
          if i not in clear:
            clear[i] = occupancy_time.first_at(gt, fronts[i], lag) is None
        selected = next((5*j for j, t in enumerate(tags) if any(b.owner == person for b in t.chosen)), None)
        summary = summarize(fronts, {i: clear[i] for i in range(enabled, last+1)}, entry, z, first, selected)
        rows.append({"pose": pose, "lag_ms": ms, "person": person, "entry_s": when+lag, "entry_z_m": z,
                     "contact_s": hit[0] if hit else None, "contact_id": hit[1] if hit else None,
                     "contact_type": hit[2] if hit else None, **summary})
  receipt_probe.audit_motion(result, plant, fronts)
  return rows


def investigate(directory: Path, cache: Path, reports: Path) -> list[dict]:
  labels = kitti_labels.load(directory)
  motions = kitti_motion.load(directory, keys=[15, 19])
  refs = {(name, int(r["run"]), r["extended"]): r for name in ("crossing_replay", "crossing_checked")
          for r in bound_report.read(reports / f"{name}.csv")}
  rows = []
  for run in PEOPLE:
    original = refs["crossing_replay", run, "False"]
    extended = refs["crossing_replay", run, "True"]
    confirmed = refs["crossing_checked", run, "True"]
    key, start, end = (int(original[k]) for k in ("seq", "start", "end"))
    extra = int(original["method"].split("_")[-1])
    seq, motion = labels[key], motions[key]
    obs = kitti_moving.track(cache, key, original["source"])
    cloud = moving_projection.points(seq.p2, obs)
    scene = moving_replay.window(key, start, end, seq.people, motion)
    base, changed = crossing_replay.schedules(cloud, motion, start, end)
    _, checked = crossing_replay.schedules(cloud, motion, start, end, require_prior=True)
    pred = crossing_forecast.forecast(cloud, motion, start)
    for policy, schedule, mask, saved in (("original", base, pred.original, original),
                                         ("confirmed", checked, crossing_forecast.confirmed(cloud, pred), confirmed),
                                         ("extended", changed, pred.proposed, extended)):
      plan = Virtual(camera_pedestrian.shift(schedule, extra), False, stopped_hold=12, recheck=True)
      trial = crossing_replay.Trial(scene, original["plant"], plan, plan, {}, {})
      metrics, result, decisions = crossing_replay.execute(trial, plan)
      moving_trace.verify(metrics, saved)
      owners = moving_eval.owners(seq, obs)
      boxes = occupancy_warnings.reports(cloud, pred, mask, owners, start, len(plan), LAG + extra)
      tags = receipt_trace.tag(boxes, plan, result.cols["x"], decisions, result.t[-1])
      common = {k: original[k] for k in ("run", "seq", "start", "end", "source", "method", "plant")}
      rows.extend({**common, "policy": policy, **r} for r in sweep(run, scene, trial.plant, result, tags))
      print(run, policy, len(rows), flush=True)
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f"crossing_{s}.csv").resolve() for s in ("checked", "replay")}:
    parser.error("Expected separate CSV output")
  moving_trace.write(args.csv, investigate(args.directory, args.cache, args.reports))


if __name__ == "__main__":
  main()
