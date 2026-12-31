"""Offline warning histories at three lateral entries on four fixed SIL paths.

KITTI 0015, integrated poses. Replay once per policy, then alter only the
contact geometry. Cut each comparison at the paired person's entry, including
for the path with no contact. No simulated contact alters the recorded inputs.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_owners, bound_replay, bound_selection, bound_sensitivity, camera_pedestrian
from openpilot.tools.corolla_sil import crossing_forecast, crossing_labels, crossing_replay, crowd_score, kitti_labels, kitti_motion
from openpilot.tools.corolla_sil import kitti_moving, moving_clearance, moving_eval, moving_projection, moving_replay, moving_trace, receipt_trace
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.moving_trace import Box, Tick


def reach(t: np.ndarray, separation: np.ndarray, limit: float) -> float | None:
  """First downward crossing. A track already past the boundary is left censored."""
  if separation[0] <= limit:
    return None
  for i in np.flatnonzero(separation[1:] <= limit):
    f = (separation[i] - limit) / (separation[i] - separation[i+1])
    return float(t[i] + f * (t[i+1] - t[i]))
  return None


def geometry(gt, result, person):
  """When the person's lateral extent first overlaps, where are the front and rear?"""
  track = gt[gt[:, 1] == person]
  # The labels were already transformed to window axes by moving_replay.window.
  axes = np.broadcast_to(np.eye(4), (len(result.t[::10]), 4, 4))
  _, when, z = crossing_labels.entry(track, axes, 0)
  if when is None or z is None:
    raise ValueError("Expected an observed lateral entry")
  score = crowd_score.score(gt, result, -BUMPER)
  if score["contact"] and (score["contact_ids"] != str(person) or abs(score["contact_s"] - when) > 1e-8 or score["contact_type"] != "side"):
    raise ValueError("Unexpected first contact")
  front = result.cols["x"] + BUMPER
  closest = moving_clearance.closest(gt, front)
  if closest is None or (closest[0] == 0.) != score["contact"]:
    raise ValueError("Inconsistent minimum separation")
  start = int(track[0, 0]) * 10
  times = np.r_[result.t[start:np.searchsorted(result.t, when)], when]
  d = np.interp(times, track[:, 0] / 10., track[:, 8]) - np.interp(times, result.t, front)
  if not np.isclose(d[-1], z - np.interp(when, result.t, front)) or d[0] <= crowd_score.HIGH[1]:
    raise ValueError("Missing longitudinal approach")
  return {
    "person": person, "label_s": start / 100., "entry_s": when,
    "entry_kph": float(3.6 * np.interp(when, result.t, result.cols["v_true"])),
    "front_reach_s": reach(times, d, crowd_score.HIGH[1]), "rear_reach_s": reach(times, d, crowd_score.LOW[1]),
    "z_from_front_m": float(d[-1]), "rear_overlap_m": float(d[-1] - crowd_score.LOW[1]),
    "gap_m": closest[0], "nearest": closest[2], "contact": score["contact"],
    **{k: score[k] for k in ("contact_id", "contact_type", "contact_s", "impact_kph")},
  }


def reports(cloud, pred, mask, owner, start, count, delay) -> list[list[Box]]:
  rows: list[list[Box]] = [[] for _ in range(count)]
  for i in np.flatnonzero(mask):
    tick = int(cloud[i, 0]) - start + delay
    if delay <= tick < count:
      rows[tick].append(Box(tick, int(owner[i]), float(pred.z[i]), None))
  return rows


def trace(trial, path, cloud, pred, owner, delay, policy):
  """Validate both histories on the same path. Choose the actual set before reading IDs."""
  _, result, decisions = path
  x = result.cols["x"]
  pairs = bound_selection.overlays(trial.old, trial.new, x, decisions)
  if policy == "original":
    use = [0] * len(pairs)
  else:
    use = bound_selection.verify(pairs, decisions, "restore" if policy == "restore" else "reference")
  tagged = []
  for j, (plan, mask) in enumerate(((trial.old, pred.original), (trial.new, pred.proposed))):
    rows = reports(cloud, pred, mask, owner, trial.scene.start, len(plan), delay)
    tagged.append(receipt_trace.tag(rows, plan, x, [pair[j] for pair in pairs], result.t[-1]))
  ticks = []
  for i, index in enumerate(use):
    expected = pairs[i][index]
    if expected.line != decisions[i].line or expected.candidates != decisions[i].candidates:
      raise ValueError("Wrong selected history")
    ticks.append(tagged[index][i])
  return ticks


def warnings(ticks: list[Tick], travel, cloud, owner, mask, start, delay, depth, person, when):
  """Attribute the incoming stream and the selected line separately up to lateral entry."""
  frames = cloud[:, 0].astype(int)
  received = frames - start + delay
  eligible = (owner == person) & (frames >= start) & (received / 10. <= when + 1e-10)
  matches = np.flatnonzero(eligible)
  incoming = np.flatnonzero(eligible & mask)
  ranges = depth[incoming] - travel[10 * received[incoming]]
  prefix = ticks[:int(np.floor(when * 20. + 1e-9)) + 1]
  any_line = [i for i, t in enumerate(prefix) if t.chosen]
  selected = [i for i, t in enumerate(prefix) if any(b.owner == person for b in t.chosen)]
  candidates = [i for i, t in enumerate(prefix) if any(b.owner == person for b in t.candidates)]

  def owners(i):
    return "+".join(map(str, sorted({b.owner for b in prefix[i].chosen})))

  return {
    "matches": len(matches), "first_match_frame": int(frames[matches[0]]) if len(matches) else None,
    "reports": len(incoming), "first_receipt_s": float(received[incoming[0]] / 10.) if len(incoming) else None,
    "last_receipt_s": float(received[incoming[-1]] / 10.) if len(incoming) else None,
    "first_range_m": float(ranges[0]) if len(ranges) else None, "last_range_m": float(ranges[-1]) if len(ranges) else None,
    "behind": int((ranges <= 0.).sum()), "passed": int(((ranges > 0.) & (ranges <= BUMPER + .3)).sum()),
    "ahead": int(((ranges > BUMPER + .3) & (ranges <= 35.)).sum()), "distant": int((ranges > 35.).sum()),
    "candidate_ticks": len(candidates), "selected_ticks": len(selected),
    "first_selected_s": selected[0] / 20. if selected else None, "last_selected_s": selected[-1] / 20. if selected else None,
    "first_any_s": any_line[0] / 20. if any_line else None, "first_owners": owners(any_line[0]) if any_line else "",
    "last_any_s": any_line[-1] / 20. if any_line else None, "last_owners": owners(any_line[-1]) if any_line else "",
    "owners_at_entry": owners(-1),
  }


def investigate(directory: Path, cache: Path, reports_dir: Path) -> list[dict]:
  seq = kitti_labels.load(directory)[15]
  motion = kitti_motion.load(directory, keys=[15])[15]
  with (reports_dir / "crossing_replay.csv").open(newline="") as stream:
    saved = {(int(r["run"]), r["extended"]): r for r in csv.DictReader(stream)}
  rows = []
  for run in (85, 111):
    config = saved[run, "True"]
    start, end = int(config["start"]), int(config["end"])
    extra = int(config["method"].split("_")[-1])
    obs = kitti_moving.track(cache, 15, config["source"])
    cloud = moving_projection.points(seq.p2, obs)
    scene = moving_replay.window(15, start, end, seq.people, motion)
    base, changed = crossing_replay.schedules(cloud, motion, start, end)
    old, new = (Virtual(camera_pedestrian.shift(s, extra), False, stopped_hold=12, recheck=True) for s in (base, changed))
    trial = crossing_replay.Trial(scene, config["plant"], old, new, {}, config)
    extended = bound_replay.reference(bound_replay.Case("extended", trial, config))
    if run == 85:
      paths = {"extended": extended, "restore": bound_replay.compare(trial, extended, "restore")[:3]}
      targets = [(7, bound_sensitivity.POINT), (8, (0., 0.))]
    else:
      original = crossing_replay.execute(trial, old)
      moving_trace.verify(original[0], saved[run, "False"])
      paths = {"original": original, "extended": extended}
      targets = [(8, (0., 0.))]
    pred = crossing_forecast.forecast(cloud, motion, start)
    owner = moving_eval.owners(seq, obs)
    for policy, path in paths.items():
      _, result, _ = path
      camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
      ticks = trace(trial, path, cloud, pred, owner, LAG + extra, policy)
      mask = pred.original if policy == "original" else pred.proposed
      for person, (dx, dz) in targets:
        shifted = scene.gt.copy()
        shifted[:, [6, 8]] += [dx, dz]
        info = geometry(shifted, result, person)
        detail = warnings(ticks, result.cols["x"], cloud, owner, mask, start, LAG + extra, pred.z, person, info["entry_s"])
        rows.append({"run": run, "policy": policy, "dx_m": dx, "dz_m": dz, **info, **detail})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, default=bound_owners.REPORTS)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or args.csv.resolve() == (args.reports / "crossing_replay.csv").resolve():
    parser.error("Expected separate CSV output")
  rows = investigate(args.directory, args.cache, args.reports)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
