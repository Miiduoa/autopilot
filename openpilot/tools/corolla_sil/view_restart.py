"""Counterfactual sensing loss after an observed simulated stop, never vehicle logic.

Render the same KITTI actors at each trial's own camera. The perturbation
clock depends only on the common pre-intervention standstill. Actor identities
and occupancy are used only in scoring.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crowd, crowd_score, moving_trace, recheck_response, view_replay, view_stream
from openpilot.tools.corolla_sil.moving_gate import BUMPER

STOPS = ("107", "104", "96", "84")
ARMS = ("normal", "strict", "drop12", "drop13", "drop20", "drop25", "drop30", "drop40", "drop50", "out")


class Strict:
  """Require a complete in-view silhouette only after the standstill trigger."""
  def __init__(self, camera, start):
    self.camera, self.start, self.frame = camera, start, 0

  def observe(self, group, relative, pixels, fraction):
    cutoff = 1. if self.frame >= self.start else fraction
    self.frame += 1
    return self.camera.observe(group, relative, pixels, cutoff)


def onset(stop, n):
  """First 10 Hz capture strictly after the plant first reports zero speed."""
  if stop is None or not np.isfinite(stop) or stop < 0.:
    raise ValueError("Expected a stop time")
  start = int(round(100*stop))//10 + 1
  if start >= n:
    raise ValueError("No follow-up after standstill")
  return start


def perturb(world, profile, start, arm):
  n = len(world.actors)
  if arm not in ARMS or not 0 < start < n or profile.missing:
    raise ValueError("Expected a fresh episode and an in-window perturbation")
  if arm == "normal":
    return world, profile
  if arm == "strict":
    return replace(world, camera=Strict(world.camera, start)), profile
  until = n if arm == "out" else start+int(arm[4:])
  if until > n:
    raise ValueError("Incomplete fault window")
  return world, replace(profile, missing=tuple(range(start, until)))


def ahead(gt, index, front):
  """100 Hz at an event, no extrapolation across missing labels."""
  if index is None:
    return None
  frame, part = divmod(index, 10)
  now = gt[gt[:, 0] == frame]
  if part:
    later = gt[gt[:, 0] == frame+1]
    _, left, right = np.intersect1d(now[:, 1], later[:, 1], return_indices=True)
    now = now[left].copy()
    now[:, 6:9] += (later[right, 6:9] - now[:, 6:9]) * (part/10.)
  distance = now[:, 8]-front[index]
  keep = (np.abs(now[:, 6]) <= 1.2) & (distance > 0.) & (distance <= 20.)
  indices = np.flatnonzero(keep)
  if bool(len(indices)) != crowd.occupied(gt, index/100., front[index]):
    raise ValueError("Inconsistent occupancy")
  return "+".join(map(str, sorted(now[indices, 1].astype(int)))) or "-"


def events(speed, decisions, stop, end):
  """Report first physical restart separately from loss of a selected stop line."""
  if len(speed) != 5*(len(decisions)-1)+1 or not 0 <= stop <= end < len(speed) or speed[stop] != 0.:
    raise ValueError("Invalid episode or inconsistent standstill")
  starts = np.flatnonzero((speed[stop:end] == 0.) & (speed[stop+1:end+1] > 0.)) + stop+1
  launch = int(starts[0]) if len(starts) else None
  loss = next((i*5 for i in range((stop+4)//5, end//5+1) if decisions[i].line is None), None)
  back = None if loss is None else next((i*5 for i in range(loss//5+1, end//5+1) if decisions[i].line is not None), None)
  return starts, launch, loss, back


def timing(stream, start, end):
  """Post-standstill camera inputs and first report derived from a restored capture."""
  n = end//10+1
  missing = stream.profile.missing
  cut = min(start + len(missing), n)
  resume = cut if missing and cut < n else None
  arrival = next((i+stream.delay for i in range(cut, n-stream.delay) if stream.reports[i]), None)
  return {"dropped": max(0, cut-start), "resume_s": None if resume is None else resume/10.,
          "restored_report_s": None if not missing or arrival is None else arrival/10.,
          "after_frames": n-start, "rendered": sum(f.rendered for f in stream.images[start:n]),
          "hidden": sum(f.hidden for f in stream.images[start:n]),
          "masked_boxes": sum(len(f.boxes) for f in stream.images[start:cut]),
          "input_boxes": sum(len(p) for p in stream.points[start:n])}


def evaluate(case, name, arm, start, baseline, trial):
  stream, (metrics, result, log) = trial
  c = result.cols
  speed = c["v_true"]
  front = c["x"]+BUMPER
  stop = round(100*metrics["stop_s"])
  profile = stream.profile
  if onset(metrics["stop_s"], len(stream.images)) != start or metrics["stop_s"] != baseline[1][0]["stop_s"]:
    raise ValueError("Changed the standstill trigger")
  paired = view_replay.compare(case, name, arm, baseline, trial)
  change = paired["line_s"]
  if change is not None and change < (start+case.delay)/10.-1e-10:
    raise ValueError("Target changed before the first possible delivery")
  if any(not np.array_equal(a, b) for a, b in zip(stream.points[:start], baseline[0].points[:start], strict=True)):
    raise ValueError("Changed the camera before intervention")
  rear = view_replay.follower(case, name, trial)
  scene = case.world.scene
  for pose, gt in (("integrated", scene.gt), ("gps", scene.gps_gt)):
    score = crowd_score.score(gt, result, -BUMPER)
    end = int(np.searchsorted(result.t, score["end_s"]+1e-10)-1)
    starts, launch, loss, back = events(speed, log, stop, end)
    at_launch = [ahead(gt, int(i), front) for i in starts]
    occupied = sum(label != "-" for label in at_launch)
    if score["restarts"] != len(starts) or (pose == "integrated" and metrics["occupied_restarts"] != occupied):
      raise ValueError("Restart count mismatch")
    gas = next((i for i in range(stop, end+1) if c["pcm_cmd"][i] > .05), None)
    next_stop = None if launch is None else next((i for i in range(launch+1, end+1) if speed[i] == 0.), None)
    peak = 3.6*max(float(speed[stop:end+1].max()), float(np.interp(score["end_s"], result.t, speed)))
    gap = recheck_response.separation(gt, result, score["contact"])
    yield {"run": case.name, "profile": name, "arm": arm, "pose": pose, "plant": case.plant, "delay_s": case.delay/10.,
           "stop_s": metrics["stop_s"], "start_s": start/10., "start_frame": scene.start+start,
           "masked": len(profile.missing), **timing(stream, start, end),
           "first_change_s": change if change is not None and change <= score["end_s"]+1e-10 else None,
           "loss_s": loss/100. if loss is not None else None, "loss_people": ahead(gt, loss, front),
           "gas_s": gas/100. if gas is not None else None, "launch_s": launch/100. if launch is not None else None,
           "launch_people": at_launch[0] if at_launch else None, "occupied_restarts": occupied,
           "back_s": back/100. if back is not None else None, "restop_s": next_stop/100. if next_stop is not None else None,
           "travel_m": score["end_front"]-front[stop], "peak_kph": peak, "gap_m": gap["gap_m"], "nearest": gap["nearest_id"],
           **{k: score[k] for k in ("restarts", "terminal_stop", "end_s", "contact_s", "contact_type", "contact_ids", "impact_kph")},
           "rear_end_s": rear["last_tick_s"], "rear_contact_s": rear["d15_contact_s"]}


def run(directory, reports):
  cases = {case.name: case for case in view_replay.study(directory, reports)}
  saved = {(row["run"], row["profile"]): row for row in bound_report.read(reports/"view_replay.csv")}
  prior = [key for key, row in saved.items() if key[1].startswith("live") and int(row["restarts"])]
  if len(prior) != 9 or not all(run.startswith("c13_279_") for run, _ in prior):
    raise ValueError("Unexpected earlier restarts")
  rows = []
  for run_id, name in [(k, "live40") for k in STOPS] + prior:
    case = cases[run_id]
    profile = view_replay.PROFILES[name]
    normal = view_stream.run(case.world, profile, case.plant, case.delay)
    moving_trace.verify(view_replay.summarize(case, name, normal), saved[run_id, name])
    start = onset(normal[1][0]["stop_s"], len(case.world.actors))
    for arm in ARMS if run_id in STOPS else ("normal",):
      if arm == "normal":
        trial = normal
      else:
        world, camera = perturb(case.world, profile, start, arm)
        trial = view_stream.run(world, camera, case.plant, case.delay)
      rows.extend(evaluate(case, name, arm, start, normal, trial))
      print(run_id, name, arm, *(rows[-2][k] for k in ("loss_s", "launch_s", "launch_people", "back_s", "travel_m")),
            [(row["contact_ids"], row["impact_kph"]) for row in rows[-2:]], flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.name != "view_restart.csv":
    parser.error("Expected view_restart.csv")
  moving_trace.write(args.csv, run(args.directory, args.reports))


if __name__ == "__main__":
  main()
