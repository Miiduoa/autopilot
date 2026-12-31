"""Rebuild control 152 from the detector archive and vary the hypothetical follower."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_replay, edge_replay, edge_support, factor_replay, kitti_labels, kitti_motion
from openpilot.tools.corolla_sil import kitti_regionlets, moving_eval, moving_projection, moving_replay, moving_trace, rebound_follow
from openpilot.tools.corolla_sil.moving_gate import Virtual

REACTIONS = (.5, .75, 1., 1.25, 1.5, 1.75, 2.)
BRAKES = (.75, 1.5, 2.5, 3.5)


def score(lead, reaction, brake):
  """A delayed follower without gap feedback. Find the necessary initial bumper gap over this finite record."""
  rear = rebound_follow.follow(lead, reaction, brake)
  distant = rebound_follow.measure(lead, rear, 1000.)
  if distant["contact"]:
    raise ValueError("Unexpected distance horizon")
  actual = rebound_follow.measure(lead, rear, 10.)
  if actual["contact"] != (distant["loss_m"] >= 10. - 1e-12):
    raise ValueError("Inconsistent gap threshold")
  return {"critical_gap_m": distant["loss_m"], "closest_s": distant["min_s"],
          **{k: actual[k] for k in ("min_gap_m", "contact_s", "closing_kph")}}


def run(directory, reports):
  scene_id, start, end, delay = 2, 63, 123, 5
  seq = kitti_labels.load(directory)[scene_id]
  motion = kitti_motion.load(directory, keys=[scene_id])[scene_id]
  obs = moving_eval.reference(seq, kitti_regionlets.load(directory)[scene_id])
  cloud = moving_projection.points(seq.p2, obs)
  check = edge_support.predict(cloud, motion, seq.p2, start)
  scene = moving_replay.window(scene_id, start, end, seq.people, motion)
  reference = edge_replay.prior(reports / "near_replay.csv")["152"]
  traces = {}
  for name, mask in (("base", check.base.selected), ("edge", check.selected)):
    depths = factor_replay.deliver(cloud[:, 0], mask, check.base.reference.z, start, end, delay)
    plan = Virtual(depths, False, stopped_hold=12, recheck=True)
    trial = crossing_replay.Trial(scene, "nominal", plan, plan, {}, {})
    metrics, result, _ = crossing_replay.execute(trial, plan)
    if name == "base":
      moving_trace.verify({k: metrics[k] for k in edge_replay.FIELDS}, reference)
    if metrics["contact"] or not np.isclose(result.t[-1], 6.) or not np.isclose(metrics["end_s"], 6.):
      raise ValueError("Unexpected scoring horizon")
    traces[name] = result.cols["v_true"]
  rows = []
  for reaction, brake in product(REACTIONS, BRAKES):
    row = {"run": 152, "reaction_s": reaction, "brake": brake, "initial_kph": 3.6*traces["base"][0]}
    for name, lead in traces.items():
      row.update({name+"_"+k: v for k, v in score(lead, reaction, brake).items()})
    rows.append(row)
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV")
  moving_trace.write(args.csv, run(args.directory, args.reports))


if __name__ == "__main__":
  main()
