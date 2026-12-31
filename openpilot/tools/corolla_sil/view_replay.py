"""Paired synthetic camera experiments. No RGB model or on-vehicle integration."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, edge_rear, edge_replay, focus_control, moving_trace, view_camera, view_stream
from openpilot.tools.corolla_sil.recovery_single import check_prefix

PROFILES = {
  "fixed64": view_stream.Profile(False, 64),
  "live64": view_stream.Profile(True, 64),
  "fixed40": view_stream.Profile(False, 40),
  "live40": view_stream.Profile(True, 40),
}
PAIRS = (("fixed64", "live64"), ("fixed40", "live40"), ("fixed64", "fixed40"), ("live64", "live40"))
DETAIL = ("initial_kph", "wait_s", "plan_s", "pcm_s", "decel_s", "peak_decel", "stop_s", "terminal_stop", "restarts",
          "occupied_restarts", "contact_s", "contact_id", "contact_type", "impact_kph", "gap_m", "nearest_id",
          "gps_contact_s", "gps_impact_kph", "gps_gap_m", "gps_nearest_id", "max_path_z_error_m", "max_path_x_m", "max_heading_deg")


@dataclass(frozen=True)
class Case:
  name: str
  plant: str
  delay: int
  world: view_camera.World


def study(directory, reports):
  prior = [r for r in bound_report.read(reports/"focus_replay.csv") if r["mode"] == "prior"]
  cases = []
  for world in view_camera.worlds(directory, focus_control.WINDOWS):
    scene = world.scene
    for plant in ("nominal", "slow"):
      for delay in (2, 3, 5):
        match, = [r for r in prior if (int(r["seq"]), int(r["start"]), int(r["end"]), r["plant"], float(r["delay_s"]))
                  == (scene.key, scene.start, scene.end, plant, delay/10.)]
        if abs(float(match["initial_kph"])-scene.speed*3.6) > 5.1e-6:
          raise ValueError("Initial speed mismatch")
        cases.append(Case(match["run"], plant, delay, world))
  if not len(prior) == len(cases) == len({c.name for c in cases}) == 72:
    raise ValueError("Incomplete scenario grid")
  return cases


def horizon(metrics):
  return min(t for t in (metrics["end_s"], metrics["gps_contact_s"]) if t is not None)


def summarize(case, name, trial):
  stream, (metrics, result, _) = trial
  scene = case.world.scene
  end = horizon(metrics)
  keep = result.t <= end+1e-10
  n = int(keep[::10].sum())
  sensor = stream.images[:n]
  delivered = stream.reports[:max(0, n-case.delay)]
  speed = result.cols["v_true"][keep]
  return {"run": case.name, "seq": scene.key, "start": scene.start, "end": scene.end, "plant": case.plant, "delay_s": case.delay/10.,
          "profile": name, "until_s": end, "frames": n, "projected": sum(r.rendered for r in sensor),
          "partial": sum(r.partial for r in sensor), "hidden": sum(r.hidden for r in sensor),
          "visible": sum(len(r.boxes) for r in sensor), "received": sum(map(len, delivered)),
          "min_kph": float(speed.min()*3.6), **{k: metrics[k] for k in DETAIL}}


def compare(case, a, b, primary, alternate):
  one, (base, first, before) = primary
  two, (new, second, after) = alternate
  if not np.array_equal(first.t, second.t):
    raise ValueError("Inconsistent timestamps")
  end = min(horizon(base), horizon(new))
  keep = first.t <= end+1e-10
  captures = int(keep[::10].sum())
  boxes = [i for i in range(captures) if not np.array_equal(one.images[i].boxes, two.images[i].boxes)]
  differences = [i for i, (x, y) in enumerate(zip(before, after, strict=True)) if x.line != y.line]
  changed = differences[0]/20. if differences else None
  check_prefix(second, first, changed)
  dv = 3.6*(second.cols["v_true"][keep]-first.cols["v_true"][keep])
  rear = edge_replay.rear(primary[1], alternate[1], end)
  return {"run": case.name, "base": a, "other": b, "common_s": end, "frames": captures, "different": len(boxes),
          "box_s": boxes[0]/10. if boxes else None, "line_s": changed, "changed_before_end": changed is not None and changed <= end+1e-10,
          "slower_kph": float(-dv.min()), "faster_kph": float(dv.max()),
          **{k.replace("rear_edge_", "rear_other_"): v for k, v in rear.items()}}


def follower(case, name, trial):
  """Score a hypothetical follower separately through this arm's own first event or end."""
  _, (metrics, result, _) = trial
  end = horizon(metrics)
  keep = result.t <= end+1e-10
  speed = result.cols["v_true"][keep]
  data = {"run": case.name, "profile": name, "last_tick_s": float(result.t[keep][-1])}
  for delay in (1., 1.5, 2.):
    stats = edge_rear.score(speed, delay, 2.5)
    data.update({f"d{int(10*delay)}_"+k: v for k, v in stats.items()})
  return data


def report(case, trials):
  return ([summarize(case, name, trial) for name, trial in trials.items()],
          [compare(case, a, b, trials[a], trials[b]) for a, b in PAIRS],
          [follower(case, name, trial) for name, trial in trials.items()])


def simulate(case):
  trials = {name: view_stream.run(case.world, profile, case.plant, case.delay) for name, profile in PROFILES.items()}
  return report(case, trials)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Use a temporary output directory")
  args.out.mkdir(parents=True, exist_ok=True)
  cases = study(args.directory, args.reports)
  rows, pairs, followers = [], [], []
  with ProcessPoolExecutor(args.jobs) as pool:
    for i, (result, comparisons, rear) in enumerate(pool.map(simulate, cases), 1):
      rows.extend(result)
      pairs.extend(comparisons)
      followers.extend(rear)
      print(i, result[0]["run"], *[r["impact_kph"] for r in result], flush=True)
  moving_trace.write(args.out/"view_replay.csv", rows)
  moving_trace.write(args.out/"view_pairs.csv", pairs)
  moving_trace.write(args.out/"view_follow.csv", followers)


if __name__ == "__main__":
  main()
