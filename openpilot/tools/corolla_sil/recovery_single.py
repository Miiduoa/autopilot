"""Compare positive cruise recovery over eight seconds on single-report desktop cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_replay as mr, rebound_follow, recheck_control as rc
from openpilot.tools.corolla_sil import recovery_probe as probe
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.moving_trace import verify, write

END = 80


def scene_for(kph: int) -> mr.Window:
  poses = np.repeat(np.eye(4)[None], END + 1, axis=0)
  empty = np.empty((0, 11))
  return mr.Window(-1, 0, END, kph/3.6, poses, empty, empty)


def baseline(kph: int, plant: str):
  return probe.trial(scene_for(kph), Virtual(((),) * (END+1), False), plant, 0)[1]


def check_prefix(result, prior, first: float | None) -> None:
  until = len(result.t) if first is None else round(100 * first)
  for key in ("x", "v_true", "a_true", "a_target", "accel_cmd", "pcm_cmd", "acc_sent"):
    n = until + int(key in ("x", "v_true", "a_true"))
    if not np.array_equal(result.cols[key][:n], prior.cols[key][:n]):
      raise ValueError(f"Early divergence in {key}")


def compare(kph: int, plant: str, frame: int, distance: float, base, saved: dict) -> list[dict]:
  scene = scene_for(kph)
  z = float(base.cols["x"][10 * frame]) + distance
  inputs: list[tuple[float, ...]] = [()] * (END+1)
  inputs[frame] = (z,)
  plan = Virtual(tuple(inputs), False, recheck=True)
  person = np.zeros((END+1, 11))
  person[:, 0] = np.arange(END+1)
  person[:, 1] = 1
  person[:, 8] = z
  ref = score(person, base, -BUMPER)
  rows = []
  prior = None
  for duration in probe.DURATIONS:
    metrics, result, decisions = probe.trial(scene, plan, plant, duration)
    c, b = result.cols, base.cols
    contact = score(person, result, -BUMPER)
    uses = [i for i, decision in enumerate(decisions) if decision.line is not None]
    limit = probe.count(result, END/10.)
    if duration == 0:
      prior = result
      verify({"range_m": distance, "initial_z_m": z, "contact_s": contact["contact_s"], "impact_kph": contact["impact_kph"],
              "active_ticks": len(uses), "first_s": metrics["wait_s"], "last_s": uses[-1]/20. if uses else None,
              "max_speed_loss_kph": 3.6 * float((b["v_true"][:601] - c["v_true"][:601]).max()),
              "less_travel_m": float(b["x"][600] - c["x"][600])}, saved)
    if prior is None:
      raise RuntimeError("Missing original arm")
    check_prefix(result, prior, limit["first_reduction_s"])
    dv = (c["v_true"] - b["v_true"])*3.6
    rear = rebound_follow.follow(c["v_true"], 1.5, .75)
    follower = rebound_follow.measure(c["v_true"], rear, 1.)
    gap = follower["min_gap_m"]
    rows.append({
      "kph": kph, "plant": plant, "frame": frame, "range_m": distance, "duration_s": duration/20.,
      "ticks": len(uses), **limit, "ref_contact_s": ref["contact_s"], "ref_kph": ref["impact_kph"],
      "contact_s": contact["contact_s"], "impact_kph": contact["impact_kph"],
      "delta_ms": 1000.*(contact["contact_s"] - ref["contact_s"]) if contact["contact"] else None,
      "delta_kph": contact["impact_kph"] - ref["impact_kph"] if contact["contact"] else None,
      "empty_decel": metrics["peak_decel"], "max_loss_kph": float(-dv.min()), "max_gain_kph": float(dv.max()),
      "gain_s": int(np.argmax(dv))/100., "end_kph_diff": float(dv[-1]), "end_m_diff": float(c["x"][-1]-b["x"][-1]),
      "rear_min_m": gap, "rear_contact": follower["contact"], "rear_contact_s": follower["contact_s"],
    })
  return rows


def scenarios(reports: Path):
  def read(name):
    with (reports / f"{name}.csv").open(newline="") as f:
      return list(csv.DictReader(f))
  controls = {(int(r["initial_kph"]), r["plant"], 10, float(r["range_m"])): r
              for r in read("recheck_control") if r["method"] == "recheck"}
  phase = {(54, r["plant"], int(r["receipt_frame"]), float(r["range_m"])): r for r in read("rebound_phase")}
  if len(controls) != 28 or len(phase) != 30 or len(phase.keys() & controls.keys()) != 2:
    raise ValueError("Invalid comparison grid")
  return list((phase | controls).items())


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV output")
  cases = scenarios(args.reports)
  with ProcessPoolExecutor(args.jobs) as pool:
    keys = [(kph, plant) for kph in rc.SPEEDS for plant in mr.PLANTS]
    ref = dict(zip(keys, pool.map(baseline, *zip(*keys, strict=True)), strict=True))
    tasks = [(*k, ref[k[:2]], row) for k, row in cases]
    results = []
    for group in pool.map(compare, *zip(*tasks, strict=True)):
      results.extend(group)
      print(len(results), flush=True)
  write(args.csv, results)


if __name__ == "__main__":
  main()
