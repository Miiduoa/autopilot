"""Desktop stress test of one anonymous projected report near the 35 m horizon.

The identical trajectory is scored as an empty road (a false alarm) and with a
standing pedestrian at the reported depth. Neither scoring label is observable
by the replay. The empty-road trace lasts six seconds. Person scores stop at
first contact. This tests the response to a report, not a camera or detector.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_replay as replay
from openpilot.tools.corolla_sil.camera_pedestrian import startup
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Selection, Virtual
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.sim import Result

SPEEDS = (36, 54)
RANGES = (34.90, 35., 35.01, 36.25, 37.25, 38.50, 39.75)
METHODS = ("none", "receipt", "recheck")
CAPTURE, RECEIPT, END = 8, 10, 60  # 10 Hz


@dataclass
class Trace:
  run: str
  empty: dict
  result: Result
  decisions: list[replay.Decision]


def plan(method: str, z: float) -> Virtual:
  if method not in METHODS or not np.isfinite(z) or z <= 0.:
    raise ValueError("Expected a known comparison and positive depth")
  rows: list[tuple[float, ...]] = [()] * (END + 1)
  if method != "none":
    rows[RECEIPT] = (z,)
  return Virtual(tuple(rows), combine=False, hold=3, recheck=method == "recheck")


def identical(candidate: Virtual, trace: Trace) -> bool:
  """Reuse a deterministic trace only if the selector emits exactly the same candidates at every tick."""
  selector = Selection(candidate)
  positions = trace.result.cols["x"][::5]
  if len(positions) != 2 * len(candidate) - 1 or len(trace.decisions) != len(positions):
    raise ValueError("Incomplete control trace")
  return all(selector.at(i, x) == d.candidates for i, (x, d) in enumerate(zip(positions, trace.decisions, strict=True)))


def standing(z: float) -> np.ndarray:
  """Scoring-only 0.60 m square on the lane axis, present for the entire observation interval."""
  gt = np.zeros((END + 1, 11))
  gt[:, 0] = np.arange(END + 1)
  gt[:, 1] = 1
  gt[:, 8] = z
  return gt


def metrics(trace: Trace, baseline: Trace, z: float) -> dict:
  result, c, b = trace.result, trace.result.cols, baseline.result.cols
  active = [i for i, decision in enumerate(trace.decisions) if decision.line is not None]
  person = score(standing(z), result, -BUMPER)
  # Full-horizon differences below apply to the empty scene only.
  start = 10 * RECEIPT
  if not np.array_equal(c["x"][:start + 1], b["x"][:start + 1]):
    raise RuntimeError("Warmup differs before the only receipt")
  return {
    "run": trace.run, "initial_z_m": z, "capture_s": CAPTURE / 10., "capture_range_m": z - float(c["x"][10 * CAPTURE]),
    "receipt_s": RECEIPT / 10., "receipt_x_m": float(c["x"][start]), "receipt_kph": 3.6 * float(c["v_true"][start]),
    "range_m": z - float(c["x"][start]), "first_s": trace.empty["wait_s"], "last_s": active[-1] / 20. if active else None,
    "active_ticks": len(active), "bound_m": trace.decisions[active[0]].line if active else None,
    "empty_end_s": trace.empty["end_s"], "empty_peak_decel": trace.empty["peak_decel"],
    "empty_min_pcm": float(c["pcm_cmd"][start:].min()),
    "extra_decel": float((b["a_true"] - c["a_true"]).max()),
    "max_speed_loss_kph": 3.6 * float((b["v_true"] - c["v_true"]).max()),
    "less_travel_m": float(b["x"][-1] - c["x"][-1]),
    "person_contact": person["contact"], "contact_s": person["contact_s"], "impact_kph": person["impact_kph"],
    "person_stop_s": person["stop_s"], "person_end_s": person["end_s"], "person_peak_decel": person["peak_decel"],
    "person_final_gap_m": z - person["end_front"] - .30,
    **startup(c["can_valid"], c["enabled"]), "blocked_tx": result.blocked_tx, "safety_invalid": result.safety_invalid,
    "can_invalid_after_50": result.can_invalid, "disengagements": len(result.disengagements),
  }


def run(kph: int, plant: str) -> list[dict]:
  """Execute with moving_replay's isolated parameters. A run ID identifies one unique SIL trajectory."""
  if kph not in SPEEDS or plant not in replay.PLANTS:
    raise ValueError("Unknown speed or plant")
  poses = np.repeat(np.eye(4)[None], END + 1, axis=0)
  empty = np.empty((0, 11))
  scene = replay.Window(-1, 0, END, kph / 3.6, poses, empty, empty)
  traces: list[Trace] = []

  def acquire(candidate: Virtual) -> Trace:
    for trace in traces:
      if identical(candidate, trace):
        return trace
    trace = Trace(f"{plant}_{kph}_{len(traces)}", *replay.execute(scene, candidate, plant))
    traces.append(trace)
    return trace

  baseline = acquire(Virtual(((),) * (END + 1), combine=False))
  # Generate a fixed absolute depth using only the unalerted position at receipt.
  x = float(baseline.result.cols["x"][10 * RECEIPT])
  rows = []
  for distance in RANGES:
    z = x + distance
    if (z - x <= 35.) != (distance <= 35.):
      raise RuntimeError("Depth rounding changed boundary classification")
    for method in METHODS:
      trace = acquire(plan(method, z))
      rows.append({"initial_kph": kph, "plant": plant, "method": method, **metrics(trace, baseline, z)})
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected a CSV output")
  tasks = [(speed, plant) for speed in SPEEDS for plant in replay.PLANTS]
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for batch in pool.map(run, *zip(*tasks, strict=True)):
      rows.extend(batch)
      print(batch[0]["plant"], batch[0]["initial_kph"], len({r["run"] for r in batch}), "unique traces", flush=True)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, rows)


if __name__ == "__main__":
  main()
