"""Offline receipt-phase sweep of a single anonymous report in the longitudinal SIL.

Receipt moves on the 10 Hz clock, also changing the controller's prior state.
ACC transmission phase is observed, not independently randomized. Neither
pedestrian scores nor the no-detection reference enter the control loop.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import moving_replay as replay
from openpilot.tools.corolla_sil.camera_pedestrian import startup
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual
from openpilot.tools.corolla_sil.recheck_control import END, Trace, identical, standing
from openpilot.tools.corolla_sil.road_eval import write

FRAMES = range(10, 25)
RANGE_M = 38.50
KPH = 54


def single(frame: int, z: float) -> Virtual:
  if frame not in FRAMES or not np.isfinite(z) or z < RANGE_M:
    raise ValueError("Expected a valid receipt frame and absolute depth")
  depths: list[tuple[float, ...]] = [()] * (END + 1)
  depths[frame] = (z,)
  return Virtual(tuple(depths), combine=False, hold=3, recheck=True)


def reversal(ticks: np.ndarray, values: np.ndarray) -> tuple[float | None, float | None]:
  """Time of the first negative sample and first subsequent positive sample, ignoring numerical noise."""
  if ticks.shape != values.shape or ticks.ndim != 1 or (np.diff(ticks) <= 0).any() or not np.isfinite(values).all():
    raise ValueError("Invalid reversal samples")
  negative = np.flatnonzero(values < -1e-6)
  if not len(negative):
    return None, None
  first = ticks[negative[0]]
  positive = ticks[(ticks > first) & (values > 1e-6)]
  return float(first) / 100., float(positive[0]) / 100. if len(positive) else None


def response(trace: Trace, baseline: Trace, start: int, expiry: int, until: float) -> dict:
  """100 Hz tick indices, through the last sample at or before the earlier contact."""
  c, b = trace.result.cols, baseline.result.cols
  ticks = np.flatnonzero(trace.result.t <= until + 1e-10)
  ticks = ticks[ticks >= start]
  sent = ticks[c["acc_sent"][ticks] == 1]
  if not len(sent):
    raise RuntimeError("No ACC message after selection")
  pcm = c["pcm_cmd"][sent]
  neg, pos = reversal(sent, pcm)
  drop, rise = reversal(sent, pcm - b["pcm_cmd"][sent])
  row = {
    "phase": start % 3, "first_send_s": int(sent[0]) / 100., "send_delay_ms": 10 * (int(sent[0]) - start),
    "active_sends": int(np.count_nonzero(sent < expiry)), "compare_end_s": until,
    "min_target": float(c["a_target"][ticks].min()), "min_actuator": float(c["accel_cmd"][ticks].min()),
    "min_pcm": float(pcm.min()), "max_pcm": float(pcm.max()), "negative_pcm_s": neg, "positive_pcm_s": pos,
    "pcm_below_s": drop, "pcm_above_s": rise,
  }
  for signal, field in (("a_true", "accel"), ("v_true", "speed"), ("x", "travel")):
    below, above = reversal(ticks, c[signal][ticks] - b[signal][ticks])
    row[field + "_below_s"] = below
    row[field + "_above_s"] = above
  return row


def measure(plant: str, frame: int, z: float, trace: Trace, baseline: Trace) -> dict:
  result = trace.result
  c, b = result.cols, baseline.result.cols
  receipt = frame * 10
  active = [i * 5 for i, d in enumerate(trace.decisions) if d.line is not None]
  if active and (active != list(range(active[0], active[-1] + 5, 5)) or active[0] <= receipt or active[-1] >= receipt + 40):
    raise RuntimeError("Unexpected retained interval")
  start = active[0] if active else len(result.t)
  for field in ("x", "v_true", "a_true", "enabled", "can_valid", "acc_sent", "a_target", "accel_cmd", "pcm_cmd"):
    end = start + int(field in ("x", "v_true", "a_true"))
    if not np.array_equal(c[field][:end], b[field][:end]):
      raise RuntimeError(f"Prefix divergence in {field}")
  if not np.isclose(z - c["x"][receipt], RANGE_M, rtol=0., atol=1e-10):
    raise RuntimeError("Unexpected range at receipt")
  person = standing(z)
  hit = score(person, result, -BUMPER)
  ref = score(person, baseline.result, -BUMPER)
  both = hit["contact"] and ref["contact"]
  # Empty-road metrics cover the full episode. Both person scores are cut at their own first contact.
  row = {
    "plant": plant, "initial_kph": KPH, "receipt_frame": frame, "capture_s": (frame - 2) / 10.,
    "capture_range_m": z - float(c["x"][receipt - 20]), "receipt_s": frame / 10.,
    "receipt_x_m": float(c["x"][receipt]), "receipt_kph": float(c["v_true"][receipt]) * 3.6,
    "range_m": RANGE_M, "initial_z_m": z, "active_ticks": len(active),
    "first_s": start / 100. if active else None, "last_s": active[-1] / 100. if active else None,
    "expiry_s": (active[-1] + 5) / 100. if active else None,
    "bound_m": trace.decisions[start // 5].line if active else None,
    "empty_end_s": trace.empty["end_s"], "empty_peak_decel": trace.empty["peak_decel"],
    "empty_min_pcm": float(c["pcm_cmd"][receipt:].min()),
    "extra_decel": float((b["a_true"] - c["a_true"]).max()),
    "max_speed_loss_kph": 3.6 * float((b["v_true"] - c["v_true"]).max()),
    "max_speed_gain_kph": 3.6 * float((c["v_true"] - b["v_true"]).max()),
    "less_travel_m": float(b["x"][-1] - c["x"][-1]),
    "contact_s": hit["contact_s"], "impact_kph": hit["impact_kph"], "ref_contact_s": ref["contact_s"], "ref_impact_kph": ref["impact_kph"],
    "delta_ms": 1000. * (hit["contact_s"] - ref["contact_s"]) if both else None,
    "delta_kph": hit["impact_kph"] - ref["impact_kph"] if both else None,
    **startup(c["can_valid"], c["enabled"]), "blocked_tx": result.blocked_tx, "safety_invalid": result.safety_invalid,
    "can_invalid_after_50": result.can_invalid, "disengagements": len(result.disengagements),
  }
  if active:
    row.update(response(trace, baseline, start, active[-1] + 5, min(hit["end_s"], ref["end_s"])))
  return row


def run(plant: str) -> list[dict]:
  poses = np.repeat(np.eye(4)[None], END + 1, axis=0)
  empty = np.empty((0, 11))
  scene = replay.Window(-1, 0, END, KPH / 3.6, poses, empty, empty)
  blank = Virtual(((),) * (END + 1), combine=False)
  baseline = Trace("none", *replay.execute(scene, blank, plant))
  startup(baseline.result.cols["can_valid"], baseline.result.cols["enabled"])
  rows = []
  for frame in FRAMES:
    z = float(baseline.result.cols["x"][10 * frame]) + RANGE_M
    candidate = single(frame, z)
    trace = baseline if identical(candidate, baseline) else Trace(str(frame), *replay.execute(scene, candidate, plant))
    rows.append(measure(plant, frame, z, trace, baseline))
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected CSV output")
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = [r for batch in pool.map(run, replay.PLANTS) for r in batch]
  # Preserve empty command fields for a no-selection case even when it comes first.
  columns = dict.fromkeys(k for r in rows for k in r)
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  write(args.csv, [columns | r for r in rows])


if __name__ == "__main__":
  main()
