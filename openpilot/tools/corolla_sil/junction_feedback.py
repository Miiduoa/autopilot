"""Offline geometric sensitivity on fixed synthetic speed traces.

Compare curvature preview with a linear correction in road coordinates.
No steering messages or steering controller are produced. The selected
centerline and along-road travel are assumed known. Position error affects
only the observed cross-track coordinate, never the scored body positions.
"""
import argparse
import cmath
import csv
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.common.hardware import PC
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import STEER_LIMIT_LAT_ACCEL
from openpilot.tools.corolla_sil.junction_path import EXIT_STRAIGHT, Curve, PathResult, _margin, _reference, evaluate_path
from openpilot.tools.corolla_sil.route_turns import path

PREVIEW = .12
DELAYS = (0., .12, .32)
BIAS = (None, 0., -.40, .40)  # None disables feedback; positive is observed left of truth
LENGTH = 5.  # m, illustrative decay length for the linearized error in station


@dataclass
class Trace:
  result: PathResult
  request: np.ndarray
  curvature: np.ndarray
  rear: np.ndarray
  peak_error_m: float


def replay_path(t: np.ndarray, x: np.ndarray, v: np.ndarray, curve: Curve, fingerprint: str, delay: float,
                bias_m: float | None = None, *, preview: float = PREVIEW) -> Trace:
  """Kinematic replay only. A zero delay still cannot see the next time sample."""
  if not PC:
    raise RuntimeError("Desktop simulation only")
  if bias_m is not None and not math.isfinite(bias_m):
    raise ValueError("Expected a finite observation bias")
  # Validate the trace with the original independent preview-only replay.
  comparison = evaluate_path(t, x, v, curve, curve, fingerprint, delay, preview)
  end = curve[0][-1] + EXIT_STRAIGHT
  i = np.flatnonzero((x[:-1] < end) & (np.diff(x) > 0.))
  ds = np.minimum(x[i+1], end) - x[i]
  mid = t[i] + .5 * (t[i+1] - t[i]) * ds / (x[i+1] - x[i])
  # The realized speed limits physical curvature, not the preview request.
  speed = np.interp(mid, t, v)
  accel = np.interp(speed, *STEER_LIMIT_LAT_ACCEL[fingerprint])
  cap = np.divide(accel, speed**2, out=np.full_like(speed, np.inf), where=speed > 0.)

  origin = np.minimum(t[i], mid - delay)
  predicted = np.interp(origin, t, x) + preview * np.interp(origin, t, v)
  request = np.interp(predicted, *curve)
  target, tangent = path(ds, np.interp(x[i] + ds / 2, *curve))
  if bias_m is not None:
    # Number of complete motion intervals by request time. Use the original
    # clock across stops; the last pose remains valid throughout a standstill.
    history = np.searchsorted(t[i+1], origin, side="right")
    rear = np.zeros(len(ds) + 1, dtype=complex)
    heading = np.ones_like(rear)
    for j, h in enumerate(history):
      local = tangent[h].conjugate()
      lateral = ((rear[h] - target[h]) * local).imag + bias_m
      angle = cmath.phase(heading[h] * local)
      # Small-error approximation e'' + 2 e'/L + e/L² = 0 in distance.
      request[j] -= lateral / LENGTH**2 + 2 * angle / LENGTH
      half = .5 * ds[j] * min(cap[j], max(-cap[j], request[j]))
      rotation = cmath.exp(1j * half)
      chord = ds[j] * (math.sin(half) / half if half else 1.)
      rear[j+1] = rear[j] + chord * heading[j] * rotation
      heading[j+1] = heading[j] * rotation**2

  curvature = np.clip(request, -cap, cap)
  rear, heading = path(ds, curvature)
  result = PathResult(_margin(_reference(curve), rear, heading), math.degrees(float(ds @ curvature)), bool(x[-1] >= end))
  if bias_m is None and np.all(mid - delay <= t[i]) and result != comparison:
    raise RuntimeError("Preview-only result diverged from junction_path")
  error = ((rear - target) * tangent.conjugate()).imag
  return Trace(result, request, curvature, rear, float(np.abs(error).max()))


def rows():
  from openpilot.tools.corolla_sil.junction import CASES, PLANTS, RADII, geometry, inputs, replay

  if not PC:
    raise RuntimeError("Desktop simulation only")
  cases = [c for c in CASES if c.name in ("green", "red")]
  for case, direction, plant in product(cases, RADII, PLANTS):
    loop, r = replay(inputs(case, direction), plant, "pace")
    # Reproduce the original float32 CarParams delay, including its rounding.
    lag = float(loop.CP.steerActuatorDelay)
    if loop.sc.curvature != geometry(direction) or not math.isclose(lag, PREVIEW, abs_tol=1e-7):
      raise RuntimeError("Expected the matching synthetic route and original preview duration")
    for delay, bias in product((0., lag, lag + .2), BIAS):
      trace = replay_path(r.t, r.cols["x"], r.cols["v_true"], loop.sc.curvature, loop.CP.carFingerprint, delay, bias, preview=lag)
      motion = trace.result
      yield {"case": case.name, "intended": direction, "plant": plant, "policy": "pace", "delay_s": delay, "preview_s": lag,
             "feedback": bias is not None, "bias_m": bias, "reached_exit_station": motion.exited, "yaw_deg": motion.end_yaw_deg,
             "margin_m": motion.margin_m, "peak_error_m": trace.peak_error_m,
             "clipped_steps": int(np.count_nonzero(trace.curvature != trace.request))}


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    for n, row in enumerate(rows()):
      if n == 0:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(value, 4) if isinstance(value, float) else value for k, value in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
