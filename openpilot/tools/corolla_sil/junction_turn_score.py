"""Pair a straightened road proxy and a rotating car on the same right-turn SIL trace."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import junction_turn_geometry as geo
from openpilot.tools.corolla_sil.junction_conflicts import Actor, interval
from openpilot.tools.corolla_sil.junction_feedback import replay_path
from openpilot.tools.corolla_sil.junction_turn import CASES, METHODS, verify
from openpilot.tools.corolla_sil.moving_trace import write
from openpilot.tools.corolla_sil.route_turns import EXTRA_DELAY

EXIT = geo.CURVE[0][-1]
SECTIONS = {"before": 41., "arc": 60., "exit": EXIT, "after": EXIT + 5.}
TIMES = np.arange(16, 113)/4.  # pedestrian passes reference center, absolute seconds
TOLERANCE = .001


def proxy(m: geo.Motion, station: float) -> tuple[float, float]:
  # The existing straight test measures actor offset from the initial front
  # bumper. Our road station here is measured from the initial rear axle.
  actor = Actor("person", station-geo.FRONT, 2*geo.HALF, 2*geo.HALF, geo.WALK)
  span = interval(m.t, m.x, actor)
  if span is None:
    raise ValueError("Incomplete straight proxy")
  return span[0] - actor.half_time, span[1] + actor.half_time


def mask(span):
  return (TIMES >= span[0]) & (TIMES <= span[1])


def difference(a, b) -> float:
  return a[1] - a[0] - max(0., min(a[1], b[1])-max(a[0], b[0]))


def compare(m: geo.Motion, station: float, sign: int) -> dict:
  straight = proxy(m, station)
  if not TIMES[0] <= straight[0] <= straight[1] <= TIMES[-1]:
    raise ValueError("Censored proxy")
  for count in (8, 32, 128, 512):
    s = geo.samples(m, station, count)
    lo, hi = s.intervals(sign, False)
    inner = geo.connected(lo, hi)
    outer = geo.connected(*s.intervals(sign, True))
    if not TIMES[0] <= outer[0] <= inner[0] <= inner[1] <= outer[1] <= TIMES[-1]:
      raise ValueError(f"Unbounded or censored crossing-time interval: {station} {inner} {outer}")
    if max(inner[0]-outer[0], outer[1]-inner[1]) <= TOLERANCE and np.array_equal(mask(inner), mask(outer)):
      break
  else:
    raise ValueError("Timing or grid classification unresolved")
  predicted, actual = mask(straight), mask(inner)
  extra, removed = TIMES[actual & ~predicted], TIMES[predicted & ~actual]
  at = yaw = local_x = local_y = None
  if len(extra):
    # A sampled witness, not a claim about the exact first contact time.
    j = np.flatnonzero((lo <= extra[0]) & (extra[0] <= hi))[0]
    at = float(s.t[j])
    yaw = float(np.degrees(np.angle(s.heading[j])))
    local = (1j*sign*geo.WALK*(at-extra[0])-s.rear[j])*s.heading[j].conjugate()
    local_x, local_y = float(local.real), float(local.imag)
  return {"proxy_first_s": straight[0], "proxy_last_s": straight[1],
          "possible_first_s": outer[0], "witness_first_s": inner[0], "witness_last_s": inner[1], "possible_last_s": outer[1],
          "miss_low_s": difference(inner, straight), "miss_high_s": difference(outer, straight),
          "over_low_s": difference(straight, outer), "over_high_s": difference(straight, inner),
          "proxy_hits": int(predicted.sum()), "body_hits": int(actual.sum()), "miss": len(extra), "over": len(removed),
          "miss_center_s": float(extra[0]) if len(extra) else None, "witness_s": at, "yaw_vs_road_deg": yaw,
          "person_forward_m": local_x, "person_left_m": local_y, "substeps": count}


def rows(directory: Path):
  for plant, ms in CASES:
    with np.load(directory / f"{plant}_{ms}.npz", allow_pickle=False) as source:
      data = dict(source)
    if int(data["ms"]) != ms or str(data["plant"]) != plant:
      raise ValueError("Unexpected trace key")
    verify(data, plant, ms)
    t = data["t"]
    lag = float(data["lag"])
    for i, method in enumerate(METHODS):
      x, v = data["x"][i], data["v"][i]
      baseline = {}
      for delay in (lag, lag+EXTRA_DELAY):
        trace = replay_path(t, x, v, geo.CURVE, str(data["fingerprint"]), delay, preview=lag)
        m = geo.motion(t, x, trace)
        for name, station in SECTIONS.items():
          for sign in (1, -1):
            measured = compare(m, station, sign)
            active = mask((measured["witness_first_s"], measured["witness_last_s"]))
            prior = baseline.setdefault((name, sign), active)
            yield {"plant": plant, "onset_ms": ms, "method": method, "delay_s": delay, "margin_m": trace.result.margin_m,
                   "section": name, "station_m": station, "direction": "to_left" if sign > 0 else "to_right",
                   **measured, "delay_added": int((active & ~prior).sum()), "delay_removed": int((prior & ~active).sum())}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(rows(args.directory)))


if __name__ == "__main__":
  main()
