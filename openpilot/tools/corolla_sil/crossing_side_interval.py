"""Kinematic bounds from a paired non-return control. No new controller and no access to a vehicle."""
import argparse
import math
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, moving_trace

DISTANCE = {"linger": 2.4, "distant": 3.6}
SPEEDS = (1., 1.5, 2., 2.5)
FIRST, LAST = 8., 13.
EPS = .0000051  # guards for five-decimal interpolation times in the saved tables


def interval(front, tail, delay, gap, speed):
  """Onsets whose first possible changed input is too late AND whose entry is by rear clearance.

  Motion starting at tick t leaves the sample at exactly t unchanged. The
  earliest changed exposure is floor(10*t)+1. Require the arrival at or
  after the front edge. If the person reaches the lane before the front
  arrives they then stay in the path, so include front as well as side hits.
  """
  if not (0. < front < tail and delay in (2, 5) and gap > 0. and speed > 0. and
          all(math.isfinite(x) for x in (front, tail, gap, speed))):
    raise ValueError("Invalid non-return geometry")
  if abs(round(front*10)-front*10) <= 10.*EPS:
    raise ValueError("Need unrounded front arrival to resolve a sample boundary")
  start = max(FIRST, (math.floor(10*front)-delay)/10.)
  limit = tail-gap/speed
  end = min(LAST, limit)
  if limit <= LAST+EPS and abs(round(limit*10)-limit*10) <= 10.*EPS:
    raise ValueError("Need unrounded tail arrival to resolve an onset boundary")
  steps = range(int(round(10*start)), math.floor(10*end)+1)
  grid = [i/10. for i in steps]
  if any(abs(t+gap/speed-front) <= EPS for t in grid):
    raise ValueError("Ambiguous corner contact")
  # Durations cover all continuous onsets, not grid counts multiplied by the step.
  width = max(0., end-start)
  after = max(0., end-max(start, front))
  lag = max(0., end-max(start, front-delay/10.))
  n = sum(t >= front for t in grid)
  m = sum(t+delay/10. >= front for t in grid)
  return {"start_s": start if end >= start else None, "end_s": end if end >= start else None, "width_s": width,
          "past_s": after, "transport_s": lag-after, "sample_s": width-lag, "count": len(grid), "past": n, "transport": m-n,
          "sample": len(grid)-m, "front_hits": sum(t+gap/speed < front for t in grid)}


def build(controls, table):
  """Only use the non-return trajectory to predict intervals. Compare to measured returns at 1.5 m/s."""
  index = {(r["plant"], r["delay"], r["scene"], r["rule"]): r for r in table}
  if len(index) != 40 or len(table) != 40:
    raise ValueError("Missing phase grid")
  rows = []
  for row in controls:
    if row["scene"] not in DISTANCE:
      continue
    key = {k: row[k] for k in ("plant", "delay", "scene", "rule")}
    measured = index.pop(tuple(key.values()))
    if any(row[k] != measured[k] for k in ("front_s", "tail_s")):
      raise ValueError("Wrong non-return control")
    if not row["front_s"]:
      if row["terminal_stop"] != "True" or row["rule"] != "buffer" or row["scene"] != "linger" or "l" in measured["reasons"]:
        raise ValueError("Unexpected non-passing control")
      continue
    f, b = float(row["front_s"]), float(row["tail_s"])
    for speed in SPEEDS:
      result = interval(f, b, int(row["delay"]), DISTANCE[row["scene"]]-1.2, speed)
      if speed == 1.5:
        start, end = result["start_s"], result["end_s"]
        expected = [start is not None and start <= i/10. <= end for i in range(80, 131)]
        if result["front_hits"] or expected != [code == "l" for code in measured["reasons"]]:
          raise ValueError("Observed late contacts outside the derived window")
      rows.append({**key, "speed_mps": speed, "front_s": f, "tail_s": b, **result})
  if index:
    raise ValueError("Unmatched phase row")
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  data = [bound_report.read(args.reports/(name+".csv")) for name in ("crossing_side", "crossing_side_phase")]
  rows = build(*data)
  args.out.mkdir(parents=True, exist_ok=True)
  moving_trace.write(args.out/"crossing_side_interval.csv", rows)


if __name__ == "__main__":
  main()
