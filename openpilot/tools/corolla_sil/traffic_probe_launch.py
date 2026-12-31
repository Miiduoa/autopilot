"""Reconstruct US-101 held-warning lane requests before synthetic lateral motion. PC only."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import lane_intent, ngsim, traffic, traffic_delay, traffic_release
from openpilot.tools.corolla_sil.road_eval import write


def index(data):
  order = np.argsort(data[:, 1], kind="stable")
  frames = data[order, 1].astype(int)
  return order, np.searchsorted(frames, np.arange(frames[-1]+2))


def signal(data, order, offsets, event, timing):
  return traffic_release.veto(traffic_delay.signals(data, order, offsets, event, timing), timing)["held"]


def mask(values):
  if len(values) != 41 or tuple(values[::2][k//2] for k in range(41)) != values:
    raise ValueError("Expected 10 Hz capture held at 20 Hz")
  return f"{sum(int(value) << k for k, value in enumerate(values[::2])):06x}"


def launches(data):
  order, offsets = index(data)
  simulate = lru_cache(maxsize=None)(lane_intent.replay)
  original = traffic_delay.saved("traffic.csv")
  expected = {}
  with (traffic_delay.REPORTS / "traffic_release.csv").open(newline="") as f:
    for r in csv.DictReader(f):
      if r["nudge_s"] == "0.5" and r["policy"] == "held":
        expected[r["kind"], r["timing"]] = r
  rows = []
  summary = {}
  for number, event in enumerate(traffic.events(data), 1):
    speed = float(data[event.anchor-20, 11] * traffic.FT)
    direction = "right" if event.target > event.lane else "left"
    prior = original[number, "absent"]
    if prior["direction"] != direction or prior["kind"] != event.kind or round(speed*3.6, 6) != float(prior["speed_kph"]):
      raise ValueError("Changed US-101 index")
    eligible = bool(prior["request_s"])
    row = {"case": number, "kind": event.kind, "eligible": eligible}
    for timing in traffic_delay.TIMING:
      values = signal(data, order, offsets, event, timing)
      result = simulate(speed, direction, values)
      active = result.request_s is not None
      if result.request_s != (.5 if eligible and not values[10] else None):
        raise ValueError("Changed launch decision")
      late = next((i/20. for i in range(11, 41) if active and values[i]), None)
      if late != result.late_bsm_s:
        raise ValueError("Changed late warning")
      row.update({timing: active, timing+"_late_s": late, timing+"_mask": mask(values)})
      counts = summary.setdefault((event.kind, timing), Counter())
      counts.update(cases=1, eligible=int(eligible), requests=int(active), late=int(late is not None), persisted=int(result.persisted is True))
    rows.append(row)
    if number % 100 == 0:
      print(number, simulate.cache_info(), flush=True)
  if summary.keys() != expected.keys() or any(n != int(expected[k][field]) for k, vals in summary.items() for field, n in vals.items()):
    raise ValueError("Changed release totals")
  print(len(rows), simulate.cache_info(), flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, launches(ngsim.load(args.path)))


if __name__ == "__main__":
  main()
