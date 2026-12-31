"""Sweep fixed capture-distance limits on the existing pedestrian and deceleration windows, offline."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from openpilot.tools.corolla_sil import bound_replay, moving_trace, near_depth, plane_replay


def schedules(directory, cache, windows):
  return {limit: plane_replay.schedules(directory, cache, windows, predict=partial(near_depth.predict, limit=limit))
          for limit in near_depth.LIMITS}


def family(case, plans):
  key = plane_replay.identify(case)
  return {limit: plans[limit][key] for limit in near_depth.LIMITS}


def evaluate(case, variants, reference):
  """Share a row only for identical schedules in this same window, detector, lag and vehicle."""
  rows, by_input = [], {}
  last = case.trial.old.depths
  for limit in near_depth.LIMITS:
    options = variants[limit]
    old, selected, extended = options
    if (old, extended) != (case.trial.old.depths, case.trial.new.depths):
      raise ValueError("Baseline changed between distance settings")
    plane_replay.count((last, selected, extended))
    last = selected
    if selected not in by_input:
      by_input[selected] = limit, plane_replay.evaluate(case, options, reference)
    origin, metrics = by_input[selected]
    rows.append({"limit_m": limit, "same_input_as_m": None if origin == limit else origin, **metrics})
  return rows


def run(args):
  case, variants = args
  return evaluate(case, variants, bound_replay.reference(case))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=2)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "near_replay.csv"):
    parser.error("Expected separate CSV output")
  cases = list(bound_replay.cases(args.directory, args.cache, args.reports, "extended"))
  plans = schedules(args.directory, args.cache, {plane_replay.identify(c)[:4] for c in cases})
  work = [(c, family(c, plans)) for c in cases]
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for group in pool.map(run, work):
      rows.extend(group)
      print(len(rows), group[0]["run"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
