"""How late can detection content recover relative to the health flag? Simulation only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil import continuity as con, continuity_score, moving_trace, view_replay

RUNS = ("107", "96")
LENGTHS = (2, 3, 10, 15, 20, 30)
POLICIES = ("monitor", "flag", "any")


def summarize(case, start, blind, policy, trial, states, reports):
  args = case, start, "common", policy, trial, states
  continuity_score.audit(*args, reports)
  row = continuity_score.score(*args)
  frame = start+con.DURATION
  receipts = trial[0].world.camera.receipts
  if any(not p.valid or p.stamp != i or p.boxes or p.other for i, p in enumerate(receipts[frame:frame+blind], frame)):
    raise ValueError("Fault should leave status and capture clock intact")
  actual = (frame+blind+case.delay)/10.
  if row["report_s"] is not None and row["report_s"] < actual:
    raise ValueError("Report before content recovered")
  return {"run": case.name, "blind": blind, "policy": policy, "delivery_s": actual,
          "delivery_before_end": actual <= row["until_s"]+1e-10,
          **{k: v for k, v in row.items() if k not in ("run", "fault", "policy")}}


def simulate(case, start, blind, policy, reports):
  trial, states = con.run(case, start, "common", policy, blind=blind)
  return summarize(case, start, blind, policy, trial, states, reports)


def tasks(cases, reports):
  starts = continuity_score.starts([cases[n] for n in RUNS], reports)
  return [(cases[n], starts[n], blind, policy, reports) for n, blind, policy in product(RUNS, LENGTHS, POLICIES)]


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
  lookup = {c.name: c for c in view_replay.study(args.directory, args.reports)}
  work = tasks(lookup, args.reports)
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = list(pool.map(simulate, *zip(*work, strict=True)))
  moving_trace.write(args.out/"continuity_window.csv", rows)


if __name__ == "__main__":
  main()
