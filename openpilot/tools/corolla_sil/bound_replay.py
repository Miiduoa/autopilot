"""Isolated delayed crossing experiment. No commands leave the desktop SIL."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_selection as select
from openpilot.tools.corolla_sil import camera_pedestrian, crossing_replay, moving_replay, moving_trace, recheck_response
from openpilot.tools.corolla_sil.recovery_single import check_prefix


@dataclass(frozen=True)
class Case:
  mode: str
  trial: crossing_replay.Trial
  saved: dict


def cases(directory: Path, cache: Path, reports: Path, mode: str):
  table = {"extended": "crossing_replay", "confirmed": "crossing_checked"}[mode]
  with (reports / (table + ".csv")).open(newline="") as f:
    previous = list(csv.DictReader(f))
  work = crossing_replay.tasks(directory, cache, reports, require_prior=mode == "confirmed")
  for trial, saved in zip(work, previous[1::2], strict=True):
    identity = {k: trial.prior[k] for k in ("run", "source", "method", "hold", "plant", "seq", "start", "end")}
    moving_trace.verify({**identity, "extended": True}, saved)
    yield Case(mode, trial, saved)


def reference(case: Case):
  trial = case.trial
  metrics, result, decisions = crossing_replay.execute(trial, trial.new)
  shadow = crossing_replay.shadow(trial.old, result, decisions, metrics["end_s"])
  moving_trace.verify({**metrics, **shadow}, case.saved)
  return metrics, result, decisions


def simulate(scene, plant, base, expanded, policy):
  def factory(lines, speed, vehicle):
    loop = moving_replay.Replay(lines, speed, vehicle)
    loop.selection = select.Dual(base, expanded, policy)
    return loop

  # The existing static reference audit concerns a single history.
  # Remove that diagnostic on the combined run and verify each history below.
  return moving_replay.execute(scene, replace(expanded, reference=None), plant, loop_factory=factory)


def compare(trial, ref, policy):
  """Replay whenever the policy would diverge, even if the first change is after the scored contact."""
  old, new = trial.old, trial.new
  _, prior, log = ref
  inputs = select.overlays(old, new, prior.cols["x"], log)
  select.verify(inputs, log, "reference")
  indices = select.interventions(inputs, policy)
  first = None
  if len(indices):
    first = int(indices[0])/20.
    metrics, result, decisions = simulate(trial.scene, trial.plant, old, new, policy)
    check_prefix(result, prior, first)
    inputs = select.overlays(old, new, result.cols["x"], decisions)
  else:
    metrics, result, decisions = ref
  source = select.verify(inputs, decisions, policy)
  changed = [i for i, arm in enumerate(source) if arm == 0]
  if (changed[0]/20. if changed else None) != first:
    raise ValueError("Changed decision before the first opportunity")
  return metrics, result, decisions, inputs, changed


def evaluate(case: Case, ref, policy):
  trial = case.trial
  metrics, result, _, inputs, changed = compare(trial, ref, policy)
  baseline, prior, _ = ref
  c = result.cols
  camera_pedestrian.startup(c["can_valid"], c["enabled"])
  scene = trial.scene
  cutoff = min(metrics["end_s"], baseline["end_s"])
  sample = result.t <= cutoff + 1e-10
  dv = 3.6 * (c["v_true"][sample] - prior.cols["v_true"][sample])
  delta = c["x"][sample] - prior.cols["x"][sample]
  gps_end = metrics["gps_contact_s"] if metrics["gps_contact"] else float(result.t[-1])
  before = [i for i in changed if i / 20. <= metrics["end_s"] + 1e-10]
  restored = sum(inputs[i][1].line is None for i in before)
  info = {k: case.saved[k] for k in ("run", "source", "method", "plant", "seq", "start", "end")}
  info.update(mode=case.mode, policy=policy, first_s=None if not changed else changed[0]/20.,
              total_changes=len(changed), restored=restored, nearer_ticks=len(before)-restored,
              gps_changes=sum(i/20. <= gps_end + 1e-10 for i in changed), shared_end_s=cutoff,
              max_slower_kph=float(-dv.min()), max_faster_kph=float(dv.max()), max_shift_m=float(np.abs(delta).max()))
  fields = ("contact", "contact_id", "contact_type", "contact_s", "impact_kph", "wait_s", "waiting_ticks", "end_s",
            "stop_s", "restarts", "occupied_restarts", "terminal_stop", "peak_decel", "gps_contact", "gps_contact_s", "gps_impact_kph")
  info.update({k: metrics[k] for k in fields})
  for prefix, gt in (("", scene.gt), ("gps_", scene.gps_gt)):
    data = recheck_response.separation(gt, result, metrics[prefix + "contact"]) if changed else metrics
    for col in ("gap_m", "nearest_id", "contact_mask"):
      info[prefix+col] = data[col if changed else prefix+col]
  return info


def run(case: Case):
  ref = reference(case)
  return [evaluate(case, ref, policy) for policy in select.POLICIES]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
  args = parser.parse_args()
  if args.csv.suffix != ".csv" or (args.csv.resolve().parent == args.reports.resolve() and args.csv.name != "bound_replay.csv"):
    parser.error("Expected a separate CSV output")
  rows = []
  with ProcessPoolExecutor(args.jobs) as pool:
    for mode in ("confirmed", "extended"):
      for group in pool.map(run, cases(args.directory, args.cache, args.reports, mode)):
        rows.extend(group)
        print(mode, len(rows)//2, group[0]["run"], flush=True)
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
