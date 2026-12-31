"""Score the matched initial-approach, post-stop, and recorded-cue experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, cruise_restart as cr, moving_trace, restart_curves as curves
from openpilot.tools.corolla_sil import restart_metrics as scores, restart_rear, restart_reserve as rr


def reference(row, reports):
  source = "brake_choice" if row["cut_s"] is None else "brake_sweep"
  prior, = [r for r in bound_report.read(reports/f"{source}.csv")
            if r["world"] == row["world"] and r["plant"] == row["plant"] and r["method"] == "receipt"
            and r["cut_s"] == str(row["cut_s"] or "")]
  # Previous delay_s was launch wait. Current delay_s is independent brake delay.
  moving_trace.verify({**{k: v for k, v in row.items() if k in prior}, "delay_s": row["launch_wait_s"]}, prior)


def detail(t, trial):
  (r, _, history, _, _), _, _, targets = trial
  c = r.cols
  for i in range(1075, min(1591, len(r.t)), 5):
    yield {"profile": t.profile, "mode": t.mode, "time_s": i/100., "target": float(c["a_target"][i]),
           "applied": float(targets[i]), "wheel_stop": history[i][1], "command": float(c["accel_cmd"][i]),
           "received": float(c["pcm_cmd"][i]), "speed": float(c["v_true"][i]), "gap": float(c["gap"][i])}


def study(vehicle, reports, load=rr.capture):
  table, geometries = {}, {}
  data = {"reserve": [], "alternate": [], "rear": [], "changes": [], "twins": [], "detail": [], "recorded": []}
  count = 0
  first = None
  for t in rr.grid():
    if t.vehicle != vehicle:
      continue
    trial = table[t] = load(t)
    if first is None:
      first = trial
    scores.prefix(first, trial, cr.START+1)
    row = scores.summarize(t, trial)
    data["reserve"].append(row)
    pure, case = replace(t, mode="receipt"), t.case
    if t.profile == "base" and t.mode == "receipt" and (case.world == "ghost" or case.cut is None):
      reference(row, reports)
      count += 1
    if case.cut is not None:
      before = replace(t, case=rr.dh.Scenario("roll8" if case.world == "exit" else case.world))
      if before in table:
        scores.prefix(table[before], trial, case.cut)
    if t.mode == "pace":
      data["changes"].append({"segment": None, "onset": None, **scores.compare(t, table[pure], trial)})
    if case.world == "roll8":
      source = table[replace(t, profile="base")]
      result = geometries[t] = scores.sensitivity(t, trial, source)
      data["alternate"].append(result)
      if case.cut == 1400:
        data["rear"].extend(restart_rear.evaluate(t, trial, table[pure]))
    else:
      other = replace(t, case=replace(case, world="roll8"))
      data["twins"].append(scores.twin(t, table[other], trial, geometries[other]))
      if t.vehicle == "slow" and t.profile in ("base", "delay") and case.cut == 1400 and case.world == "ghost":
        data["detail"].extend(detail(t, trial))
    print(t, row["impact_kph"], row["terminal_stop"], flush=True)
  if count != 4 or first is None:
    raise ValueError("Incomplete prior references")
  for t, curve in curves.grid():
    if t.vehicle != vehicle:
      continue
    result = table[t, curve] = load(t, curve=curve)
    scores.prefix(first, result, cr.START+1)
    row = scores.summarize(t, result)
    data["recorded"].append({**curve.row(), **row})
    if t.mode == "pace":
      ref = table[replace(t, mode="receipt"), curve]
      data["changes"].append({"segment": curve.segment, "onset": curve.onset, **scores.compare(t, ref, result)})
    print(curve.segment, t, row["impact_kph"], flush=True)
  return data


def write(out, batches):
  batches = list(batches)
  for name in batches[0]:
    moving_trace.write(out/f"restart_{name}.csv", [row for batch in batches for row in batch[name]])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Write outside the frozen references")
  args.out.mkdir(parents=True, exist_ok=True)
  with ProcessPoolExecutor(args.jobs) as executor:
    write(args.out, executor.map(study, cr.PLANTS, [args.reports]*len(cr.PLANTS)))


if __name__ == "__main__":
  main()
