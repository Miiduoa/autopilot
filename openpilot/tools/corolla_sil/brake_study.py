"""Matched independent controller runs and deliberately late loss probes in desktop SIL."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, brake_choice as bc, brake_metrics as m, cruise_restart as cr
from openpilot.tools.corolla_sil import departure_hold as dh, departure_metrics as met, lead_evidence as ev, moving_trace

PRIOR = ("progress", "depart")
MAIN = (*PRIOR, *bc.METHODS)
SWEEP = tuple(dh.Scenario("ghost", i) for i in range(1360, 1450, 20))
FOCUS = dh.Scenario("roll8", 1450)


def capture(case, vehicle, method):
  if method in PRIOR:
    return *dh.capture(case, vehicle, method), []
  return bc.capture(case, vehicle, method)


def events(trial, method):
  (r, _, history, _, _), _, decisions = trial
  decision = {d.frame: d for d in decisions}
  c = r.cols
  for i in (*range(1450, 1470), *range(2080, 2200)):
    yield {"method": method, "t": i/100., "wheel_stop": history[i][1], "speed": float(c["v_true"][i]),
           "stopping": int(c["long_state"][i] == bc.sim.LongCtrlState.stopping), "used": int(decision[i].used),
           "command": float(c["accel_cmd"][i]), "sent": int(c["acc_sent"][i]), "decoded": float(c["pcm_cmd"][i])}


def match_prior(reports, rows):
  saved = {(r["world"], r["cut_s"], r["return_s"], r["method"]): r
           for r in bound_report.read(reports/"departure_hold.csv") if r["method"] in PRIOR and r["plant"] == rows[0]["plant"]}
  if len(saved) != 46:
    raise ValueError("Incomplete previous controls")
  for row in rows:
    if row["method"] in PRIOR:
      k = row["world"], str(row["cut_s"] or ""), str(row["return_s"] or ""), row["method"]
      reference = saved.pop(k)
      moving_trace.verify({field: row[field] for field in reference.keys() & row.keys()}, reference)
  if saved:
    raise ValueError("Missing previous runs")


def paired(a, b, world, vehicle, method):
  result = ev.compare("roll8", world, vehicle, method, a[0], b[0])
  n = result["common_ticks"]
  if (not result["through_end"] or a[1][:n] != b[1][:n]
      or [d for d in a[2] if d.frame < n] != [d for d in b[2] if d.frame < n]):
    raise ValueError("Unaudited use of synthetic truth")
  return {k: result[k] for k in ("common_ticks", "same_packets", "different_gap_s", "a_contact", "b_contact")}


def study(vehicle, reports, load=capture):
  data = {"choice": [], "sweep": [], "rest": [], "rear": [], "pair": [], "twins": [], "events": []}
  table = {}
  for case in (*dh.scenes(), *SWEEP):
    methods = (*MAIN, "rest") if case.cut in bc.REST_CUTS and case.duration is None else MAIN
    for method in methods:
      trial = table[case, method] = load(case, vehicle, method)
      row, rear = m.score(case, vehicle, method, trial, table[case, "progress"][0])
      label = "sweep" if case in SWEEP else "rest" if method == "rest" else "choice"
      data[label].append(row)
      data["rear"].extend(rear)
      if case.cut is not None:
        before = dh.Scenario("roll8" if case.world == "exit" else case.world)
        reference = table[before, method if method != "rest" else "receipt"]
        ev.same(trial[0], reference[0], case.cut, geometry=True)
        if trial[1][:case.cut] != reference[1][:case.cut] or any(d.frame < case.cut for d in trial[2]):
          raise ValueError("Different prior states")
      if case not in SWEEP and case.world != "roll8":
        twin = table[dh.Scenario("roll8", case.cut, case.duration), method]
        data["twins"].append({**met.stamp(case, vehicle, method, None), **paired(twin, trial, case.world, vehicle, method)})
      if method in ("receipt", "rest"):
        other = "command" if method == "receipt" else "receipt"
        result = m.first_difference(table[case, other], trial, (other, method))
        data["pair"].append({**{k: row[k] for k in ("plant", "world", "cut_s", "return_s")}, **result})
      if case == FOCUS and vehicle == "nominal" and method in bc.ALL:
        data["events"].extend(events(trial, method))
      print(vehicle, case, method, row["contact_s"], row["rest_switches"], flush=True)
  match_prior(reports, data["choice"])
  return data


def write(out, results):
  batches = list(results)
  for label in batches[0]:
    moving_trace.write(out/f"brake_{label}.csv", [row for batch in batches for row in batch[label]])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Write to a separate directory")
  args.out.mkdir(parents=True, exist_ok=True)
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.out, pool.map(study, cr.PLANTS, [args.reports]*len(cr.PLANTS)))


if __name__ == "__main__":
  main()
