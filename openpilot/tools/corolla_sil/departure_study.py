"""Run the matched release, timing and lane-exit experiments and write reproducible CSVs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, cruise_restart as cr, departure_hold as dh, departure_metrics as met
from openpilot.tools.corolla_sil import lead_evidence as ev, moving_trace


def study(vehicle, reports, load=dh.capture):
  prior = {(r["trial"], r["cut_s"]): r for r in bound_report.read(reports/"lead_stability.csv")
           if r["mode"] == "progress" and r["plant"] == vehicle and r["probe"] == "False"}
  verified = set()
  data = {"hold": [], "timing": [], "confirm": [], "events": [], "rear": [], "pairs": [], "extended": [], "late": []}
  table = {}
  delays = (None, *dh.DELAYS) if vehicle == "nominal" else (None,)
  for delay in delays:
    for case in dh.scenes():
      if delay is not None and (case.cut not in dh.TIMING_CUTS or case.duration is not None or case.world == "exit"):
        continue
      methods = (*dh.MODES, "confirm") if delay is None and case.cut in dh.CONFIRM_CUTS else dh.MODES
      for mode in methods:
        trial = table[case, mode, delay] = load(case, vehicle, mode, delay)
        control = table[case, "progress", delay][0]
        row, events, rear = met.score(case, vehicle, mode, trial, control, delay)
        label = "confirm" if mode == "confirm" else "hold" if delay is None else "timing"
        data[label].append(row)
        data["events"].extend(events)
        if case == dh.Scenario("ghost", 1450) and delay is None and mode != "stopped":
          r = trial[0][0]
          for i in range(1445, len(r.t)):
            if i % 5 and not r.cols["acc_sent"][i]:
              continue
            data["late"].append({"plant": vehicle, "method": mode, "t": i/100., "latched": int(trial[1][i].latched),
                                 **{k: float(r.cols[k][i]) for k in ("a_target", "accel_cmd", "pcm_cmd", "acc_sent", "permit_braking",
                                                                     "v_true", "gap")}})
        data["rear"].extend(rear)
        if case.world != "exit" and row["contact_s"] is None and not row["terminal_stop"]:
          longer, state = load(case, vehicle, mode, delay, extend=True)
          ev.same(trial[0], longer, cr.END, geometry=True)
          if trial[0][2] != longer[2][:cr.END] or trial[1] != state[:cr.END]:
            raise ValueError("Different decisions when extending the horizon")
          met.reconstruct(longer, vehicle, delay)
          met.audit(case, mode, (longer, state), longer)
          after = ev.score(case.world, vehicle, "progress", longer, longer, end=cr.END+dh.ld.EXTENSION)
          data["extended"].append({**met.stamp(case, vehicle, mode, delay), "at_2199_kph": row["last_kph"],
                                   **{k: after[k] for k in ("restop_s", "move_m", "final_gap_m", "contact_s", "terminal_stop", "end_s")}})
        print(vehicle, case, mode, delay, row["move_m"], row["impact_kph"], flush=True)

        if delay is None and case.cut is not None:
          before = dh.Scenario("roll8" if case.world == "exit" else case.world)
          nominal = table[before, "depart" if mode == "confirm" else mode, None]
          ev.same(trial[0], nominal[0], case.cut, geometry=True)
          if trial[1][:case.cut] != nominal[1][:case.cut]:
            raise ValueError("Unexpected change before loss")
        if delay is not None:
          # Vary the starting delay only. Inputs must match up to the first physical movement.
          original = table[case, mode, None]
          n = min(cr.first(x[0][0].cols["v_true"] > 0., cr.START) or cr.END for x in (trial, original))
          ev.same(trial[0], original[0], n, geometry=True)
        if case.world != "roll8":
          other = dh.Scenario("roll8", case.cut, case.duration)
          a = table[other, mode, delay]
          pair = ev.compare(other.world, case.world, vehicle, mode, a[0], trial[0])
          n = pair["common_ticks"]
          if not pair["through_end"] or a[1][:n] != trial[1][:n]:
            raise ValueError("Paired histories diverged")
          data["pairs"].append({**met.stamp(case, vehicle, mode, delay), **{k: pair[k] for k in
                                ("common_ticks", "same_packets", "different_gap_s", "a_contact", "b_contact")}})
        reference = case.world, "" if case.cut is None else str(case.cut/100.)
        if delay is None and mode == "progress" and case.duration is None and reference in prior:
          saved = prior[reference]
          moving_trace.verify({k: v for k, v in row.items() if k in saved}, saved)
          verified.add(reference)
  if len(verified) != 8:
    raise ValueError("Incomplete previous-round controls")
  return data


def write(out, results):
  batches = list(results)
  for label in batches[0]:
    moving_trace.write(out/f"departure_{label}.csv", [row for batch in batches for row in batch[label]])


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
