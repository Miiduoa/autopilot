"""Audit a 100 Hz displacement memory with a flag delay or speed offset in a private SIL branch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, brake_metrics as bm, cruise_restart as cr, departure_hold as dh, lead_evidence as ev
from openpilot.tools.corolla_sil import moving_trace, restart_metrics as mt, restart_reserve as rr, restart_wheel as wheel


def audit(t, fault, trial, inputs):
  record, states, _, targets = trial
  r, _, history, _, _ = record
  c = r.cols
  if (not len(inputs) == len(history) == len(states) == len(targets) == len(r.t)
      or not c["controls_allowed"][cr.START:].all() or not c["can_valid"][cr.START:].all()):
    raise ValueError("Incomplete wheel trace or loss of authority")
  memory = dh.Memory("depart")
  eligible = []
  for i, (ready, stopped, reading, original, previous) in enumerate(history):
    speed = float(c["vEgo"][i])
    if i >= cr.START:
      stopped = history[i-fault.delay][1]
      speed += fault.bias
      if not ready or (reading is None) != (t.case.cut is not None and i >= t.case.cut):
        raise ValueError("Unexpected missing observation or loss of authority")
    if (stopped, speed) != inputs[i]:
      raise ValueError("Wrong private observation")
    state = memory.step(ready, stopped, speed, i % 5 == 0, reading)
    expected = rr.pace(t.mode, state, ready, original or previous, c["a_target"][i])
    if state != states[i] or targets[i] != expected:
      raise ValueError("Memory or target mismatch")
    if state.latched and not (original or previous):
      eligible.append(i)
  mt.replay(t, record, exact=True)
  return bm.audit(trial[:3], record, "receipt", eligible)


def compare(reference, trial):
  """Compare changes from the clean observation under the same geometry and observation loss."""
  a, b = reference[0], trial[0]
  n = min(len(a[2]), len(b[2]))
  decision = next((i for i in range(n) if reference[3][i] != trial[3][i] or reference[1][i].latched != trial[1][i].latched), None)
  end = n if decision is None else decision
  ev.same(a, b, end, geometry=True)
  if a[2][:end] != b[2][:end]:
    raise ValueError("Unexplained observation change")
  if decision is None:
    if len(a[2]) != len(b[2]) or a[4] != b[4] or a[0].collided != b[0].collided:
      raise ValueError("Different motion without a decision change")
  elif (a[2][end] != b[2][end] or a[3][end//5] != b[3][end//5] or
        any(a[0].cols[k][end] != b[0].cols[k][end] for k in ("x", "v_true", "a_true", "vEgo", "a_target"))):
    raise ValueError("Inputs differ on the first decision")
  delivery = mt.difference(a, b, ("pcm_cmd", "permit_braking"))
  motion = mt.difference(a, b, ("v_true",))
  if ((delivery is not None and (delivery < end or not b[0].cols["acc_sent"][delivery]))
      or (motion is not None and (delivery is None or motion <= delivery))):
    raise ValueError("Motion precedes a different delivery")
  return {"decision_s": cr.sec(decision), "delivery_s": cr.sec(delivery), "motion_s": cr.sec(motion)}


def boundary(clean, delay, at):
  """After scoring, locate zero remaining distance on the clean prefix with a positive speed offset."""
  record, states, _, _ = clean
  speed = record[0].cols["vEgo"]
  moving = [float(speed[i]) for i in range(cr.START, at+1) if not record[2][i-delay][1]]
  initial = states[cr.START-1].distance
  if not moving or initial is None:
    raise ValueError("No displacement reference")
  limit = (initial*100.-sum(moving))/len(moving)
  if limit <= 0. or min(moving)+limit < 0.:
    raise ValueError("Positive offset would not give a linear integral")
  return limit


def score(t, fault, trial, inputs, clean):
  record, states, _, _ = trial
  r, _, history, _, _ = record
  c = r.cols
  old = ev.score(t.case.world, t.vehicle, "progress", record, record)
  first, used = audit(t, fault, trial, inputs)
  arm = next(i for i, s in enumerate(states) if s.distance is not None)
  if arm >= cr.START or states[cr.START].distance is None:
    raise ValueError("Missing previous stop")
  raw_move = next(i for i in range(cr.START, len(history)) if not history[i][1])
  observed = next(i for i in range(cr.START, len(history)) if not inputs[i][0])
  clear = next((i for i in range(cr.START, len(states)) if states[i].distance is None), None)
  rearm = None if clear is None else next((i for i in range(clear+1, len(states)) if states[i].distance is not None), None)
  latch = next((i for i, s in enumerate(states) if s.latched), None)
  at = t.case.cut or wheel.CUT
  prior = states[at-1].distance
  debit = 0. if inputs[at][0] else max(0., inputs[at][1])*.01
  if prior is None or states[at-1].latched or states[at].distance != (prior-debit if prior > debit else None):
    raise ValueError("Unexpected integration order at the probe")
  x = c["x"]-c["x"][cr.START]
  mark = cr.first(x >= 4., cr.START)
  still = None
  if old["terminal_stop"] and old["restop_s"] is not None:
    if np.any(c["v_true"][round(old["restop_s"]*100):]):
      raise ValueError("Unexpected movement after stopping")
    still = old["end_s"]-old["restop_s"]
  changes = compare(clean, trial)
  if changes["decision_s"] is not None and changes["decision_s"] < at/100.:
    raise ValueError("Cannot compare different approach trajectories")
  limit = boundary(clean, fault.delay, at)
  if (fault.bias >= limit) != (states[at].distance is None):
    raise ValueError("Clearance differs from the clean-prefix prediction")
  return {"plant": t.vehicle, "world": t.case.world, "cut_s": cr.sec(t.case.cut),
          "flag_delay_s": cr.sec(fault.delay), "bias_mps": fault.bias, "armed_s": cr.sec(arm),
          "raw_move_s": cr.sec(raw_move), "observed_move_s": cr.sec(observed), "probe_s": cr.sec(at),
          "prior_m": prior, "debit_m": debit, "balance_m": prior-debit, "bias_limit_mps": limit,
          "probe_kph": float(c["v_true"][at]*3.6), "probe_m": float(x[at]), "clear_s": cr.sec(clear),
          "at_clear_m": None if clear is None else float(old["stop_gap_m"]-x[clear]),
          "rearm_s": cr.sec(rearm), "last_memory_m": states[-1].distance,
          "latched_s": cr.sec(latch), "first_vote_s": cr.sec(first), "used": int(used.sum()), **changes,
          "four_m_s": cr.sec(mark), "still_s": still, "last_kph": float(c["v_true"][-1]*3.6),
          **{k: old[k] for k in ("stop_gap_m", "launch_s", "restop_s", "terminal_stop", "end_s", "move_m", "contact_s",
                                  "impact_kph", "final_gap_m", "blocked", "can_invalid", "rx_invalid")}}


def study(vehicle, reports, load=wheel.capture):
  prior = bound_report.read(reports/"restart_reserve.csv")
  table, rows = {}, []
  for t, fault in wheel.grid(vehicle):
    trial, inputs = load(t, fault)
    case = t.case
    table[fault, case] = trial
    clean = table[wheel.Fault(), case]
    mt.prefix(clean, trial, cr.START)
    row = score(t, fault, trial, inputs, clean)
    if fault == wheel.Fault() and case.cut != wheel.CUT:
      saved, = [r for r in prior if r["plant"] == vehicle and r["profile"] == t.profile and r["mode"] == t.mode
                and r["world"] == case.world and r["cut_s"] == str(cr.sec(case.cut) or "")]
      moving_trace.verify(mt.summarize(t, trial), saved)
    if case.cut is not None:
      mt.prefix(table[fault, dh.Scenario("roll8")], trial, case.cut, geometry=False)
    if case.world == "exit":
      c = trial[0][0].cols
      if np.isfinite(c["gap"][wheel.CUT:]).any():
        raise ValueError("Expected an empty lane")
      ghost = table[fault, dh.Scenario("ghost", wheel.CUT)]
      location = float(c["x"][cr.START] + c["gap"][cr.START])
      # The alternative obstacle is used only to verify the independent closed-loop ghost run.
      mt.twin(rr.Trial(vehicle, t.profile, t.mode, dh.Scenario("ghost", wheel.CUT)), trial, ghost,
              mt.obstacle(c["x"], c["v_true"], location))
    rows.append(row)
    print(vehicle, case, fault, row["clear_s"], row["impact_kph"], flush=True)
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a separate output directory")
  args.out.mkdir(parents=True, exist_ok=True)
  with ProcessPoolExecutor(args.jobs) as pool:
    batches = pool.map(study, cr.PLANTS, [args.reports]*len(cr.PLANTS))
    moving_trace.write(args.out/"restart_wheel.csv", [r for batch in batches for r in batch])


if __name__ == "__main__":
  main()
