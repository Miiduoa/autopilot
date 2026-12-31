"""Audit same-tick and short-lived references in paired desktop SIL runs with displaced wheel speed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, brake_metrics as bm, cruise_restart as cr, departure_hold as dh, lead_evidence as ev
from openpilot.tools.corolla_sil import moving_trace, restart_metrics as mt, restart_order as order, restart_reserve as rr
from openpilot.tools.corolla_sil import restart_wheel as wheel, restart_wheel_study as ws


def audit(t, fault, mode, result):
  """Rebuild the original memory and independently verify the permitted window by absolute tick."""
  trial, inputs, events = result
  record, states, _, targets = trial
  r, _, history, _, _ = record
  c = r.cols
  if (not len(events) == len(inputs) == len(history) == len(states) == len(targets) == len(r.t)
      or not c["controls_allowed"][cr.START:].all() or not c["can_valid"][cr.START:].all() or fault.delay):
    raise ValueError("Missing ticks or unexpected wheel setting")
  memory = dh.Memory("depart")
  expiry = rescue = None
  eligible = []
  window = {"original": -1, "same": 0, "next": order.PERIOD}[mode]
  for i, (ready, stopped, reading, original, held) in enumerate(history):
    speed = float(c["vEgo"][i])
    if i >= cr.START:
      speed += fault.bias
      if not ready or (reading is None) != (i >= t.case.cut):
        raise ValueError("Bad approach or missing sample")
    if inputs[i] != (stopped, speed):
      raise ValueError("Private speed bias not reproduced")
    update = i % order.PERIOD == 0
    prior = memory.state.distance
    raw = memory.step(ready, stopped, speed, update, reading)
    if prior is not None and raw.distance is None:
      if expiry is not None or not ready or stopped or prior > max(0., speed)*.01:
        raise ValueError("Unexpected expiry of the previous stop")
      expiry = i
    if expiry is not None and raw.distance is not None:
      raise ValueError("Unexpected new reference")
    age = None if expiry is None else i-expiry
    if age is not None and age <= window and update and reading is None and rescue is None:
      rescue = i
    saved_age = age if age is not None and age <= order.PERIOD and rescue is None else None
    if events[i] != (raw, saved_age, rescue is not None):
      raise ValueError("Unexplained use of a prior reference")
    expected = raw if rescue is None or expiry is None else dh.State(events[expiry-1][0].distance, True)
    if states[i] != expected or targets[i] != rr.pace(t.mode, expected, ready, original or held, c["a_target"][i]):
      raise ValueError("Unexpected state or target")
    if expected.latched and not (original or held):
      eligible.append(i)
  mt.replay(t, record, exact=True)
  action, used = bm.audit(trial[:3], record, "receipt", eligible)
  return expiry, rescue, action, used


def score(t, fault, mode, result, reference):
  trial, _, events = result
  record, states, _, _ = trial
  r, _, _, _, _ = record
  c = r.cols
  cut = t.case.cut
  old = ev.score(t.case.world, t.vehicle, "progress", record, record)
  expiry, rescue, action, used = audit(t, fault, mode, result)
  changes = ws.compare(reference[0], trial)
  if changes["decision_s"] != cr.sec(rescue) or (rescue is not None and rescue != cut):
    raise ValueError("Decision unrelated to the first missing sample")
  n = len(r.t) if rescue is None else rescue
  mt.prefix(reference[0], trial, n)
  if result[1][:n] != reference[1][:n] or events[:n] != reference[2][:n]:
    raise ValueError("Wheel history or expiry changed before a different vote")
  on = next((i for i, s in enumerate(states) if s.latched), None)
  if on is not None and (on != cut or not all(s.latched for s in states[on:])):
    raise ValueError("Unexpected stop lifetime")
  if old["terminal_stop"]:
    if old["restop_s"] is None or np.any(c["v_true"][round(old["restop_s"]*100):]):
      raise ValueError("Unexpected relaunch")
    still = old["end_s"]-old["restop_s"]
  else:
    still = None
  x = c["x"]-c["x"][cr.START]
  loss = None
  if t.case.world == "exit":
    if len(x) != cr.END or np.isfinite(c["gap"][cut:]).any():
      raise ValueError("Expected a complete open road after departure")
    loss = float(reference[0][0][0].cols["x"][-1]-c["x"][-1])
  return {"plant": t.vehicle, "world": t.case.world, "cut_s": cr.sec(cut), "order": mode, "bias_mps": fault.bias,
          "probe_kph": float(c["v_true"][cut]*3.6), "probe_m": float(x[cut]), "to_origin_m": float(old["stop_gap_m"]-x[cut]),
          "prior_m": events[cut-1][0].distance, "expiry_s": cr.sec(expiry),
          "age_s": None if expiry is None else cr.sec(cut-expiry), "rescue_s": cr.sec(rescue),
          "latched_s": cr.sec(on), "held_reference_m": states[cut].distance, "first_vote_s": cr.sec(action), "used": int(used.sum()),
          **{f"vs_original_{k}": v for k, v in changes.items()}, "last_kph": float(c["v_true"][-1]*3.6),
          "four_m_s": cr.sec(cr.first(x >= 4., cr.START)), "still_s": still, "lost_progress_m": loss,
          **{k: old[k] for k in ("stop_gap_m", "launch_s", "restop_s", "terminal_stop", "end_s", "move_m",
                                  "contact_s", "impact_kph", "final_gap_m", "blocked", "can_invalid", "rx_invalid")}}


def detail(t, mode, result):
  """Track the expiry, first loss, vote and received values without interpolating control ticks."""
  selected = {(1500, "original"), (1500, "same"), (1505, "same"), (1505, "next"), (1510, "next")}
  if t.vehicle != "slow" or t.case.world != "ghost" or (t.case.cut, mode) not in selected:
    return
  ((r, _, history, _, _), states, decisions, _), _, events = result
  votes = {d.frame: d.used for d in decisions}
  c = r.cols
  for i in range(1498, 1541):
    raw, _, rescued = events[i]
    yield {"plant": t.vehicle, "world": t.case.world, "cut_s": cr.sec(t.case.cut), "order": mode, "time_s": cr.sec(i),
           "update": i % order.PERIOD == 0, "lead": history[i][2] is not None, "raw_m": raw.distance,
           "latched": states[i].latched, "rescued": rescued, "vote": votes.get(i),
           "sent": bool(c["acc_sent"][i]), "received": float(c["pcm_cmd"][i]), "permit": bool(c["permit_braking"][i]),
           "speed_mps": float(c["v_true"][i]), "gap_m": float(c["gap"][i])}


def study(vehicle, reports, load=order.capture):
  prior = bound_report.read(reports/"restart_wheel.csv")
  runs, rows, trace = {}, [], []
  for t, fault, mode in order.grid(vehicle):
    case = t.case
    result = runs[case, mode] = load(t, fault, mode)
    row = score(t, fault, mode, result, runs[case, "original"])
    if case.cut == wheel.CUT and mode == "original":
      saved, = [p for p in prior if p["plant"] == vehicle and p["world"] == case.world and p["cut_s"] == str(row["cut_s"])
                and p["flag_delay_s"] == "0.0" and p["bias_mps"] == str(fault.bias)]
      moving_trace.verify({k: v for k, v in row.items() if k in saved}, saved)
    if case.cut != order.CUTS[0]:
      prev = replace(case, cut=case.cut-order.PERIOD)
      mt.prefix(runs[prev, mode][0], result[0], prev.cut)
    if case.world == "exit":
      hidden = replace(case, world="ghost")
      ghost = runs[hidden, mode]
      n = len(ghost[0][0][0].t)
      if result[1][:n] != ghost[1] or result[2][:n] != ghost[2]:
        raise ValueError("Different wheel data or saved references in paired runs")
      c = result[0][0][0].cols
      location = float(c["x"][cr.START]+c["gap"][cr.START])
      mt.twin(replace(t, case=hidden), result[0], ghost[0], mt.obstacle(c["x"], c["v_true"], location))
    print(vehicle, case, mode, row["impact_kph"], row["still_s"], flush=True)
    rows.append(row)
    trace.extend(detail(t, mode, result))
  return rows, trace


def write(out, batches):
  rows, traces = zip(*batches, strict=True)
  moving_trace.write(out/"restart_order.csv", [r for batch in rows for r in batch])
  moving_trace.write(out/"restart_order_event.csv", [r for batch in traces for r in batch])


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
    write(args.out, pool.map(study, cr.PLANTS, [args.reports]*len(cr.PLANTS)))


if __name__ == "__main__":
  main()
