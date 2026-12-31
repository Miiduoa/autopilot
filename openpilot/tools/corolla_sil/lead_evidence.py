"""Score stop decisions, ambiguous observations and first contact in matched desktop trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openpilot.tools.corolla_sil import bound_report, cruise_restart as cr, lead_departure as ld, moving_trace

STREAMS = ("x", "v_true", "a_true", "vEgo", "aEgo", "enabled", "lead_present", "lead_radar", "should_stop",
           "a_target", "long_state", "accel_cmd", "pcm_cmd", "acc_sent", "permit_braking", "controls_allowed", "can_valid",
           "cancel_req", "stock_aeb", "acc_cut_in", "speed_limit")
PAIRS = (*ld.TWINS, ("empty", "cut"), ("blind", "both250"), ("move250", "both250"))


def capture(name, vehicle, mode, kind=1, *, silent_from=None, extend=False):
  r, loop = ld.run(name, vehicle, mode, kind, silent_from=silent_from, extend=extend)
  return r, loop.status, loop.history, loop.samples, loop.car.plant.v


def observations(record):
  r, status, history, samples, _ = record
  n = len(r.t)
  if (n != len(history) or len(status) != n+int(r.collided) or len(samples) != (n+4)//5 or
      r.can_invalid or r.safety_invalid or r.blocked_tx or not r.cols["enabled"][100:].all()):
    raise ValueError("Missing frames, invalid safety checks or inactive control")
  if np.any(r.cols["gap"] <= 0.) or np.any(np.diff(r.cols["x"]) < 0.):
    raise ValueError("Invalid recorded motion")
  # Check that only the latest completed model/radar update feeds the guard at each control tick.
  for i, (points, packet) in enumerate(samples):
    radar = SimpleNamespace(points=[SimpleNamespace(trackId=k, dRel=d, yRel=y, vRel=v) for k, d, y, v in points])
    with ld.sim.log.ModelDataV2.from_bytes(packet) as model:
      observed = ld.read(radar, model)
    if any(tick[2] != observed for tick in history[i*5:i*5+5]):
      raise ValueError("Decision input differs from the latest received packet")
  return history


def same(a, b, n, *, geometry=False):
  """Exact comparisons. Contact stops a trial before the next sensing and decision tick."""
  if n > min(len(a[0].t), len(b[0].t)) or n <= 0:
    raise ValueError("Bad comparison length")
  if a[1][:n] != b[1][:n] or a[3][:(n+4)//5] != b[3][:(n+4)//5] or a[0].sources[:n] != b[0].sources[:n]:
    raise ValueError("Different vehicle status or sensor observations")
  for key in STREAMS + (("gap", "v_lead") if geometry else ()):
    np.testing.assert_array_equal(a[0].cols[key][:n], b[0].cols[key][:n], err_msg=key)


def audit(mode, record, baseline):
  r, _, _, _, _ = record
  history = observations(record)
  guard = ld.Watch(mode)
  extra = []
  active = False
  for i, (available, stopped, signal, original, held) in enumerate(history):
    if not available or not stopped:
      guard.reset()
      active = False
    if i % 5 == 0:
      active = guard.step(available, stopped, signal)
    if held != active or original != bool(r.cols["should_stop"][i]):
      raise ValueError("Unexplained planner or hold state")
    if held and not original:
      if mode == "base" or not available or not stopped or guard.anchor is None:
        raise ValueError("Additional hold without a received standstill flag and reference")
      extra.append(i)
  until = min(len(r.t), len(baseline[0].t))
  first = extra[0] if extra else until
  if first >= until and len(r.t) != len(baseline[0].t):
    raise ValueError("Different endpoints without a decision change")
  same(record, baseline, min(first, until), geometry=True)
  if first < until:
    if first % 5 or not cr.START <= first or baseline[2][first][3] or record[3][first//5] != baseline[3][first//5]:
      raise ValueError("Unmatched first intervention")
  return extra


def score(name, vehicle, mode, record, baseline, kind=1, *, end=cr.END):
  extra = audit(mode, record, baseline)
  r, _, history, _, next_speed = record
  c, n = r.cols, len(r.t)
  stop = cr.first(c["v_true"] == 0.)
  if stop is None or stop >= cr.START:
    raise ValueError("No initial stop")
  launch = cr.first(c["v_true"] > 0., stop)
  restop = None if launch is None else cr.first(c["v_true"] == 0., launch)
  positive = cr.first((c["acc_sent"] == 1.) & (c["pcm_cmd"] > .05) & (c["cancel_req"] == 0.), cr.START)
  lost = cr.first(c["lead_present"] == 0., cr.START)
  back = None if lost is None else cr.first(c["lead_present"] == 1., lost)
  brake = None if launch is None else cr.first((c["acc_sent"] == 1.) & (c["pcm_cmd"] < 0.) &
                                                (c["cancel_req"] == 0.) & (c["permit_braking"] == 1.), launch)
  contact = impact = None
  travel = c["x"][-1]-c["x"][stop]
  if r.collided:
    if c["v_lead"][-1] != 0. or not np.isfinite(c["gap"][-1]):
      raise ValueError("Expected a static obstacle at first contact")
    dt, velocity = cr.contact(c["gap"][-1], c["v_true"][-1], next_speed)
    contact, impact = float(r.t[-1]+dt), float(velocity*3.6)
    travel += c["gap"][-1]
  elif n != end:
    raise ValueError("Incomplete comparison")
  final = 0. if r.collided else float(c["gap"][-1]) if np.isfinite(c["gap"][-1]) else None
  rolling = c["v_true"][extra]
  return {"plant": vehicle, "acc_type": kind, "trial": name, "mode": mode,
          "stop_s": cr.sec(stop), "stop_gap_m": float(c["gap"][stop]), "loss_s": cr.sec(lost), "back_s": cr.sec(back),
          "positive_s": cr.sec(positive), "launch_s": cr.sec(launch), "brake_s": cr.sec(brake), "restop_s": cr.sec(restop),
          "move_m": float(travel), "final_gap_m": final, "min_gap_m": float(r.min_gap),
          "contact_s": contact, "impact_kph": impact, "end_s": contact if r.collided else float(r.t[-1]),
          "terminal_stop": bool(not r.collided and c["v_true"][-1] == 0.),
          "rolling_ticks": int((rolling > 0.).sum()), "rolling_max_kph": float(rolling.max(initial=0.)*3.6),
          "extra_ticks": len(extra), "first_extra_s": cr.sec(extra[0]) if extra else None, "last_extra_s": cr.sec(extra[-1]) if extra else None,
          "missing_pairs": sum(1 for _, _, obs, _, _ in history[cr.START::5] if obs is None or not obs.agrees()),
          "blocked": r.blocked_tx, "can_invalid": r.can_invalid, "rx_invalid": r.safety_invalid}


def compare(a, b, vehicle, mode, first, second):
  n = min(len(first[0].t), len(second[0].t))
  frames = (n+4)//5
  change = next((i for i in range(frames) if first[3][i] != second[3][i]), None)
  count = n if change is None else change*5
  same(first, second, count)
  if first[2][:count] != second[2][:count]:
    raise ValueError("Different holds from identical information")
  if (a, b) in ld.TWINS and change is not None:
    raise ValueError("Expected equal sensor histories")
  geometry = ~np.isclose(first[0].cols["gap"][:n], second[0].cols["gap"][:n], equal_nan=True, rtol=0., atol=1e-7)
  return {"plant": vehicle, "mode": mode, "a": a, "b": b, "common_ticks": count, "same_packets": (count+4)//5,
          "different_gap_s": cr.sec(cr.first(geometry)), "different_input_s": None if change is None else change/20.,
          "through_end": change is None, "a_contact": first[0].collided, "b_contact": second[0].collided}


def study(vehicle, reports, load=capture):
  prior = {(r["plant"], r["trial"]): r for r in bound_report.read(reports/"cruise_restart.csv") if r["acc_type"] == "1"}
  table, rows, extended = {}, [], []
  for name in ld.CASES:
    for mode in ld.MODES:
      record = table[name, mode] = load(name, vehicle, mode)
      row = score(name, vehicle, mode, record, table[name, "base"])
      if mode == "base" and name in ld.STANDARD:
        saved = prior[vehicle, name]
        moving_trace.verify({k: v for k, v in row.items() if k in saved}, saved)
      same(record, table["still", "base"], cr.START, geometry=True)
      rows.append(row)
      if row["contact_s"] is None and not row["terminal_stop"]:
        longer = load(name, vehicle, mode, extend=True)
        same(record, longer, cr.END, geometry=True)
        if record[2] != longer[2][:cr.END]:
          raise ValueError("Different decisions on extended run")
        reference = longer if mode == "base" else table[name, "base"]
        next_row = score(name, vehicle, mode, longer, reference, end=cr.END+ld.EXTENSION)
        extended.append({**next_row, "at_2199_kph": float(record[0].cols["v_true"][-1]*3.6),
                         "last_sample_kph": float(longer[0].cols["v_true"][-1]*3.6)})
      print(vehicle, name, mode, row["launch_s"], row["impact_kph"], row["extra_ticks"], flush=True)
  paired = [compare(a, b, vehicle, mode, table[a, mode], table[b, mode]) for a, b in PAIRS for mode in ld.MODES]
  return rows, paired, extended


def write(out, data):
  for key, groups in zip(("departure", "twins", "extended"), zip(*data, strict=True), strict=True):
    moving_trace.write(out/f"lead_{key}.csv", [row for rows in groups for row in rows])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
  args = parser.parse_args()
  if args.reports.resolve() == args.out.resolve():
    parser.error("Use a temporary directory")
  args.out.mkdir(parents=True, exist_ok=True)
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.out, pool.map(study, cr.PLANTS, [args.reports]*len(cr.PLANTS)))


if __name__ == "__main__":
  main()
