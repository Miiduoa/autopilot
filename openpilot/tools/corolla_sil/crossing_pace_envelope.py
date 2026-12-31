"""Offline inequalities for the flat-road simulated actuator. No control output."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_pace as study, crossing_pace_late as late
from openpilot.tools.corolla_sil import crossing_pace_score as score, crossing_pace_window as window, crossing_side_score
from openpilot.tools.corolla_sil import moving_replay as replay, moving_trace

STARTS = range(115, 306)


def controls(plant, delay):
  """Continue all waiting cases from scratch and check every position and model input."""
  archive, cache, trials = [], {}, {}
  for cm in window.OFFSETS:
    # Extended uses the same geometry for any of the five offsets.
    sensor = late.Extended(cm, 0, 0., cache)
    for mode in study.MODES:
      found = study.lookup(sensor, mode, delay, archive)
      if found is None:
        live, trace = study.run(sensor, plant, mode, delay)
        idx = len(archive)
        archive.append(trace)
      else:
        idx, live = found
      result, inputs = archive[idx]
      np.testing.assert_array_equal(result.cols["x"][::5], live.x)
      changes = score.audit(mode, delay, archive[idx], live.frames, live.sent)[0]
      trials[cm, mode] = idx
      score.paired(mode, archive[idx], archive[trials[cm, "guard"]], changes)
      if len(inputs) != 701 or result.cols["x"][-1] <= 18.+cm/100.+5.23:
        raise ValueError("Incomplete passage")
      print(plant, delay, cm, mode, idx+1, flush=True)
  return [result for result, _ in archive], trials

def distances(params, speed, accel, until_entry, until_end):
  """Return lower travel by the horizon and upper travel by first lateral overlap at 100 Hz."""
  down, up = 3.5*params.gain, 2.*params.gain
  db, dg = .01/params.brake_tau, .01/params.gas_tau
  if not (0. < dg <= db <= 1. and 0 <= until_entry <= until_end and
          0. <= speed and -down-1e-9 <= accel <= up+1e-9):
    raise ValueError("Invalid flat-road state or time")
  v = speed
  a = accel
  minimum = 0.
  for _ in range(until_end):
    if v <= 0.:
      break
    a += db*(-down-a)
    w = max(0., v+.01*a)
    minimum += .005*(v+w)
    v = w
  v = speed
  a = max(0., accel)
  maximum = 0.
  for _ in range(until_entry):
    a += dg*(up-a)
    w = v+.01*a
    maximum += .005*(v+w)
    v = w
  return minimum, maximum


def check(result, plant, cm, info):
  params = replay.PLANTS[plant]
  j = round(info["effect_s"]*100)
  entry = round(info["entry_s"]*100)
  v, a = (float(result.cols[k][j]) for k in ("v_true", "a_true"))
  low, high = distances(params, v, a, entry-j, len(result.t)-1-j)
  gap = 18.+cm/100.-info["effect_m"]
  stop, tail = gap-low, high-gap-5.23
  blocked = stop < -1e-8 and tail < -1e-8
  if info["limited"] and not blocked:
    raise ValueError("Actuator build-up reversed an exclusion")
  if (result.cols["x"][-1] < info["effect_m"]+low-1e-8 or result.cols["x"][entry] > info["effect_m"]+high+1e-8):
    raise ValueError("A real simulated path fell outside the envelope")
  return {"a": a, "min_m": low, "max_m": high, "stop3_m": stop, "rear3_m": tail, "lag": int(blocked)}


def compare(plant, delay, cm, mode, speed, start, reports, origin):
  """Only use the other tables after estimating the envelope."""
  if origin == "short":
    scene = window.script(cm, speed, start)
    return reports[plant, str(delay), scene, mode] if scene else None
  if (plant, delay) == ("nominal", 2) and cm in late.START and start in range(late.START[cm], late.START[cm]+61, 10):
    return reports[str(cm), str(start/10.), str(speed), mode]
  return None


def read(root):
  pairs = []
  for suffix, fields in (("", ("plant", "delay", "scene", "mode")), ("_late", ("cm", "start", "mps", "mode"))):
    rows = bound_report.read(root/f"crossing_pace{suffix}.csv")
    lookup = {tuple(row[k] for k in fields): row for row in rows}
    if len(lookup) != len(rows):
      raise ValueError("Duplicate SIL entry")
    pairs.append(lookup)
  return tuple(pairs)


def table(pair, controls_run, reports):
  plant, delay = pair
  archive, trials = controls_run
  rows, examples = [], []
  short, long = reports
  for cm, mode, speed in product(window.OFFSETS, study.MODES, window.SPEEDS):
    idx = trials[cm, mode]
    result = archive[idx]
    edge = 18.+cm/100.
    tail = crossing_side_score.cross(result.t, result.cols["x"], edge+5.23, 35.)
    if tail is None or tail >= STARTS[-1]/10.:
      raise ValueError("Timing grid does not span the passage")
    ref = short[plant, str(delay), f"z{cm}_0", mode]
    moving_trace.verify({"end_m": float(result.cols["x"][2500]), "tail_s": tail if tail <= 25. else None}, ref)
    if pair == ("nominal", 2) and cm in late.START:
      moving_trace.verify({"end_m": float(result.cols["x"][-1]), "tail_s": tail}, long[str(cm), "", "", mode])
    common = {"plant": plant, "delay": delay, "cm": cm, "mps": speed, "mode": mode}
    flags = {k: [] for k in ("instant", "limited", "lag")}
    hits = {"short": 0, "late": 0}
    covered = {"short": 0, "late": 0}
    for start in STARTS:
      info = window.probe(result, plant, delay, cm, speed, start)
      info.update(check(result, plant, cm, info))
      for k, values in flags.items():
        if info[k]:
          values.append(start)
      for source, refs in (("short", short), ("late", long)):
        matched = compare(plant, delay, cm, mode, speed, start, refs, source)
        if matched is None:
          continue
        if source == "late":
          moving_trace.verify({k: info[k] for k in ("receipt_s", "entry_s", "stop2_m", "rear2_m", "limited")}, matched)
        if info["lag"] and not matched["contact_s"]:
          raise ValueError("A predicted exclusion was avoided in simulation")
        if matched["contact_s"]:
          hits[source] += 1
          covered[source] += info["lag"]
          examples.append({**common, "source": source, **info, "contact_s": matched["contact_s"], "kph_at_contact": matched["impact_kph"]})
    rows.append({**common, "run": idx+1, "tail_s": tail, "tested": len(STARTS),
                 **{k: len(v) for k, v in flags.items()},
                 "late_ticks": sum(t > 215 for t in flags["lag"]), "spans": window.ranges(flags["lag"]),
                 "short_hits": hits["short"], "short_lag": covered["short"], "late_hits": hits["late"], "late_lag": covered["late"]})
  return rows, examples


def write(root, out, batches):
  reports = read(root)
  rows, examples = [], []
  for pair, batch in zip(score.PAIRS, batches, strict=True):
    group, matched = table(pair, batch, reports)
    rows.extend(group)
    examples.extend(matched)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_pace_envelope.csv", rows)
  moving_trace.write(out/"crossing_pace_contacts.csv", examples)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  args = parser.parse_args()
  write(args.reports, args.out, (controls(*pair) for pair in score.PAIRS))


if __name__ == "__main__":
  main()
