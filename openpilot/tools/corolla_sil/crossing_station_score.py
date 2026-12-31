"""Paired first-contact, clearance and stop-position diagnostics on the 25 second desktop trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_corridor_finish as finish, crossing_rays as rays
from openpilot.tools.corolla_sil import crossing_side_score, crossing_station as station, crossing_station_sil as sim
from openpilot.tools.corolla_sil import moving_clearance, moving_replay as replay, moving_trace, recovery_single


def lines(selected, end):
  return [(i/20., value) for i, value in enumerate(selected) if value is not None and i/20. <= end+1e-10]


def stopping(result, end):
  t, c = result.t, result.cols
  v, x = c["v_true"], c["x"]
  stops = (v == 0.) & np.r_[False, v[:-1] > 0.] & (t <= end+1e-10)
  starts = (v > 0.) & np.r_[False, v[:-1] == 0.] & (t <= end+1e-10)
  second = np.flatnonzero(stops)[1:]
  again = np.flatnonzero(starts)[1:]
  later = (t >= 11.5) & (t <= end+1e-10) & (v > .3)
  return {"stop2_s": float(t[second[0]]) if len(second) else None, "stop2_m": float(x[second[0]]) if len(second) else None,
          "go2_s": float(t[again[0]]) if len(again) else None, "decel": float((-c["a_true"][later]).max(initial=0.))}


def ref(reports):
  records = {}
  for name in ("crossing_corridor", "crossing_corridor_depth"):
    for row in bound_report.read(reports/(name+".csv")):
      if row["mode"] == "strip" and row["rule"] == "margin" and row["scene"] in sim.GRID:
        key = row["plant"], int(row["delay"]), row["scene"]
        if key in records:
          raise ValueError("Duplicate previous run")
        records[key] = row
  if len(records) != 52:
    raise ValueError("Missing original pair")
  return records


def prior(result, sent, gt, edge, row):
  truncated = replace(result, t=result.t[:2001], cols={k: v[:2001] for k, v in result.cols.items()})
  old = replay.score(gt[gt[:, 0] <= 200], truncated, -replay.BUMPER)
  code = outcome(old, edge)
  released = next((i/10. for i in range(1, 201) if sent[i-1] and not sent[i] and i/10. <= old["end_s"]+1e-10), None)
  tail = crossing_side_score.cross(truncated.t, truncated.cols["x"], edge+5.23, old["end_s"])
  moving_trace.verify({"result": code, "release_s": released, "contact_s": old["contact_s"],
                       "impact_kph": old["impact_kph"], "tail_s": tail}, row)


def outcome(s, edge):
  if s["contact"]:
    if s["contact_id"] != 2:
      raise ValueError("Unexpected contact with first actor")
    return {"front": "F", "side": "L", "corner": "C", "rear": "B"}[s["contact_type"]]
  return "P" if s["advanced_m"] > edge+5.23 else "S" if s["terminal_stop"] else "U"


def measure(gt, edge, result, applied, base, ordinary, samples, delay):
  cols, t = result.cols, result.t
  s = replay.score(gt, result, -replay.BUMPER)
  end = s["end_s"]
  gap = moving_clearance.closest(gt[gt[:, 1] == 2], cols["x"]+replay.BUMPER)
  if gap is None or (gap[0] == 0.) != s["contact"] or (s["contact"] and abs(gap[1]-end) > 1e-9):
    raise ValueError("Inconsistent second-person contact")
  diff = next((i/20. for i, (a, b) in enumerate(zip(applied, ordinary, strict=True)) if a != b), None)
  recovery_single.check_prefix(result, base, diff)
  if diff is not None and diff <= end+1e-10:
    index = round(diff*20)
    if ordinary[index] is not None or applied[index] is None or applied[index] <= station.BEYOND:
      raise ValueError("Changed an admissible stop position")
  choices = lines(applied, end)
  more = [(time, z) for time, z in choices if z > rays.LINE]
  first = more[0][0] if more else None
  if first != (diff if diff is not None and diff <= end+1e-10 else None):
    raise ValueError("Extra candidate not reflected in selected input")
  used = [d for d, z in choices if z == rays.LINE]
  usable = [(i+delay, f) for i, f in enumerate(samples) if (i+delay)/10. <= end+1e-10]
  cam = next((i/10. for i, f in usable if f.optical is not None), None)
  probe = next((i/10. for i, f in usable if f.corners is not None), None)
  tail = crossing_side_score.cross(t, cols["x"], edge+5.23, end)
  return {"result": outcome(s, edge), "cam_s": cam, "probe_s": probe,
          "last18_s": used[-1] if used else None, "next_s": first, "next_m": more[0][1] if more else None,
          "last_s": more[-1][0] if more else None, **stopping(result, end), "tail_s": tail, "contact_s": s["contact_s"],
          "impact_kph": s["impact_kph"], "gap2_m": gap[0], "end_m": s["advanced_m"],
          "end_kph": float(np.interp(end, t, cols["v_true"])*3.6)}


def rows(batch, saved):
  plant, delay, archive, records = batch
  output = []
  for name in sim.CASES:
    scene = sim.Sensor(name, {}).scene
    gt = scene.gt
    edge = float(gt[gt[:, 1] == 2][0, 8]-replay.BUMPER-.30)
    base, original = archive[records[name, "fixed"][0]]
    key = plant, delay, name
    if key in saved:
      prior(base, records[name, "fixed"][2], gt, edge, saved.pop(key))
    for mode in station.MODES:
      idx, samples, sent = records[name, mode]
      trace = archive[idx]
      if name.startswith("z") and not name.endswith("_0"):
        prefix, start = name.split("_")
        other, _, inputs = records[prefix+"_0", mode]
        k = int(start)+1+delay
        if sent[:k] != inputs[:k]:
          raise ValueError("Future motion leaked into evidence")
        recovery_single.check_prefix(trace[0], archive[other][0], k/10.)
      metrics = measure(gt, edge, *trace, base, original, samples, delay)
      output.append({"plant": plant, "delay": delay, "scene": name, "mode": mode, "run": idx+1, **metrics})
  return output


def repeat(batch):
  """Re-run the known failure and two representative variants without the archive."""
  plant, delay, archive, records = batch
  if (plant, delay) != ("nominal", 5):
    return
  for name, mode in ((finish.NAME, "fixed"), (finish.NAME, "optical"), ("flash", "memory")):
    idx, samples, sent = records[name, mode]
    live, (result, selected) = sim.simulate(sim.Sensor(name, {}), plant, mode, delay)
    reference, used = archive[idx]
    if samples != live.samples or sent != live.sent or used != selected:
      raise ValueError("Observation or choice changed on independent run")
    for k, values in result.cols.items():
      np.testing.assert_array_equal(values, reference.cols[k])


def path(batch):
  plant, delay, archive, records = batch
  if (plant, delay) != ("nominal", 5):
    return []
  trace = []
  gt = sim.Sensor(finish.NAME, {}).scene.gt
  for mode in ("fixed", "optical"):
    idx, _, _ = records[finish.NAME, mode]
    result, selected = archive[idx]
    end = replay.score(gt, result, -replay.BUMPER)["end_s"]
    stamps = [i/10. for i in range(140, finish.END+1) if i/10. < end-1e-10]+[end]
    for t in stamps:
      j = int(np.floor(t*20.+1e-10))
      x = float(np.interp(t, result.t, result.cols["x"]))
      v = float(np.interp(t, result.t, result.cols["v_true"]))
      trace.append({"mode": mode, "t_s": t, "front_m": x, "speed_kph": 3.6*v, "line_m": selected[j]})
  return trace


def follow(batch, reports):
  """Recompute all continuous following pairs using the estimated camera positions instead of perfect distances."""
  from openpilot.tools.corolla_sil import crossing_tail_driver as driver

  plant, delay, archive, records = batch
  if (plant, delay) != ("nominal", 5):
    return
  (base, _), (extra, used) = [archive[records[finish.NAME, mode][0]] for mode in ("fixed", "optical")]
  gt = sim.Sensor(finish.NAME, {}).scene.gt
  first = replay.score(gt, base, -replay.BUMPER)
  final = replay.score(gt, extra, -replay.BUMPER)
  added = next(i/20. for i, z in enumerate(used) if z is not None and z > rays.LINE)
  readings = [trip.cols["v_true"] for trip in (base, extra)]
  rows = driver.score(readings, first["restart_s"], added, first["end_s"], final["end_s"])
  previous = bound_report.read(reports/"crossing_tail_follow.csv")
  for record, prior_row in zip(rows, previous, strict=True):
    moving_trace.verify(record, prior_row)


def write(batches, reports, out, check=True):
  from openpilot.tools.corolla_sil import crossing_station_twins

  saved = ref(reports)
  records, traces, twins = [], [], []
  for batch in batches:
    records.extend(rows(batch, saved))
    traces.extend(path(batch))
    twins.extend(crossing_station_twins.paired(batch))
    follow(batch, reports)
    if check:
      repeat(batch)
  if saved or len(records) != 700:
    raise ValueError("Incomplete comparison")
  focus = next(r for r in records if (r["plant"], r["delay"], r["scene"], r["mode"]) == ("nominal", 5, finish.NAME, "fixed"))
  control = next(r for r in bound_report.read(reports/"crossing_corridor_finish.csv") if r["mode"] == "strip")
  mapping = {"last_line_s": "last18_s", "stop_s": "stop2_s", "stop_m": "stop2_m", "restart_s": "go2_s",
             "contact_s": "contact_s", "impact_kph": "impact_kph"}
  moving_trace.verify({k: focus[v] for k, v in mapping.items()}, control)
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_station.csv", records)
  moving_trace.write(out/"crossing_station_path.csv", traces)
  moving_trace.write(out/"crossing_station_twins.csv", twins)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    write(pool.map(sim.batch, sim.sil.prev.grid()), args.reports, args.out)


if __name__ == "__main__":
  main()
