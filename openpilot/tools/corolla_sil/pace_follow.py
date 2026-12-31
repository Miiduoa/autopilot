"""Audit R42 approach and stop trajectories for a desktop-only delayed-follower comparison."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_pace as study, crossing_pace_envelope as envelope
from openpilot.tools.corolla_sil import crossing_pace_late as late, crossing_pace_response as response, crossing_pace_score as score
from openpilot.tools.corolla_sil import crossing_side_score, crossing_station_score, crossing_tail_driver as driver
from openpilot.tools.corolla_sil import moving_replay as replay, moving_trace, recovery_single


def controls():
  """Only the three unmoving, no-glitch controls. No need for the other modes of the R42 envelope."""
  archive, cache, index = [], {}, {}
  for cm, _ in response.EVENTS:
    idx, _ = late.trial(archive, late.Extended(cm, 0, 0., cache), "roll")
    index[cm, "roll"] = idx
  return [result for result, _ in archive], index


def stationary(cm, control, reports):
  archive, index = control
  result = archive[index[cm, "roll"]]
  source = late.Extended(cm, 0, 0., {})
  live = study.Live(source, "roll", 2)
  for j, x in enumerate(result.cols["x"][::5]):
    live.at(j, x)
  score.audit("roll", 2, (result, live.inputs), live.frames, live.sent)
  if any(r.line is not None and r.line > 18. for r in live.inputs):
    raise ValueError("The close forecast could also change the stationary control")
  stats = replay.score(source.scene.gt, result, -replay.BUMPER)
  edge = 18.+cm/100.
  tail = crossing_side_score.cross(result.t, result.cols["x"], edge+5.23, 35.)
  short, long = reports
  moving_trace.verify({"end_m": float(result.cols["x"][2500]), "tail_s": tail if tail is not None and tail <= 25. else None},
                      short["nominal", "2", f"z{cm}_0", "roll"])
  row = {"result": score.base.outcome(stats, edge), "contact_s": stats["contact_s"], "impact_kph": stats["impact_kph"],
         "front_s": crossing_side_score.cross(result.t, result.cols["x"], edge, 35.), "tail_s": tail, "end_m": stats["advanced_m"]}
  moving_trace.verify(row, long[str(cm), "", "", "roll"])
  return result, live, row


def motion(result, row, edge, use, end):
  replay.validate(result)
  v = result.cols["v_true"]
  np.testing.assert_allclose(driver.distance(v), result.cols["x"], rtol=0., atol=1e-10)
  if len(v) != 3501 or v[0] != 20./3.6 or not np.array_equal(result.t, np.arange(len(v))*.01):
    raise ValueError("Invalid speed or clock")
  after = (result.t >= use-1e-10) & (result.t <= end+1e-10)
  i = np.flatnonzero(after)[np.argmin(v[after])]
  stops = crossing_station_score.stopping(result, end)
  room = edge-stops["stop2_m"] if stops["stop2_m"] is not None else None
  return {"min_mps": float(v[i]), "min_s": float(result.t[i]), "stop2_s": stops["stop2_s"], "room2_m": room,
          "go2_s": stops["go2_s"], "peak_decel": float(-min(0., result.cols["a_true"][after].min())),
          **{k: row[k] for k in ("front_s", "tail_s", "result", "contact_s", "impact_kph", "end_m")}}


def verified(batch, control, root):
  archives, cases = batch
  reports = envelope.read(root)
  response_rows = response.table(batch, root)
  saved = bound_report.read(root/"crossing_pace_response.csv")
  rows = {}
  for actual, prior in zip(response_rows, saved, strict=True):
    if actual.keys() != prior.keys():
      raise ValueError("Incomplete R42 response record")
    moving_trace.verify(actual, prior)
    rows[actual["cm"], actual["mps"], actual["mode"]] = actual
  for cm, start in response.EVENTS:
    reference, live, base = stationary(cm, control, reports)
    use = (start+3)/10.
    for mps in (1.5, 3., 0.):
      results, records = {}, {}
      if not mps:
        results["static"], records["static"] = reference, base
      for mode in ("roll", "close"):
        idx, frames, sent = cases[cm, mps, mode]
        result, inputs = archives[mode][idx]
        recovery_single.check_prefix(result, reference, use)
        if (frames[:start+1] != live.frames[:start+1] or sent[:start+3] != live.sent[:start+3] or
            inputs[:2*(start+3)] != live.inputs[:2*(start+3)]):
          raise ValueError("No common history")
        results[mode], records[mode] = result, rows[cm, mps, mode]
      ends = [r["contact_s"] if r["contact_s"] is not None else 35. for r in records.values()]
      if max(ends)-min(ends) > 1e-9 or not use < min(ends) <= 35.:
        raise ValueError("Expected matching front deadlines at R42")
      end = min(ends)
      key = {"cm": cm, "mps": mps, "use_s": use, "end_s": end}
      fronts = [{**key, "mode": k, **motion(result, records[k], 18.+cm/100., use, end)} for k, result in results.items()]
      yield key, fronts, {k: result.cols["v_true"] for k, result in results.items()}


def write(batch, control, root, out):
  from openpilot.tools.corolla_sil import pace_follow_rear as rear
  tables = {"front": [], "grid": [], "bounds": [], "examples": []}
  for key, fronts, speeds in verified(batch, control, root):
    tables["front"].extend(fronts)
    rear.analyse(key, speeds, tables)
    print(key, flush=True)
  out.mkdir(exist_ok=True, parents=True)
  for table, rows in tables.items():
    moving_trace.write(out/f"pace_follow_{table}.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  write(response.trials(), controls(), args.reports, args.out)


if __name__ == "__main__":
  main()
