"""25 s desktop SIL paired projection with a perfect second crossing line, no vehicle IO."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_body_sil as sil, crossing_corridor, crossing_corridor_depth as depth
from openpilot.tools.corolla_sil import crossing_corridor_finish as finish, crossing_rays as rays, crossing_side_score, moving_replay as replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import Virtual

MODES = ("strip", "long")
TARGET = 23.4


class Ideal(sil.Live):
  """The simulator supplies the exact second line only while the original veto is active."""
  def at(self, tick, distance):
    current = super().at(tick, distance)
    if current and distance >= rays.LINE:
      return (*current, TARGET)
    return current


def simulate(mode, additional):
  if mode not in MODES or type(additional) is not bool:
    raise ValueError("Unknown trial")
  base = crossing_corridor.Sweep(finish.NAME, True) if mode == "strip" else depth.Extended(finish.NAME, False, {})
  sensor = finish.Continued(base)
  live = (Ideal if additional else sil.Live)(sensor, "margin", 5)
  live.plan = Virtual(((),)*(finish.END+1), False)

  def factory(plan, velocity, vehicle):
    loop = replay.Replay(plan, velocity, vehicle)
    loop.selection = live
    return loop

  s, result, log = replay.execute(sensor.scene, live.plan, "nominal", loop_factory=factory)
  x, t, v = result.cols["x"], result.t, result.cols["v_true"]
  np.testing.assert_allclose(np.diff(x), .005*(v[1:]+v[:-1]), atol=1e-12, rtol=0.)
  np.testing.assert_array_equal(result.t, np.arange(2501)*.01)
  np.testing.assert_array_equal(live.x, x[::10])
  np.testing.assert_array_equal(sil.audit(live.frames, "margin", 5), live.flags)
  for i, action in enumerate(log):
    expected = ()
    if live.flags[i//2]:
      expected = (rays.LINE, TARGET) if additional and x[i*5] >= rays.LINE else (rays.LINE,)
    if action.candidates != expected or action.line != next((z for z in expected if z > x[i*5]), None):
      raise ValueError("Wrong candidate or line priority")
  front = crossing_side_score.cross(t, x, rays.LINE, s["end_s"])
  if front is None:
    raise ValueError("Missing front crossing")
  stop = moving_trace.first((t > front) & (v == 0.) & (t <= s["end_s"]), 100)
  if stop is None:
    raise ValueError("Missing second stop")
  restart = moving_trace.first((t > stop) & (v > 0.) & (t <= s["end_s"]), 100)
  last = max(i for i, d in enumerate(log) if d.line == rays.LINE)
  second = [i for i, d in enumerate(log) if d.line == TARGET and i/20 <= s["end_s"]]
  row = {"mode": mode, "release_s": moving_trace.first(np.r_[False, np.diff(live.flags)] & ~np.array(live.flags), 10),
         "front_s": front, "last_line_s": last/20., "stop_s": stop, "stop_m": x[round(stop*100)], "restart_s": restart,
         "x20_m": x[2000], "speed20_kph": v[2000]*3.6, "contact_s": s["contact_s"], "impact_kph": s["impact_kph"],
         "person": s["contact_id"], "type": s["contact_type"]}
  extra = {"arm": "add" if additional else "original", "first_stop_s": s["stop_s"], "first_move_s": s["restart_s"],
           "add_s": second[0]/20. if second else None, "until_s": second[-1]/20. if second else None, "end_s": s["end_s"],
           "end_m": s["advanced_m"], "stopped": s["terminal_stop"], "blocked": result.blocked_tx, "invalid": result.can_invalid,
           "rx_invalid": result.safety_invalid}
  return row, extra, result, live.frames, live.flags, log


def study(reports):
  from openpilot.tools.corolla_sil import crossing_tail_driver as driver, recovery_single

  saved = bound_report.read(reports/"crossing_corridor_finish.csv")
  if len(saved) != 2 or {r["mode"] for r in saved} != set(MODES):
    raise ValueError("Missing prior")
  records, traces = [], {}
  for mode in MODES:
    reference, = [r for r in saved if r["mode"] == mode]
    original = simulate(mode, False)
    extra = simulate(mode, True)
    moving_trace.verify(original[0], reference)
    start = extra[1]["add_s"]
    recovery_single.check_prefix(original[2], extra[2], start)
    if start is None or extra[0]["contact_s"] is not None or not extra[1]["stopped"]:
      raise ValueError("Unexpected second stop")
    for idx, count in ((3, round(start*10)+1), (4, round(start*10)+1), (5, round(start*20))):
      if original[idx][:count] != extra[idx][:count]:
        raise ValueError("Diverged before additional line")
    for row, info, result, _, flags, log in (original, extra):
      records.append({**row, **info})
      key = info["arm"]
      if key in traces:
        previous, prev_flags, prev_log = traces[key]
        if (previous.sources, prev_flags, prev_log) != (result.sources, flags, log):
          raise ValueError("Cannot pool front trajectories")
        for column in result.cols:
          np.testing.assert_array_equal(previous.cols[column], result.cols[column])
      else:
        traces[key] = result, flags, log
      print(mode, key, info["end_s"], info["end_m"], flush=True)
  pair = [traces[key][0].cols["v_true"] for key in ("original", "add")]
  return records, list(driver.score(pair, records[0]["first_move_s"], records[1]["add_s"], records[0]["end_s"], records[1]["end_s"]))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", required=True, type=Path)
  parser.add_argument("--out", required=True, type=Path)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve():
    parser.error("Use a separate output directory")
  args.out.mkdir(parents=True, exist_ok=True)
  front, rear = study(args.reports)
  moving_trace.write(args.out/"crossing_tail_follow_front.csv", front)
  moving_trace.write(args.out/"crossing_tail_follow.csv", rear)


if __name__ == "__main__":
  main()
