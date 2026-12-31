"""Continue the two censored 20-second cases with the same stationary second pedestrian."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_body as b, crossing_body_sil as sil, crossing_corridor as corridor
from openpilot.tools.corolla_sil import crossing_corridor_depth as depth, crossing_side_score, moving_replay as replay, moving_trace
from openpilot.tools.corolla_sil.moving_gate import Virtual

NAME = "z540_115"
END = 250


class Continued:
  def __init__(self, sensor):
    self.sensor = sensor
    if sensor.world.frames[-1] != sensor.world.frames[-2]:
      raise ValueError("Extension assumes stationary people")
    last = sensor.world.scene
    new = np.repeat(last.gt[last.gt[:, 0] == b.N-1], END-b.N+1, axis=0)
    new[:, 0] = np.tile(np.arange(b.N, END+1), 2)
    gt = np.vstack((last.gt, new))
    self.scene = replace(last, end=END, poses=np.repeat(np.eye(4)[None], END+1, axis=0), gt=gt, gps_gt=gt.copy())

  def capture(self, i, travel):
    return self.sensor.capture(min(b.N-1, i), travel)


def run(mode):
  def make():
    return corridor.Sweep(NAME, True) if mode == "strip" else depth.Extended(NAME, False, {})

  first, original, active = sil.simulate(make(), "nominal", 5, "margin")
  sensor = Continued(make())
  live = sil.Live(sensor, "margin", 5)
  live.plan = Virtual(((),)*(END+1), False)

  def factory(plan, velocity, vehicle):
    loop = replay.Replay(plan, velocity, vehicle)
    loop.selection = live
    return loop

  _, result, log = replay.execute(sensor.scene, live.plan, "nominal", loop_factory=factory)
  chosen = np.array([item.line is not None for item in log])
  if first.frames != live.frames[:b.N] or first.flags != live.flags[:b.N]:
    raise ValueError("Input prefix changed")
  np.testing.assert_array_equal(chosen[:len(active)], active)
  np.testing.assert_array_equal(sil.audit(live.frames, "margin", 5), live.flags)
  np.testing.assert_array_equal(sil.prev.actual(live.flags, result), chosen)
  for key, values in original.cols.items():
    np.testing.assert_array_equal(values, result.cols[key][:len(values)])
  t, x, v = result.t, result.cols["x"], result.cols["v_true"]
  s = replay.score(sensor.scene.gt, result, -replay.BUMPER)
  front = crossing_side_score.cross(t, x, 18., s["end_s"])
  if front is None:
    raise ValueError("Missing front transition")
  stop = moving_trace.first((t > front) & (v == 0.), 100)
  if stop is None:
    raise ValueError("Expected a second stop")
  restart = moving_trace.first((t > stop) & (v > 0.), 100)
  return {"mode": mode, "release_s": moving_trace.first(np.r_[False, np.diff(live.flags)] & ~np.array(live.flags), 10),
          "front_s": front, "last_line_s": np.flatnonzero(chosen)[-1]/20.,
          "stop_s": stop, "stop_m": x[round(stop*100)], "restart_s": restart,
          "x20_m": x[2000], "speed20_kph": v[2000]*3.6, "contact_s": s["contact_s"],
          "impact_kph": s["impact_kph"], "person": s["contact_id"], "type": s["contact_type"]}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  censored = [r for r in bound_report.read(args.reports/"crossing_corridor_depth.csv") if r["result"] == "U"]
  if len(censored) != 2 or {r["mode"] for r in censored} != {"strip", "long"}:
    raise ValueError("Unmatched cases")
  rows = []
  for case in censored:
    if (case["scene"], case["plant"], case["delay"], case["rule"]) != (NAME, "nominal", "5", "margin"):
      raise ValueError("Changed case")
    row = run(case["mode"])
    moving_trace.verify({"release_s": row["release_s"]}, case)
    rows.append(row)
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_corridor_finish.csv", rows)


if __name__ == "__main__":
  main()
