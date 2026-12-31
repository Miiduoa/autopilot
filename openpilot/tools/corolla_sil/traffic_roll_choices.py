"""Selected US-101 rolling decision windows, including projections not used by the current policy."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_probe_replay as replay
from openpilot.tools.corolla_sil import traffic_roll as roll
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_roll_witness import ids, time

# Chosen after examining the main report. Times are 10 Hz ticks since the blinker.
WINDOWS = (
  (26, "fresh", "quiet", 22, 26), (26, "delay", "quiet", 25, 29),
  (126, "fresh", "long", 14, 20),
  (212, "burst", "long", 6, 12), (212, "burst", "quiet", 18, 21),
  (364, "burst", "repeat", 6, 16), (364, "burst", "quiet", 6, 17),
  (364, "burst", "long", 6, 17),
  (474, "delay", "repeat", 31, 35), (474, "delay", "long_confirm", 22, 25),
)


def investigate(data):
  events = traffic.events(data)
  indexed = traffic_probe_launch.index(data)
  for number, timing, name, start, end in WINDOWS:
    event = events[number-1]
    args = (data, *indexed, event, timing)
    origin, target = ((k-.5)*replay.SPACING for k in (event.lane, event.target))
    x0 = float(data[event.anchor-15, 4]*traffic.FT)
    warnings = roll.warnings(*args)
    risk = roll.predictor(*args)
    mode = roll.MODES[name]
    motion = roll.roll(x0, 0., origin, target, timing, warnings, risk, mode)
    truth, _ = replay.scoring(*args[:-1])
    hit = replay.assess(motion.path, truth, origin, target).hits["base"]
    for tick in range(start, end+1):
      j = tick-roll.START
      if hit is not None and j*.1 >= hit.time:
        raise ValueError("Do not diagnose decisions at or after a contact")
      x, v = motion.path.x[j], motion.path.vx[j]
      before = sum(change < j for change in motion.changes)
      back, forward = (risk(j, x, v, goal, mode.horizon) for goal in (origin, target))
      yield {"case": number, "timing": timing, "mode": name, "time_s": tick/10., "capture_s": roll.clock(tick, timing).latest/10.,
             "held": warnings[tick], "progress": float((x-origin)/(target-origin)), "vx_mps": float(v),
             "prior_goal": "origin" if before % 2 else "target", "switch": j in motion.changes,
             "origin_id": ids(back), "origin_s": time(back, tick/10.), "target_id": ids(forward), "target_s": time(forward, tick/10.)}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(investigate(ngsim.load(args.path))))


if __name__ == "__main__":
  main()
