"""Independent scoring of closed-loop crossing trials. All times in seconds from approach start."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.junction import LINE, PLANTS, TURN, Inputs, at_station
from openpilot.tools.corolla_sil.junction import replay as approach_replay
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, interval
from openpilot.tools.corolla_sil.route_turns import VEHICLE_WIDTH
from openpilot.tools.corolla_sil.sim import Result
from openpilot.tools.corolla_sil.yielding import DURATION, FRAME, METHODS, SIGNALS, Motion, Scene, YieldLoop, replay, scenes


def first_contact(t: np.ndarray, x: np.ndarray, motion: Motion | None) -> tuple[float | None, str | None]:
  if motion is None:
    return None, None
  if motion.stop is not None and motion.stop > (VEHICLE_WIDTH + motion.actor.length) / 2.:
    return None, None
  span = interval(t, x, motion.actor)
  if span is None:
    return None, None
  enters = motion.center - motion.actor.half_time
  leaves = motion.center + motion.actor.half_time if motion.stop is None else t[-1]
  hit = max(span[0], enters)
  if hit > min(span[1], leaves) + 1e-10:
    return None, None
  at_edge = any(abs(np.interp(hit, t, x) - edge) < 1e-8 for edge in motion.actor.bounds)
  if at_edge and abs(abs(motion.y(hit)) - (VEHICLE_WIDTH + motion.actor.length) / 2.) < 1e-8:
    return hit, "corner"
  return hit, "front" if span[0] > enters else "side"


def score(scene: Scene, plant: str, result: Result, reference: Result, loop: YieldLoop | None, *, duration: float = DURATION) -> dict:
  c, t = result.cols, result.t
  v, x = c["v_true"], c["x"]
  if not np.array_equal(reference.t, t):
    raise ValueError("Paired controls must cover the same time axis")
  if duration < .5 or not np.isclose(t[-1], duration - .01):
    raise ValueError("Incomplete simulation horizon")
  hit, kind = first_contact(t, x, scene.truth)
  end = hit if hit is not None else float(t[-1])
  keep = t <= end
  other_hit, _ = first_contact(t, reference.cols["x"], scene.truth)
  paired = keep if other_hit is None else keep & (t <= other_hit)
  crossing, kph = at_station(t, x, v, LINE)
  if crossing is not None and crossing > end:
    crossing = kph = None

  def first_ms(values):
    return values[0] / 1000. if values and values[0] / 1000. <= end else None

  def first(mask):
    ticks = np.flatnonzero(keep & mask)
    return float(t[ticks[0]]) if ticks.size else None

  stop = first(v == 0.)
  restart = first((t > stop) & (v > 0.)) if stop is not None else None
  change = first_ms(loop.changed) if loop else None
  command = decel = None
  if change is not None:
    after = paired & (t >= change - 1e-9)
    # Require fresh CAN data and a change vs the no-observation trajectory.
    fresh = (c["acc_sent"] > 0.) & (c["cancel_req"] == 0.)
    command = first(after & fresh & (c["pcm_cmd"] < 0.) & (c["pcm_cmd"] < reference.cols["pcm_cmd"] - .01))
    decel = first(after & (c["a_true"] < 0.) & (c["a_true"] <= reference.cols["a_true"] - .5))

  motion = scene.truth
  impact = float(np.interp(end, t, v)) * 3.6 if kind else None
  last_x = float(np.interp(end, t, x))
  velocity_loss = reference.cols["v_true"] - v
  # Limit speed comparisons to the straight part shared by the two approaches.
  shared = paired & (reference.cols["x"] <= LINE) & (x <= LINE)
  delivered = [ms for ms in loop.delivered if ms / 1000. <= end] if loop else []
  gap = recovery = None
  for prev, current in pairwise(delivered):
    if current - prev > FRAME:
      gap, recovery = (prev + FRAME) / 1000., current / 1000.
      break
  if delivered and gap is None and (delivered[-1] + FRAME) / 1000. <= end:
    gap = (delivered[-1] + FRAME) / 1000.
  return {
    "scene": scene.name, "plant": plant, "method": loop.gate.method if loop else "ignored",
    "lamp": scene.signal, "actor": motion.actor.name if motion else None, "center_s": motion.center if motion else None,
    "capture_s": first_ms(loop.captures) if loop else None, "delivery_s": first_ms(loop.delivered) if loop else None,
    "first_gap_s": gap, "recovery_s": recovery, "flag_s": first_ms(loop.flagged) if loop else None,
    "yield_s": first_ms(loop.yielding) if loop else None, "changed_s": change, "command_s": command, "decel_s": decel,
    "crossing_s": crossing, "crossing_kph": kph, "red_entry": crossing is not None and crossing < SIGNALS[scene.signal].green_at,
    "stop_s": stop, "first_stop_gap_m": float(LINE - np.interp(stop, t, x)) if stop is not None else None,
    "restart_s": restart, "contact_s": hit, "contact_type": kind, "impact_kph": impact,
    "max_speed_loss_kph": 3.6 * float(velocity_loss[shared].max(initial=0.)),
    "peak_decel": float((-c["a_true"][keep & (v > .3)]).max(initial=0.)),
    "terminal_stop": bool(np.all(v[t >= duration - .5] == 0.)) if hit is None else None,
    "cleared_zone": bool(last_x > max(actor.bounds[1] for actor in ACTORS)) if hit is None else None,
  }


@lru_cache(maxsize=8)
def control(approach: Inputs, plant: str, duration: float = DURATION) -> Result:
  # Deterministic no-track motion depends on signal observations and plant,
  # not on the scene name, true light, true actor or scheduled crossing.
  loop, result = approach_replay(approach, plant, "pace", duration=duration)
  check_straight(float(loop.CP.steerActuatorDelay), result)
  return result


def check_straight(lag: float, result: Result) -> None:
  if max(actor.bounds[1] for actor in ACTORS) + lag * result.cols["v_true"].max() >= TURN:
    raise RuntimeError("Crossing requires rotating body geometry")


def evaluate(scene: Scene, plant: str, *, extended: bool = False) -> list[dict]:
  duration = 30. if extended else DURATION
  reference = control(scene.approach, plant, duration)
  rows = [score(scene, plant, reference, reference, None, duration=duration)]
  for method in METHODS:
    loop, result = replay(scene.approach, plant, scene.camera, method, duration=duration)
    check_straight(float(loop.CP.steerActuatorDelay), result)
    if not loop.changed:
      for key in ("x", "v_true", "a_true", "pcm_cmd", "acc_sent", "should_stop"):
        np.testing.assert_array_equal(result.cols[key], reference.cols[key])
    rows.append(score(scene, plant, result, reference, loop, duration=duration))
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--extended", action="store_true", help="Replay four unresolved or held scenarios for 30 seconds")
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  selected = ("curb_bias", "standing", "standing_lost", "after_green")
  trials = product((s for s in scenes() if not args.extended or s.name in selected), PLANTS)
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    writer = None
    for rows in pool.map(partial(evaluate, extended=args.extended), *zip(*trials, strict=True)):
      for row in rows:
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
