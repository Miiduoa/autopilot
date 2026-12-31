"""Desktop-only short report replacement experiments, with separate post-hoc scoring worlds.

Run one empty, straight 36 km/h simulation per policy/input combination.
The follower and the stationary or crossing person do not feed back into
the simulation, and are never assumed to be present together.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_replay, bound_selection, crossing_replay, moving_replay, moving_trace
from openpilot.tools.corolla_sil import rebound_follow, recheck_control as rc
from openpilot.tools.corolla_sil.camera_pedestrian import startup
from openpilot.tools.corolla_sil.crowd_score import score
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual

NEAR = 27.  # all Z coordinates are absolute meters from the initial virtual camera
SECOND = {"passed": 12., "farther": 43.}
ENTRIES = tuple(range(200, 401, 5))  # lateral entry times, hundredths of a second


def plan(second: str | None) -> Virtual:
  """The original gets one report at 1 s. The expanded history gets one additional report at 1.1 s."""
  rows: list[tuple[float, ...]] = [()] * (rc.END + 1)
  rows[10] = (NEAR,)
  if second is not None:
    rows[11] = (SECOND[second],)
  return Virtual(tuple(rows), combine=False, stopped_hold=12, recheck=True)


def crossing(entry: float) -> np.ndarray:
  """A 0.6 m square moves left at 1.5 m/s. Its near edge first touches the lateral band at entry."""
  person = rc.standing(NEAR)
  person[:, 6] = 1.20 + 1.5 * (entry / 100. - person[:, 0] / 10.)
  return person


def overlap(t: np.ndarray, front: np.ndarray) -> tuple[float, float]:
  """Interval of lateral entry times resulting in contact at Z=27 m.

  The front crosses [Z-0.30, Z+4.63+0.30]. A constant 1.5 m/s lateral
  pedestrian overlaps for 2.40/1.50 seconds from its near-edge entry.
  """
  if (t.ndim != 1 or t.shape != front.shape or len(t) < 2 or not np.isfinite(t).all() or not np.isfinite(front).all()
      or np.any(np.diff(t) <= 0.) or np.any(np.diff(front) <= 0.) or front[0] > NEAR-.30 or front[-1] < NEAR+4.93):
    raise ValueError("Expected strictly increasing clocks and full longitudinal traversal")
  enter, leave = np.interp([NEAR-.30, NEAR+4.93], front, t)
  return float(enter - 2.40/1.50), float(leave)


def worlds(result) -> dict:
  c = result.cols
  lead = c["v_true"]
  standing = score(rc.standing(NEAR), result, -BUMPER)
  rear = rebound_follow.follow(lead, 1.5, .75)
  fields = {"standing_s": standing["contact_s"], "standing_kph": standing["impact_kph"]}
  for gap, label in ((.5, "half"), (1., "one"), (5., "five")):
    follower = rebound_follow.measure(lead, rear, gap)
    fields.update({f"rear_{label}_{k}": follower[k] for k in ("min_gap_m", "contact_s", "closing_kph")})
  # Retain every entry phase, including cases where extra braking made no difference.
  low, high = overlap(result.t, c["x"] + BUMPER)
  fields.update(earliest_entry_s=low, latest_entry_s=high)
  mask = []
  for tick in ENTRIES:
    hit = score(crossing(tick), result, -BUMPER)
    if (low <= tick / 100. <= high) != hit["contact"]:
      raise ValueError("Crossing interval disagrees with trajectory scoring")
    mask.append({None: "0", "front": "F", "side": "S", "corner": "C", "rear": "R", "overlap": "O"}[hit["contact_type"]])
    if tick == 310:
      fields.update(front_at_310_m=float(c["x"][tick]) + BUMPER, cross_310_s=hit["contact_s"],
                    cross_310_kind=hit["contact_type"], cross_310_kph=hit["impact_kph"])
  return {**fields, "cross_mask": "".join(mask)}


def run(plant: str) -> list[dict]:
  poses = np.repeat(np.eye(4)[None], rc.END + 1, axis=0)
  empty = np.empty((0, 11))
  scene = moving_replay.Window(-1, 0, rc.END, 10., poses, empty, empty)
  original = plan(None)
  quiet = replace(original, depths=((),) * len(original))
  base = moving_replay.execute(scene, quiet, plant)
  rows = []

  def add(case, policy, replay, changed, reused=False):
    metrics, result, decisions = replay
    c = result.cols
    if metrics["contact"] or metrics["end_s"] != 6.:
      raise RuntimeError("Expected the entire six-second empty simulation")
    v = c["v_true"]
    row = {"plant": plant, "case": case, "policy": policy, "reused": reused,
           "depth_110_m": SECOND.get(case), "x_110_m": float(c["x"][110]),
           "line_110_m": decisions[22].line, "line_140_m": decisions[28].line,
           "changed_ticks": len(changed), "first_change_s": changed[0] / 20. if changed else None,
           "waiting_ticks": metrics["waiting_ticks"], "empty_decel": metrics["peak_decel"],
           "max_loss_kph": float(np.max(base[1].cols["v_true"] - v)) * 3.6,
           "empty_x_m": float(c["x"][-1]), **startup(c["can_valid"], c["enabled"]), **worlds(result)}
    rows.append(row)

  add("none", "control", base, [])
  add("near", "control", moving_replay.execute(scene, original, plant), [])
  for case in SECOND:
    expanded = plan(case)
    trial = crossing_replay.Trial(scene, plant, original, expanded, {}, {})
    ref = moving_replay.execute(scene, expanded, plant)
    add(case, "reference", ref, [])
    for policy in bound_selection.POLICIES:
      metrics, result, decisions, _, changed = bound_replay.compare(trial, ref, policy)
      add(case, policy, (metrics, result, decisions), changed, reused=result is ref[1])
  return rows


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.suffix != ".csv":
    parser.error("Expected separate CSV output")
  moving_trace.write(args.csv, [r for plant in ("nominal", "slow") for r in run(plant)])


if __name__ == "__main__":
  main()
