"""
Road situations for the camera-in-the-loop simulation.

Two groups:
  CORE     what the system is built to do: keep the lane, take curves, follow a car, stop behind a stopped car,
           change lanes when asked. A collision, leaving the lane or a CAN frame rejected by panda safety is a failure.
  OBSERVE  what the system makes no promise about: people on foot, bicycles, objects on the road. Nothing is
           asserted. What happened is measured and written down, because a driver needs to know it.

Distances are along the road in meters; d is the offset from the center of the ego lane, positive to the left.
The ego car drives in the right lane of a two lane road, 3.5 m per lane.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from openpilot.tools.corolla_cil.car import STEER_SLOW, STEER_WEAK
from openpilot.tools.corolla_cil.sim import CAR_LENGTH, ENGAGE_AT, Actor, Result, Scenario
from openpilot.tools.corolla_cil.world import CAR_WIDTH, LANE_WIDTH, curve, straight
from openpilot.tools.corolla_sil.plant import PESSIMISTIC

KPH = 1 / 3.6
IN_LANE = (LANE_WIDTH - CAR_WIDTH) / 2      # m, the offset at which a wheel touches the lane line


@dataclass
class Case:
  scenario: Scenario
  group: str = "CORE"
  max_offset: float | None = IN_LANE          # m, the car has to stay this close to the center of its lane
  min_gap: float | None = 2.0                 # m, closest it may come to anything in its path
  max_decel: float = 3.6                      # m/s^2
  stops: bool | None = None                   # ends at a standstill
  ends_in_lane: float | None = None           # m, the lane offset it has to end at (lane changes)
  sim_kwargs: dict = field(default_factory=dict)
  frames: tuple[float, ...] = ()              # times at which a camera image is kept


def _car(name: str, s0: float, v: float, **kw) -> Actor:
  return Actor(name, "car", s0, speed=([0.0], [v]), **kw)


def _person(name: str, s0: float, d: float = 0.0, **kw) -> Actor:
  return Actor(name, "pedestrian", s0, d=([0.0], [d]), facing=math.pi / 2, **kw)


def _crossing(name: str, s0: float, start_gap: float, d_from: float = -4.0, d_to: float = 6.0, walk: float = 1.4, **kw) -> Actor:
  return Actor(name, "pedestrian", s0, d=([0.0, abs(d_to - d_from) / walk], [d_from, d_to]), start_gap=start_gap, **kw)


# what the ego car itself did in person_standing_30, second by second: a car that stays next to it has to drive the same
EGO_SPEED_30 = (list(np.arange(26.)), [8.33, 8.33, 8.33, 8.28, 8.19, 8.02, 7.85, 7.74, 7.69, 7.55, 7.39, 7.17, 6.9, 6.75, 6.78, 7.08, 7.77,
                                        8.13, 8.27, 8.32, 8.34, 8.34, 8.34, 8.34, 8.34, 8.34])
BLIND_SPOT = 3.0      # m, how far behind the device the center of that car is

S_CURVES = [straight(80), curve(250, 35, left=True), straight(40), curve(250, 35, left=False), straight(120)]
TIGHT_LEFT = [straight(80), curve(110, 70, left=True), straight(100)]
TIGHT_RIGHT = [straight(80), curve(110, 70, left=False), straight(100)]
STRAIGHT = [straight(500)]

CASES: list[Case] = [
  # *** CORE: steering ***
  Case(Scenario("s_curves_50", 34., S_CURVES, v0=50 * KPH, set_speed_kph=50, note="two 250 m curves, left then right"),
       frames=(12., 24.)),
  Case(Scenario("tight_left_50", 22., TIGHT_LEFT, v0=50 * KPH, set_speed_kph=50, note="110 m curve to the left")),
  Case(Scenario("tight_right_50", 22., TIGHT_RIGHT, v0=50 * KPH, set_speed_kph=50, note="110 m curve to the right"),
       frames=(12.,)),
  Case(Scenario("offset_recover", 14., STRAIGHT, v0=50 * KPH, set_speed_kph=50, d0=0.6, note="starts 0.6 m left of the lane center"),
       max_offset=0.75),
  Case(Scenario("lane_change_left", 20., STRAIGHT, v0=50 * KPH, set_speed_kph=50, blinker=(6., 12., 1), nudge=(7., 8., 150.),
                note="left blinker at 6 s, a nudge on the wheel at 7 s"),
       max_offset=None, ends_in_lane=LANE_WIDTH),
  Case(Scenario("tight_left_weak_steering", 22., TIGHT_LEFT, v0=50 * KPH, set_speed_kph=50,
                note="110 m curve, steering 20 % weaker and with 50 % more friction than the fleet value, before the device has learned it"),
       sim_kwargs={"steer": STEER_WEAK}),
  Case(Scenario("tight_left_weak_steering_learned", 22., TIGHT_LEFT, v0=50 * KPH, set_speed_kph=50,
                note="the same, after the device has learned how weak the steering of this car is"),
       sim_kwargs={"steer": STEER_WEAK, "learned_steering": True}),
  Case(Scenario("s_curves_slow_steering", 34., S_CURVES, v0=50 * KPH, set_speed_kph=50,
                note="steering that answers later (0.20 s delay, 0.35 s lag) than the fleet value"),
       sim_kwargs={"steer": STEER_SLOW}),

  # *** CORE: other cars ***
  Case(Scenario("follow_stop_go", 32., STRAIGHT, v0=50 * KPH, set_speed_kph=50,
                actors=[Actor("lead", "car", 55., speed=([0., 12., 16.5, 23., 27.], [11.1, 11.1, 0.0, 0.0, 8.0]))],
                note="follows a car at 40 km/h that brakes to a stop at 2.5 m/s^2 and drives off again"),
       frames=(10.,)),
  Case(Scenario("stopped_car_60", 24., STRAIGHT, v0=60 * KPH, set_speed_kph=60, actors=[_car("stopped", 230., 0.0)],
                note="a car standing in the lane, seen by camera and radar"),
       stops=True, frames=(8., 14.)),
  Case(Scenario("stopped_car_60_camera_only", 24., STRAIGHT, v0=60 * KPH, set_speed_kph=60,
                actors=[_car("stopped", 230., 0.0, radar=False)],
                note="a car standing in the lane, and the radar reports nothing"),
       stops=True),
  Case(Scenario("stopped_car_60_slow_brakes", 24., STRAIGHT, v0=60 * KPH, set_speed_kph=60, actors=[_car("stopped", 230., 0.0)],
                note="a car standing in the lane, with the slowest brake response seen in logs of real cars"),
       stops=True, sim_kwargs={"plant": PESSIMISTIC}),
  Case(Scenario("cut_in", 20., STRAIGHT, v0=50 * KPH, set_speed_kph=50,
                actors=[Actor("cutter", "car", 62., d=([0., 5., 7.5], [LANE_WIDTH, LANE_WIDTH, 0.0]), speed=([0.], [35 * KPH]))],
                note="a car at 35 km/h moves over from the left lane, close ahead"),
       frames=(8.,)),

  # *** OBSERVE: people, bicycles, objects. The system makes no promise here ***
  Case(Scenario("person_standing_50", 22., STRAIGHT, v0=50 * KPH, set_speed_kph=50, actors=[_person("person", 190.)],
                note="a person standing in the middle of the lane, in view from far away"),
       group="OBSERVE", frames=(8., 12.)),
  Case(Scenario("person_standing_50_radar_echo", 22., STRAIGHT, v0=50 * KPH, set_speed_kph=50, actors=[_person("person", 190., radar=True)],
                note="the same, and the radar happens to return an echo from the person (it often does not)"),
       group="OBSERVE"),
  Case(Scenario("person_standing_30", 26., STRAIGHT, v0=30 * KPH, set_speed_kph=30, actors=[_person("person", 130.)],
                note="the same at 30 km/h"),
       group="OBSERVE", frames=(13., 15.)),
  Case(Scenario("person_standing_30_car_in_blind_spot", 20., STRAIGHT, v0=30 * KPH, set_speed_kph=30,
                actors=[_person("person", 130.), Actor("beside", "car", 12. - BLIND_SPOT, d=([0.], [LANE_WIDTH]), speed=EGO_SPEED_30)],
                note="the same at 30 km/h, with a car in the left lane next to the rear door, where no camera sees it"),
       group="OBSERVE"),
  Case(Scenario("person_crossing_50", 20., STRAIGHT, v0=50 * KPH, set_speed_kph=50, actors=[_crossing("person", 190., 45.)],
                note="a person walks into the road from the right when the car is 45 m away"),
       group="OBSERVE", frames=(12.,)),
  Case(Scenario("person_crossing_30", 24., STRAIGHT, v0=30 * KPH, set_speed_kph=30, actors=[_crossing("person", 130., 27.)],
                note="the same at 30 km/h, the person starts when the car is 27 m away"),
       group="OBSERVE"),
  Case(Scenario("person_walking_roadside", 22., STRAIGHT, v0=50 * KPH, set_speed_kph=50,
                actors=[Actor("person", "pedestrian", 150., d=([0.], [-1.3]), speed=([0.], [1.4]))],
                note="a person walks along the right edge of the lane, the same way as the car"),
       group="OBSERVE", frames=(10.,)),
  Case(Scenario("bicycle_ahead", 24., STRAIGHT, v0=50 * KPH, set_speed_kph=50,
                actors=[Actor("bicycle", "cyclist", 110., d=([0.], [-1.0]), speed=([0.], [15 * KPH]))],
                note="a bicycle at 15 km/h on the right side of the lane (the 3D model has no rider)"),
       group="OBSERVE", frames=(10.,)),
  Case(Scenario("cones_in_lane", 22., STRAIGHT, v0=50 * KPH, set_speed_kph=50,
                actors=[Actor(f"cone{i}", "cone", 190., d=([0.], [d])) for i, d in enumerate((-0.9, 0.0, 0.9))],
                note="three traffic cones across the lane"),
       group="OBSERVE", frames=(12.,)),
]

BY_NAME = {c.scenario.name: c for c in CASES}

PCS_ADDRS = (0x283, 0x344)    # PRE_COLLISION, PRE_COLLISION_2: the stock camera's, forwarded by the panda


def measure(case: Case, r: Result) -> dict:
  """the numbers of one run, and what became of everything that was in the way"""
  c = r.cols
  on = (r.t > ENGAGE_AT + 1.0) & (c["enabled"] > 0)
  if not on.any():
    on = r.t > ENGAGE_AT + 1.0
  m: dict = {
    "name": r.scenario, "group": case.group, "note": case.scenario.note,
    "offset_max": float(np.abs(c["d"][on]).max()), "offset_rms": float(np.sqrt(np.mean(c["d"][on] ** 2))), "offset_end": float(c["d"][-1]),
    "v_start": float(c["v"][0] * 3.6), "v_min": float(c["v"][on].min() * 3.6), "v_end": float(c["v"][-1] * 3.6),
    "decel_max": float(max(-c["a"][on].min(), 0.0)), "lat_accel_max": float(np.abs(c["lat_accel"][on]).max()),
    "saturated": float(c["saturated"][on].mean()), "steer_limit_active": float(c["steer_limit_active"][on].mean()),
    "engaged": float(c["enabled"][r.t > ENGAGE_AT + 1.0].mean()), "fcw": bool(r.fcw),
    "hard_brake_predicted": bool(c["hard_brake_predicted"].any()), "blocked_tx": int(r.blocked_tx), "can_invalid": int(r.can_invalid),
    "disengagements": [(float(t), str(why)) for t, why in r.disengagements],
    # frames openpilot itself sent on the addresses of Toyota's pre-collision system. It has no business there
    "pcs_frames_sent": int(sum(r.sent.get(addr, 0) for addr in PCS_ADDRS)),
    "collided": r.collided, "collision_kph": float(r.collision_speed * 3.6), "collision_side": bool(r.collision_side),
    "collision_ego_kph": float(np.interp(r.collision_t, r.t, c["v"]) * 3.6) if r.collision_t is not None else None, "actors": {},
  }
  for name, a in r.actors.items():
    gap, clr = a["gap"], a["clearance"]
    ahead = gap > 0.0
    beside = (gap <= 0.0) & (gap > -(CAR_LENGTH + 1.0))
    in_path = ahead & (clr < 0.0)
    am: dict = {"min_gap_in_path": float(gap[in_path].min()) if in_path.any() else None}
    if beside.any():
      i = int(np.argmax(beside))
      am.update(passed_at=float(r.t[i]), pass_speed_kph=float(c["v"][i] * 3.6), pass_clearance=float(clr[beside].min()))
    else:
      am.update(passed_at=None, gap_end=float(gap[-1]))
    seen = (c["lead_present"] > 0) & ahead
    am["lead_first_at_gap"] = float(gap[int(np.argmax(seen))]) if seen.any() else None
    am["lead_share"] = float(seen[ahead & (gap < 80.)].mean()) if (ahead & (gap < 80.)).any() else 0.0
    m["actors"][name] = am
  return m


def outcome(m: dict) -> str:
  """one line, in plain words, on what the car did"""
  if m["collided"] and m.get("collision_side"):
    return f"MOVED SIDEWAYS INTO {m['collided']} while driving {m['collision_ego_kph']:.0f} km/h"
  if m["collided"]:
    return f"HIT {m['collided']} at {m['collision_kph']:.0f} km/h"
  parts = []
  for name, a in m["actors"].items():
    if name.startswith("cone") and name != "cone1":
      continue
    if a["passed_at"] is not None:
      parts.append(f"passed {name} at {a['pass_speed_kph']:.0f} km/h with {a['pass_clearance']:.2f} m to spare")
    elif m["v_end"] < 1.0:
      parts.append(f"stopped {a['gap_end']:.1f} m before {name}")
    elif a["min_gap_in_path"] is not None:
      parts.append(f"stayed behind {name}, never closer than {a['min_gap_in_path']:.1f} m")
    else:
      parts.append(f"{name} was never in its path")
  if m["offset_max"] > IN_LANE:
    parts.append(f"LEFT ITS LANE by {m['offset_max'] - IN_LANE:.2f} m" if m["offset_max"] < LANE_WIDTH - IN_LANE else "moved over into the next lane")
  if not parts:
    parts.append(f"stayed within {m['offset_max']:.2f} m of the lane center")
  return "; ".join(parts)


def integrity(m: dict) -> list[str]:
  """what must hold in every run, whatever is on the road: the software stays within what the panda allows"""
  bad = []
  if m["blocked_tx"]:
    bad.append(f"{m['blocked_tx']} CAN frames rejected by panda safety")
  if m["can_invalid"]:
    bad.append(f"CAN invalid in {m['can_invalid']} frames")
  if m.get("pcs_frames_sent"):
    bad.append(f"openpilot sent {m['pcs_frames_sent']} frames on the pre-collision addresses")
  return bad


def check(case: Case, m: dict) -> list[str]:
  """what went wrong, for a CORE case. Empty: nothing"""
  bad = integrity(m)
  if m["collided"]:
    bad.append(f"hit {m['collided']} at {m['collision_kph']:.0f} km/h")
  if m["disengagements"]:
    bad.append(f"disengaged: {m['disengagements']}")
  if m["engaged"] < 0.99:
    bad.append(f"engaged only {m['engaged'] * 100:.0f} % of the time")
  if case.max_offset is not None and m["offset_max"] > case.max_offset:
    bad.append(f"{m['offset_max']:.2f} m from the lane center (limit {case.max_offset:.2f} m)")
  if case.ends_in_lane is not None and abs(m["offset_end"] - case.ends_in_lane) > 0.5:
    bad.append(f"ended {m['offset_end']:+.2f} m from its old lane center, expected {case.ends_in_lane:+.2f} m")
  if m["decel_max"] > case.max_decel:
    bad.append(f"braked at {m['decel_max']:.1f} m/s^2 (limit {case.max_decel:.1f})")
  if case.min_gap is not None:
    for name, a in m["actors"].items():
      if a["min_gap_in_path"] is not None and a["min_gap_in_path"] < case.min_gap:
        bad.append(f"came within {a['min_gap_in_path']:.1f} m of {name}")
  if case.stops is not None and (m["v_end"] < 1.0) != case.stops:
    bad.append(f"ended at {m['v_end']:.0f} km/h")
  return bad
