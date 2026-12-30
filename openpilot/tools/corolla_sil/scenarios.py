"""
Road situations for the Corolla closed-loop simulation.

Three groups:
  CORE    everyday driving the system is expected to handle. A collision, a harsh stop or a CAN frame rejected by
          panda safety in any of these is a bug.
  LIMIT   situations beyond what the system can do, kept as tests so that each limit is written down and a change
          that moves it shows up. The driver has to handle these.
  WHATIF  a car that behaves differently from what the logs of real cars showed.

Speeds are km/h in names and m/s in code.
"""
from dataclasses import dataclass, replace

from openpilot.tools.corolla_sil.sim import Scenario, Target
from openpilot.tools.corolla_sil.simulated_car import Driver

KPH = 1 / 3.6


@dataclass
class Case:
  scenario: Scenario
  collision: bool = False               # a collision is the expected outcome (LIMIT and WHATIF only)
  min_gap: float = 2.0                  # m, closest the car may come to anything in its path
  max_decel: float = 3.6                # m/s^2
  max_jerk: float | None = None         # m/s^3, comfort cases only
  final_speed: tuple[float, float] | None = None  # (km/h, tolerance)
  stops: bool | None = None             # ends at a standstill
  disengages: bool = False              # the PCM is expected to drop out
  max_speed_at: tuple[float, float] | None = None  # (position m, km/h): no faster than this when passing that point
  max_steer_demand: float | None = None  # lateral acceleration the road asks for, as a share of what the steering can hold
  group: str = "CORE"
  sim_kwargs: dict | None = None


def lead(gap: float, v: float, **kw) -> Target:
  return Target(x0=gap, speed=([0.0], [v]), **kw)


def braking_lead(gap: float, v: float, decel: float, at: float = 5.0, v_end: float = 0.0, **kw) -> Target:
  return Target(x0=gap, speed=([0.0, at, at + (v - v_end) / decel], [v, v, v_end]), **kw)


def following_gap(v: float) -> float:
  """where the car settles behind a lead at speed v with the standard personality"""
  return 1.45 * v + 6.0


def pedestrian(gap: float = 0.0, appear_at: float = 0.0, seen_as_lead: bool = True, radar: bool = False, vision_range: float = 60.,
               gap_at_appear: float | None = None, vision_delay: float = 0.4) -> Target:
  """Someone standing in the lane. The driving model has no pedestrian output: either it treats the person like a
  lead (seen_as_lead) or it does not. A person is a weak radar target, so there is no radar track by default."""
  return Target(x0=gap, appear_at=appear_at, gap_at_appear=gap_at_appear, radar=radar, radar_range=60.,
                vision_prob=0.9 if seen_as_lead else 0.0, vision_range=vision_range, vision_delay=vision_delay, label="pedestrian")


def lead_brakes(v_kph: float, decel: float, **kw) -> Scenario:
  v = v_kph * KPH
  return Scenario(f"lead brakes to a stop from {v_kph:.0f} at {decel:.1f} m/s^2", 12 + v / decel + v / 2.0, v0=v, set_speed_kph=v_kph + 10,
                  targets=[braking_lead(following_gap(v), v, decel)], **kw)


def stopped_ahead(v_kph: float, name: str = "stopped car ahead", target: Target | None = None) -> Scenario:
  v = v_kph * KPH
  return Scenario(f"{name} at {v_kph:.0f}", 14 + v / 1.5, v0=v, set_speed_kph=v_kph, targets=[replace(target or Target(), x0=6 * v + 60)])


def steps_out(v_kph: float, gap: float, **kw) -> Scenario:
  return Scenario(f"person steps out {gap:.0f} m ahead at {v_kph:.0f}", 14, v0=v_kph * KPH, set_speed_kph=v_kph,
                  targets=[pedestrian(appear_at=3, gap_at_appear=gap, **kw)])


def bend(radius: float, start: float = 300.0, ramp: float = 40.0, length: float = 250.0) -> tuple[list[float], list[float]]:
  """a straight road that turns into a bend of this radius at `start`, eases in and out over `ramp`"""
  return ([0.0, start, start + ramp, start + ramp + length, start + 2 * ramp + length], [0.0, 0.0, 1 / radius, 1 / radius, 0.0])


BEND_AT = 340.0  # m, where a bend from `bend` has reached its full curvature


def core() -> list[Case]:
  c = []
  # *** cruise ***
  c.append(Case(Scenario("pull away and cruise at 50", 30, v0=0, set_speed_kph=50), final_speed=(50, 1.5), max_decel=0.6, max_jerk=3.0))
  c.append(Case(Scenario("hold 100", 20, v0=100 * KPH, set_speed_kph=100), final_speed=(100, 1.0), max_decel=0.3, max_jerk=1.0))
  c.append(Case(Scenario("slow from 110 to a set speed of 90", 30, v0=110 * KPH, set_speed_kph=90), final_speed=(90, 1.5), max_decel=0.8, max_jerk=2.0))
  c.append(Case(Scenario("hold 90 up a 6% hill", 30, v0=90 * KPH, set_speed_kph=90, grade=([0, 5, 8, 30], [0, 0, 0.06, 0.06])),
                final_speed=(90, 2.5), max_decel=1.2))
  c.append(Case(Scenario("hold 90 down a 6% hill", 30, v0=90 * KPH, set_speed_kph=90, grade=([0, 5, 8, 30], [0, 0, -0.06, -0.06])),
                final_speed=(90, 3.0), max_decel=1.2))

  # the map knows the limit drops from 110 to 90 at 1500 m. On a Toyota, Speed Limit Assist takes over once the set speed is 130
  sla = {"SpeedLimitMode": 3, "SpeedLimitPolicy": 1, "IsMetric": True}
  c.append(Case(Scenario("speed limit drops from 110 to 90, Speed Limit Assist on", 75, v0=110 * KPH, set_speed_kph=130,
                         speed_limits=([0, 1500], [110, 90]), params=sla), final_speed=(90, 1.5), max_decel=0.6, max_jerk=1.5, max_speed_at=(1500, 92.5)))

  # *** following ***
  c.append(Case(Scenario("follow a car doing 100", 30, v0=100 * KPH, set_speed_kph=120, targets=[lead(45, 100 * KPH)]),
                final_speed=(100, 1.5), min_gap=30, max_decel=1.0, max_jerk=2.0))
  c.append(Case(Scenario("catch up with a car doing 80 from 110", 40, v0=110 * KPH, set_speed_kph=110, targets=[lead(150, 80 * KPH)]),
                final_speed=(80, 1.5), min_gap=20, max_decel=2.0, max_jerk=2.5))
  c.append(Case(Scenario("lead slows from 100 to 60", 40, v0=100 * KPH, set_speed_kph=110, targets=[braking_lead(46, 100 * KPH, 1.5, v_end=60 * KPH)]),
                final_speed=(60, 1.5), min_gap=15, max_decel=2.5))
  c.append(Case(lead_brakes(60, 2.5), stops=True, min_gap=2.5, max_decel=3.2))
  c.append(Case(lead_brakes(100, 3.0), stops=True, min_gap=2.0))
  c.append(Case(lead_brakes(50, 4.0), stops=True, min_gap=1.0))
  downhill = lead_brakes(50, 2.5, grade=([0.0], [-0.08]))
  downhill.name += " down an 8% hill"
  c.append(Case(downhill, stops=True, min_gap=2.0, max_decel=3.2))

  # *** stopped traffic ahead, seen by camera and radar ***
  c.append(Case(stopped_ahead(50), stops=True, min_gap=2.5, max_decel=2.5, max_jerk=3.0))
  c.append(Case(stopped_ahead(80), stops=True, min_gap=2.5))

  # *** stop and go ***
  wave: tuple[list[float], list[float]] = ([0, 5, 9, 19, 24, 34, 38, 48, 53, 70], [8, 8, 0, 0, 8, 8, 0, 0, 10, 10])
  c.append(Case(Scenario("stop and go queue", 70, v0=8, set_speed_kph=60, targets=[Target(x0=18, speed=wave)]),
                final_speed=(36, 3), min_gap=2.0, max_decel=2.6))
  c.append(Case(Scenario("stop and go queue up an 8% hill", 70, v0=8, set_speed_kph=60, grade=([0.0], [0.08]), targets=[Target(x0=18, speed=wave)]),
                final_speed=(36, 3), min_gap=2.0, max_decel=2.6))
  c.append(Case(Scenario("held at a red light for 40 s behind a car", 75, v0=40 * KPH, set_speed_kph=50,
                         targets=[Target(x0=60, speed=([0, 3, 8, 48, 54, 75], [8, 8, 0, 0, 12, 12]))]), final_speed=(43.2, 3), min_gap=2.0, max_decel=2.5))

  # *** cut-ins ***
  c.append(Case(Scenario("car cuts in 25 m ahead doing 90 while at 100", 35, v0=100 * KPH, set_speed_kph=100,
                         targets=[Target(speed=([0.0], [90 * KPH]), appear_at=5, gap_at_appear=25)]), min_gap=10, final_speed=(90, 2)))
  c.append(Case(Scenario("car cuts in 15 m ahead doing 40 while at 60", 25, v0=60 * KPH, set_speed_kph=60,
                         targets=[Target(speed=([0.0], [40 * KPH]), appear_at=5, gap_at_appear=15)]), min_gap=2.0, final_speed=(40, 2)))

  # *** the driver ***
  c.append(Case(Scenario("driver brakes while following", 15, v0=80 * KPH, set_speed_kph=90, targets=[lead(40, 80 * KPH)],
                         driver=Driver(set_speed_kph=90, brake_from=6.0, brake_accel=-2.0)), disengages=True, min_gap=30))
  c.append(Case(Scenario("driver accelerates past the set speed, then lets go", 30, v0=60 * KPH, set_speed_kph=60,
                         driver=Driver(set_speed_kph=60, gas_window=(5.0, 10.0), gas_accel=1.2)), final_speed=(60, 2.5), max_decel=1.0))

  # *** bends that ask for more than the steering has. The model plans as if the road were straight (it never slows on its own
  # here), so slowing down is left to the steering limit curve speed. The steering can hold 1.82 m/s^2 at these speeds ***
  c.append(Case(Scenario("freeway ramp of 150 m radius, from 90", 50, v0=90 * KPH, set_speed_kph=90, curvature=bend(150)),
                max_speed_at=(BEND_AT, 61.5), max_steer_demand=1.0, max_decel=1.2, max_jerk=2.5, final_speed=(90, 2.0)))
  c.append(Case(Scenario("loop of 60 m radius, from 80", 50, v0=80 * KPH, set_speed_kph=80, curvature=bend(60)),
                max_speed_at=(BEND_AT, 40.0), max_steer_demand=1.05, max_decel=1.3, max_jerk=2.5))
  c.append(Case(Scenario("hairpin of 18 m radius, from 50", 50, v0=50 * KPH, set_speed_kph=50, curvature=bend(18, length=60)),
                max_speed_at=(BEND_AT, 22.0), max_steer_demand=1.05, max_decel=1.0, max_jerk=2.5, final_speed=(50, 2.0)))
  c.append(Case(Scenario("freeway bend of 600 m radius at 100", 30, v0=100 * KPH, set_speed_kph=100, curvature=bend(600)),
                max_steer_demand=0.5, final_speed=(100, 1.0), max_decel=0.3, max_jerk=1.0))
  c.append(Case(Scenario("follow a car doing 50 through a ramp of 150 m radius", 40, v0=50 * KPH, set_speed_kph=90, curvature=bend(150),
                         targets=[lead(following_gap(50 * KPH), 50 * KPH)]), max_steer_demand=0.75, final_speed=(50, 1.5), max_decel=0.5, min_gap=15))
  c.append(Case(Scenario("stopped car in a loop of 60 m radius, from 80", 45, v0=80 * KPH, set_speed_kph=80, curvature=bend(60),
                         targets=[Target(x0=BEND_AT + 80.0)]), stops=True, min_gap=2.5, max_steer_demand=1.05, max_decel=2.5))
  # all three at once: the limit drops to 60 at 400 m, the bend follows at 500 m, the queue stands in the bend
  c.append(Case(Scenario("limit drops to 60, then a loop of 60 m radius with a queue in it", 75, v0=80 * KPH, set_speed_kph=130,
                         curvature=bend(60, start=500.0), speed_limits=([0, 400], [80, 60]), params=sla, targets=[Target(x0=BEND_AT + 280.0)]),
                stops=True, min_gap=2.5, max_speed_at=(400, 62.5), max_steer_demand=1.05, max_decel=2.5))

  # *** a person standing in the lane whom the model treats like a lead ***
  c.append(Case(stopped_ahead(30, "person in the lane, treated as a lead from 60 m,", pedestrian()), stops=True, min_gap=2.0, max_decel=2.5))
  c.append(Case(stopped_ahead(50, "person in the lane, treated as a lead from 60 m,", pedestrian()), stops=True, min_gap=1.5))
  c.append(Case(steps_out(30, 30), stops=True, min_gap=1.5))
  return c


def limits() -> list[Case]:
  c = []
  # the model does not treat the person as a lead and its driving policy does not slow down: nothing brakes
  c.append(Case(stopped_ahead(50, "person in the lane the model does not react to,", pedestrian(seen_as_lead=False)), collision=True))
  # a radar return alone does not make a lead above 4 m/s
  c.append(Case(stopped_ahead(60, "stopped object only the radar sees,", Target(vision_prob=0.0)), collision=True))
  # stepping out closer than the car can stop in
  c.append(Case(steps_out(50, 12), collision=True))
  # a stopped car first seen as a lead at 110 m is too late at 120 km/h with 3.5 m/s^2 of braking
  c.append(Case(stopped_ahead(120, "stopped car first treated as a lead at 110 m,"), collision=True))
  # hard braking of the car ahead at motorway speed from the normal following distance
  c.append(Case(lead_brakes(100, 5.0), collision=True))
  c.append(Case(lead_brakes(100, 8.8), collision=True))
  for case in c:
    case.group = "LIMIT"
  return c


def whatif() -> list[Case]:
  # a PCM that drops out below 28 mph, which is what the DBC says ACC_TYPE 2 cars do with the factory system
  sc = lead_brakes(60, 2.5)
  sc.name += ", PCM locks out below 45"
  return [Case(sc, disengages=True, collision=True, group="WHATIF", sim_kwargs={"low_speed_lockout": True})]


def all_cases() -> list[Case]:
  return core() + limits() + whatif()
