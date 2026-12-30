"""
Road situations for the closed loop simulation.

Two kinds: hand built ones that isolate one behavior (a launch, a hard braking lead, a cut-in, a hill), and
real ones where the lead vehicle replays the speed of a real Corolla recorded in traffic, on the real grade.
"""
import json
import os
from dataclasses import replace

import numpy as np

from openpilot.cereal import log
from openpilot.sunnypilot.tools.altis_sim.closed_loop import Scenario

DT = 0.01
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
KPH = 1 / 3.6


def profile(duration, points):
  """piecewise linear speed profile from (time, speed) points, one value per 10 ms"""
  t = np.arange(0.0, duration + 15.0, DT)
  ts, vs = zip(*points, strict=True)
  return np.interp(t, ts, vs)


def follow_gap(v, t_follow=1.45):
  """the gap the planner settles at behind a lead driving at v"""
  return t_follow * v + 6.0


def synthetic() -> list[Scenario]:
  s = []

  # *** no lead: cruise control ***
  s.append(Scenario("launch to 60 km/h, free road", 30, v0=0.0, v_cruise=60 * KPH, tags=("cruise", "launch")))
  s.append(Scenario("set speed 60 -> 100 km/h", 40, v0=60 * KPH, v_cruise=profile(40, [(0, 60 * KPH), (5, 60 * KPH), (5.01, 100 * KPH)]),
                    tags=("cruise",)))
  s.append(Scenario("set speed 100 -> 60 km/h", 40, v0=100 * KPH, v_cruise=profile(40, [(0, 100 * KPH), (5, 100 * KPH), (5.01, 60 * KPH)]),
                    tags=("cruise",)))
  hill = profile(60, [(0, 0), (10, 0), (13, 0.6), (25, 0.6), (30, -0.6), (42, -0.6), (45, 0), (60, 0)])
  s.append(Scenario("cruise 70 km/h over a 6 % hill and descent", 60, v0=70 * KPH, v_cruise=70 * KPH, grade=hill, tags=("cruise", "hill")))

  # *** following ***
  t = np.arange(0.0, 75.0, DT)
  s.append(Scenario("follow at 70 km/h, lead wanders +-5 km/h", 60, v0=20.0, v_cruise=30.0, lead_v=20.0 + 1.4 * np.sin(2 * np.pi * t / 14.0),
                    lead_d0=follow_gap(20.0), tags=("follow",)))
  s.append(Scenario("follow at 110 km/h, lead wanders +-4 km/h", 60, v0=30.5, v_cruise=36.0, lead_v=30.5 + 1.1 * np.sin(2 * np.pi * t / 20.0),
                    lead_d0=follow_gap(30.5), tags=("follow",)))
  s.append(Scenario("lead brakes gently 90 -> 55 km/h", 45, v0=25.0, v_cruise=30.0, lead_v=profile(45, [(0, 25), (8, 25), (18, 15), (45, 15)]),
                    lead_d0=follow_gap(25.0), tags=("follow", "brake")))
  s.append(Scenario("lead brakes hard 90 -> 30 km/h", 40, v0=25.0, v_cruise=30.0, lead_v=profile(40, [(0, 25), (8, 25), (13, 8.3), (40, 8.3)]),
                    lead_d0=follow_gap(25.0), tags=("follow", "brake", "hard")))
  s.append(Scenario("lead emergency stop from 70 km/h", 30, v0=20.0, v_cruise=25.0, lead_v=profile(30, [(0, 20), (6, 20), (9.33, 0), (30, 0)]),
                    lead_d0=follow_gap(20.0), tags=("beyond_acc",)))
  s.append(Scenario("lead stops at a light then goes", 70, v0=16.0, v_cruise=22.0,
                    lead_v=profile(70, [(0, 16), (8, 16), (17, 0), (30, 0), (37, 13), (70, 13)]), lead_d0=follow_gap(16.0),
                    tags=("follow", "stop", "launch")))
  s.append(Scenario("brisk lead launch at a green light", 35, v0=0.0, v_cruise=20.0, lead_v=profile(35, [(0, 0), (5, 0), (11, 14), (35, 14)]),
                    lead_d0=4.5, tags=("launch",)))

  # *** traffic jam ***
  pts, tt = [(0.0, 8.0)], 4.0
  for _ in range(4):
    pts += [(tt, 8.0), (tt + 5, 0.0), (tt + 11, 0.0), (tt + 16, 8.0)]
    tt += 22.0
  s.append(Scenario("stop and go, 0-30 km/h waves", 95, v0=8.0, v_cruise=20.0, lead_v=profile(95, pts), lead_d0=follow_gap(8.0),
                    tags=("jam", "stop", "launch")))
  pts, tt = [(0.0, 0.0)], 3.0
  for k in range(6):
    top = 1.2 + 0.5 * (k % 3)
    pts += [(tt, 0.0), (tt + 2.5, top), (tt + 5.5, top), (tt + 8, 0.0)]
    tt += 13.0
  s.append(Scenario("crawling jam, 0-8 km/h", 85, v0=0.0, v_cruise=15.0, lead_v=profile(85, pts), lead_d0=5.0, tags=("jam", "stop", "launch")))

  # *** things appearing and disappearing ***
  s.append(Scenario("stopped car ahead at 55 km/h", 30, v0=15.0, v_cruise=15.0, lead_v=np.zeros(4500), lead_d0=110.0, tags=("approach", "stop")))
  s.append(Scenario("stopped traffic appears at 110 m, 80 km/h", 25, v0=22.2, v_cruise=22.2, lead_v=np.zeros(4000), lead_visible_from=3.0,
                    lead_gap_at_visible=110.0, tags=("approach", "stop", "hard")))
  # needs more than the 3.5 m/s^2 ACC may brake
  s.append(Scenario("stopped traffic appears at 85 m, 80 km/h", 25, v0=22.2, v_cruise=22.2, lead_v=np.zeros(4000), lead_visible_from=3.0,
                    lead_gap_at_visible=85.0, tags=("beyond_acc",)))
  s.append(Scenario("slow truck ahead on the highway", 45, v0=30.0, v_cruise=30.0, lead_v=np.full(6000, 20.0), lead_d0=130.0, tags=("approach",)))
  s.append(Scenario("close cut-in at 90 km/h, 11 km/h slower", 30, v0=25.0, v_cruise=25.0, lead_v=np.full(4500, 22.0), lead_visible_from=5.0,
                    lead_gap_at_visible=12.0, tags=("cutin", "hard")))
  s.append(Scenario("lead leaves the lane", 35, v0=15.0, v_cruise=25.0, lead_v=np.full(5000, 15.0), lead_d0=follow_gap(15.0),
                    lead_visible_until=10.0, tags=("cutout",)))

  # *** hills while following ***
  s.append(Scenario("stop and go on a 7 % uphill", 60, v0=10.0, v_cruise=20.0,
                    lead_v=profile(60, [(0, 10), (6, 10), (12, 0), (22, 0), (28, 10), (38, 10), (44, 0), (60, 0)]), lead_d0=follow_gap(10.0),
                    grade=0.7, tags=("hill", "stop", "launch")))
  s.append(Scenario("stop and go on a 7 % downhill", 60, v0=10.0, v_cruise=20.0,
                    lead_v=profile(60, [(0, 10), (6, 10), (12, 0), (22, 0), (28, 10), (38, 10), (44, 0), (60, 0)]), lead_d0=follow_gap(10.0),
                    grade=-0.7, tags=("hill", "stop", "launch")))
  return s


def real(kinds=None) -> list[Scenario]:
  """follow a lead that replays a recorded drive, on the recorded grade"""
  with open(os.path.join(DATA, "real_traces.json")) as f:
    meta = json.load(f)
  dt = meta["dt"]
  speeds = np.load(os.path.join(DATA, "real_traces_speed.npy"))
  grades = np.load(os.path.join(DATA, "real_traces_grade.npy")).astype(float)
  out = []
  for i, (kind, v, g) in enumerate(zip(meta["kind"], speeds, grades, strict=True)):
    if kinds and str(kind) not in kinds:
      continue
    duration = (len(v) - 1) * dt
    t_src, t = np.arange(len(v)) * dt, np.arange(0.0, duration, DT)
    lead_v = np.interp(t, t_src, v)
    grade = np.interp(t, t_src, g)
    v0 = float(lead_v[0])
    out.append(Scenario(f"real {kind} #{i}", duration, v0=v0, v_cruise=float(max(lead_v.max() + 3.0, 10.0)), lead_v=lead_v,
                        lead_d0=max(follow_gap(v0), 4.5), grade=grade, tags=("real", str(kind))))
  return out


def all_scenarios() -> list[Scenario]:
  return synthetic() + real()


def with_personality(scenarios, personality=log.LongitudinalPersonality.standard):
  return [replace(s, personality=personality) for s in scenarios]
