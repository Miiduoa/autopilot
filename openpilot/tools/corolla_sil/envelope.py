#!/usr/bin/env python3
"""
Where the limits are: sweeps of the closed-loop Corolla simulation, printed as markdown tables.

  ./envelope.py            all tables (a few minutes on 4 cores)
  ./envelope.py stopped    one of: stopped, lead, cutin

Every number is the worse of the fitted car and the deliberately slower one (plant.py).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sil.scenarios import KPH, braking_lead, following_gap
from openpilot.tools.corolla_sil.sim import Scenario, Target, run

PLANTS = (NOMINAL, PESSIMISTIC)


def collides(sc: Scenario) -> bool:
  return any(run(sc, plant=p).collided for p in PLANTS)


def bisect(lo: float, hi: float, fails, tol: float) -> float:
  """smallest value in [lo, hi] for which fails(value) is False, given that it fails at lo and passes at hi"""
  if fails(hi):
    return float("inf")
  if not fails(lo):
    return lo
  while hi - lo > tol:
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if fails(mid) else (lo, mid)
  return hi


# *** something standing in the lane: how far away must the model start treating it as a lead? ***
def stopped_scenario(v_kph: float, seen_from: float, radar: bool, delay: float = 0.3) -> Scenario:
  v = v_kph * KPH
  target = Target(x0=seen_from + 3 * v, radar=radar, vision_range=seen_from, vision_delay=delay, vision_prob=0.9)
  return Scenario(f"stopped object at {v_kph}", 12 + v / 1.5, v0=v, set_speed_kph=v_kph, targets=[target])


def stopped_row(v_kph: float) -> str:
  need = [bisect(2.0, 400.0, lambda d, radar=radar: collides(stopped_scenario(v_kph, d, radar)), 1.0) for radar in (True, False)]
  ideal = (v_kph * KPH) ** 2 / (2 * 3.5)
  return f"| {v_kph:.0f} | {ideal:.0f} | {need[0]:.0f} | {need[1]:.0f} |"


# *** the car ahead brakes to a stop from the normal following distance: how hard can it brake? ***
def lead_scenario(v_kph: float, decel: float, foresees: bool) -> Scenario:
  v = v_kph * KPH
  return Scenario(f"lead brakes from {v_kph}", 12 + v / decel + v / 2.0, v0=v, set_speed_kph=v_kph + 10,
                  targets=[braking_lead(following_gap(v), v, decel)], model_foresees=foresees)


def lead_row(v_kph: float) -> str:
  # search on -decel so that "fails" is at the low end
  ok = [-bisect(-9.8, -1.0, lambda d, f=f: collides(lead_scenario(v_kph, -d, f)), 0.1) for f in (False, True)]
  return f"| {v_kph:.0f} | {following_gap(v_kph * KPH):.0f} | {ok[0]:.1f} ({ok[0] / 9.81:.2f} g) | {ok[1]:.1f} ({ok[1] / 9.81:.2f} g) |"


# *** a slower car cuts in: how close can it do that? ***
def cutin_scenario(v_kph: float, dv_kph: float, gap: float) -> Scenario:
  v = v_kph * KPH
  target = Target(speed=([0.0], [(v_kph - dv_kph) * KPH]), appear_at=4.0, gap_at_appear=gap)
  return Scenario(f"cut-in at {v_kph}", 24, v0=v, set_speed_kph=v_kph, targets=[target])


def cutin_row(v_kph: float) -> str:
  need = [bisect(1.0, 120.0, lambda g, dv=dv: collides(cutin_scenario(v_kph, dv, g)), 0.5) for dv in (10, 20, 40) if dv < v_kph]
  return f"| {v_kph:.0f} | " + " | ".join(f"{g:.0f}" for g in need) + " |"


TABLES = {
  "stopped": ("Distance (m) at which the model has to start treating a stationary object in the lane as a lead for the car to stop in time",
              "| speed km/h | physical minimum at 3.5 m/s^2 | with a radar track too | camera only (a person) |\n|---|---|---|---|",
              stopped_row, (20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120)),
  "lead": ("Hardest braking to a stop by the car ahead that ends without a collision, from the normal following distance",
           "| speed km/h | following distance m | model reacts to what the lead does | model knows what the lead will do |\n|---|---|---|---|",
           lead_row, (30, 50, 60, 80, 100, 110)),
  "cutin": ("Smallest gap (m) at which a slower car can cut in without a collision",
            "| speed km/h | 10 km/h slower | 20 km/h slower | 40 km/h slower |\n|---|---|---|---|",
            cutin_row, (50, 60, 80, 100, 110)),
}


def main() -> None:
  wanted = sys.argv[1:] or list(TABLES)
  with ProcessPoolExecutor() as pool:
    for name in wanted:
      title, header, row, speeds = TABLES[name]
      print(f"\n{title}\n\n{header}")
      for line in pool.map(row, speeds):
        print(line, flush=True)


if __name__ == "__main__":
  main()
