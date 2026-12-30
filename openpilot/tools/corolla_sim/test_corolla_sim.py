import numpy as np

from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.tools.corolla_sim.plant import NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sim.scenarios import Case, all_cases
from openpilot.tools.corolla_sim.sim import run

PLANTS = {"nominal": NOMINAL, "pessimistic": PESSIMISTIC}


class TestCorollaSim(OpenpilotTestCase):
  @parameterized.expand([(case, plant) for case in all_cases() for plant in PLANTS],
                        ids=lambda case, plant: f"{case.group}_{case.scenario.name}_{plant}")
  def test_scenario(self, case: Case, plant: str):
    r = run(case.scenario, plant=PLANTS[plant], **(case.sim_kwargs or {}))
    v_end = r.cols["v_true"][-1] * 3.6

    # whatever happens on the road, every frame sent must be one panda safety lets through,
    # and the virtual car's CAN must satisfy the real CarState parser and panda's own RX checks
    assert r.blocked_tx == 0, r.summary()
    assert r.can_invalid == 0 and r.safety_invalid == 0, r.summary()
    assert r.cols["accel_cmd"].min() >= -3.5 and r.cols["accel_cmd"].max() <= 2.0

    assert r.collided == case.collision, r.summary()
    assert bool(r.disengagements) == case.disengages, f"{r.summary()} {r.disengagements}"
    if case.collision:
      return

    assert r.min_gap >= case.min_gap, r.summary()
    assert r.max_decel <= case.max_decel, r.summary()
    if case.max_jerk is not None:
      assert r.max_jerk <= case.max_jerk, r.summary()
    if case.final_speed is not None:
      assert abs(v_end - case.final_speed[0]) <= case.final_speed[1], f"{r.summary()}, ends at {v_end:.1f} km/h"
    if case.max_speed_at is not None:
      position, limit = case.max_speed_at
      v_there = float(np.interp(position, r.cols["x"], r.cols["v_true"])) * 3.6
      assert v_there <= limit, f"{r.summary()}, {v_there:.1f} km/h at {position:.0f} m"
    if case.stops is not None:
      assert (v_end < 0.1) == case.stops, f"{r.summary()}, ends at {v_end:.1f} km/h"
