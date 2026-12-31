from typing import Any

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.sunnypilot.car.toyota.standstill_hold import HOLD_ACCEL, MAX_GRADE_ACCEL, SETTLE_TIME
from openpilot.common.parameterized import parameterized
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.sunnypilot.selfdrive.controls.lib.steer_limit_speed import STEER_LIMIT_LAT_ACCEL
from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sil.scenarios import Case, all_cases, core
from openpilot.tools.corolla_sil.sim import ClosedLoop, run

PLANTS = {"nominal": NOMINAL, "pessimistic": PESSIMISTIC}
STOPS = [c for c in core() if c.stops or "stop and go" in c.scenario.name or "red light" in c.scenario.name]
BENDS = [c for c in core() if c.max_speed_at is not None and c.max_steer_demand is not None and not c.scenario.targets]


def steer_demand(r, case: Case) -> np.ndarray:
  """lateral acceleration the road asks for at the speed driven, over what the EPS was measured to hold at that speed"""
  v = r.cols["v_true"]
  return v ** 2 * np.abs(np.interp(r.cols["x"], *case.scenario.curvature)) / np.interp(v, *STEER_LIMIT_LAT_ACCEL["TOYOTA_COROLLA_TSS2"])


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
    if case.max_steer_demand is not None:
      demand = steer_demand(r, case)
      assert demand.max() <= case.max_steer_demand, f"{r.summary()}, the road asks for {demand.max():.2f} of what the steering can hold"
    if case.stops is not None:
      assert (v_end < 0.1) == case.stops, f"{r.summary()}, ends at {v_end:.1f} km/h"

  # ACC_TYPE is what the forward camera says about the car's ACC: 1 with full speed range ACC, 2 without. A car that was
  # converted may report either. openpilot only passes the value on, so stopping, holding and pulling away must not depend on it.
  @parameterized.expand(STOPS, ids=lambda case: case.scenario.name)
  def test_acc_type_makes_no_difference(self, case: Case):
    runs = {}
    for acc_type in (1, 2):
      loop = ClosedLoop(case.scenario, acc_type=acc_type)
      runs[acc_type] = loop.run()
      car_state: Any = loop.CI.CS
      assert car_state.acc_type == acc_type
      assert runs[acc_type].blocked_tx == 0 and not runs[acc_type].disengagements, runs[acc_type].summary()
    np.testing.assert_array_equal(runs[1].cols["pcm_cmd"], runs[2].cols["pcm_cmd"])
    np.testing.assert_array_equal(runs[1].cols["v_true"], runs[2].cols["v_true"])

  # Light Standstill Hold is on unless the owner turns it off. It may only change what is asked of a car that already stands:
  # the approach, the stop and where the car stops are the same drive, and on a hill nothing changes at all.
  @parameterized.expand(STOPS, ids=lambda case: case.scenario.name)
  def test_light_standstill_hold(self, case: Case):
    on, off = (run(case.scenario, light_standstill_hold=hold) for hold in (True, False))
    for r in (on, off):
      assert r.blocked_tx == 0 and not r.collided and not r.disengagements, r.summary()

    n = min(len(on.t), len(off.t))
    v_on, v_off, cmd_on, cmd_off = on.cols["v_true"][:n], off.cols["v_true"][:n], on.cols["pcm_cmd"][:n], off.cols["pcm_cmd"][:n]
    first_stop = int(np.argmax(v_off <= 0.0))
    assert v_off[first_stop] <= 0.0
    np.testing.assert_array_equal(v_on[:first_stop + 1], v_off[:first_stop + 1])
    assert on.stop_gap is not None and off.stop_gap is not None and abs(on.stop_gap - off.stop_gap) < 0.05

    grade = float(np.abs(np.interp(on.t[:n], *case.scenario.grade)).max())
    if np.sin(grade) * 9.81 > MAX_GRADE_ACCEL:
      np.testing.assert_array_equal(cmd_on, cmd_off)
      np.testing.assert_array_equal(v_on, v_off)
      return

    # on level ground, once a stop has settled and for as long as the car is kept there:
    # the full request without the setting, the light one with it and never less
    stopped = (v_on <= 0.0) & (v_off <= 0.0) & (on.cols["long_state"][:n] == LongCtrlState.stopping) & (off.cols["long_state"][:n] == LongCtrlState.stopping)
    since = np.zeros(n)
    for i in range(1, n):
      since[i] = since[i - 1] + DT_CTRL if stopped[i] else 0.0
    holding = since > SETTLE_TIME + 1.0
    # only a drive that ends right after the car has stopped may have nothing to compare
    assert holding.any() or on.t[n - 1] - first_stop * DT_CTRL < SETTLE_TIME + 1.5, "the car stood for a while but was never held"
    if holding.any():
      assert np.all(np.abs(cmd_on[holding] - HOLD_ACCEL) < 0.02), f"{cmd_on[holding].min():.2f} to {cmd_on[holding].max():.2f}"
      assert np.all(cmd_off[holding] < -1.8), f"{cmd_off[holding].min():.2f} to {cmd_off[holding].max():.2f}"

    # and it never makes the car leave later, or come closer than the case allows
    moving_on, moving_off = np.flatnonzero(v_on[first_stop:] > 0.0), np.flatnonzero(v_off[first_stop:] > 0.0)
    if len(moving_off):
      assert len(moving_on) and moving_off[0] - 0.6 / DT_CTRL <= moving_on[0] <= moving_off[0]
    assert on.min_gap >= case.min_gap, on.summary()

  # the bends above with Steering Limit Curve Speed switched off in the settings: the car then takes them at the set speed,
  # which is what the setting is for and shows that the cases above test it
  @parameterized.expand(BENDS, ids=lambda case: case.scenario.name)
  def test_without_the_steering_limit_curve_speed(self, case: Case):
    params = Params()
    params.put_bool("SteerLimitSpeed", False, block=True)
    r = run(case.scenario)
    assert case.max_speed_at is not None
    position, limit = case.max_speed_at
    v_there = float(np.interp(position, r.cols["x"], r.cols["v_true"])) * 3.6
    assert r.blocked_tx == 0 and not r.disengagements, r.summary()
    assert v_there > limit + 15, f"{v_there:.1f} km/h at {position:.0f} m"
    assert steer_demand(r, case).max() > 1.5
