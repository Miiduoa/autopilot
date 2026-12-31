"""Compare a working and a stalled synthetic map feed in the Corolla longitudinal simulator."""
import numpy as np

from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import Mode, Policy
from openpilot.tools.corolla_sil.plant import NOMINAL, PESSIMISTIC
from openpilot.tools.corolla_sil.sim import ClosedLoop, Scenario

PLANTS = {'nominal': NOMINAL, 'pessimistic': PESSIMISTIC}
SIGN_M = 500.


class MapOutage(ClosedLoop):
  def _map_data(self, t: float):
    # Last update at t=1 s. Keep its original timestamp through the outage.
    if 2. <= t < 24.:
      return self.map_msg, t - self.map_t
    return super()._map_data(t)


def simulate(loop, plant, mode):
  # A synthetic 90 -> 80 km/h sign. Compare the same physical location on every pass.
  sc = Scenario("map update outage", 38., v0=90. / 3.6, set_speed_kph=130. if mode == Mode.assist else 90.,
                speed_limits=([0., SIGN_M], [90., 80.]),
                params={'SpeedLimitMode': int(mode), 'SpeedLimitPolicy': int(Policy.map_data_only), 'IsMetric': True})
  result = loop(sc, plant=PLANTS[plant]).run()
  assert not result.disengagements and not result.collided, result.summary()
  assert result.blocked_tx == result.can_invalid == result.safety_invalid == 0, result.summary()
  assert result.cols['x'][-1] > SIGN_M
  return result


class TestMapOutage(OpenpilotTestCase):
  @parameterized.expand(list(PLANTS), ids=str)
  def test_stale_limit_and_recovery(self, plant):
    fresh = simulate(ClosedLoop, plant, Mode.assist)
    outage = simulate(MapOutage, plant, Mode.assist)
    # The resolver expires this message after 10 s. SLA still uses the last valid
    # value, which keeps the car near 90 and misses the lower limit in this case.
    # This is a measured limitation, not a target for driving on public roads.
    speed = outage.cols['v_true'] * 3.6
    limit = outage.cols['speed_limit'] * 3.6
    stale = (outage.t > 11.1) & (outage.t < 24.)
    np.testing.assert_allclose(limit[outage.t < 10.9], 90., atol=0.01)
    np.testing.assert_array_equal(limit[stale], 0.)
    np.testing.assert_allclose(speed[stale], 90., atol=1.5)
    np.testing.assert_allclose(limit[outage.t >= 24.1], 80., atol=0.01)
    self.assertAlmostEqual(speed[-1], 80., delta=1.5)
    self.assertLessEqual(np.interp(SIGN_M, fresh.cols['x'], fresh.cols['v_true']) * 3.6, 82.5)
    self.assertGreater(np.interp(SIGN_M, outage.cols['x'], speed), 88.)

  @parameterized.expand(list(PLANTS), ids=str)
  def test_information_only(self, plant):
    fresh = simulate(ClosedLoop, plant, Mode.information)
    outage = simulate(MapOutage, plant, Mode.information)
    self.assertTrue(np.any(fresh.cols['speed_limit'] != outage.cols['speed_limit']))
    np.testing.assert_array_equal(fresh.cols['pcm_cmd'], outage.cols['pcm_cmd'])
    np.testing.assert_allclose(fresh.cols['v_true'] * 3.6, 90., atol=1.5)
