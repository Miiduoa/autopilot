"""Single-image geometry tests using synthetic lanes and masks only."""
import unittest

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.corolla_sil import road_footprint as body
from openpilot.tools.corolla_sil.road_data import Sample
from openpilot.tools.corolla_sil.road_eval import Observation, grid


def observation(offset: float, slope: float = 0.) -> Observation:
  lines = np.zeros((6, 33))
  x = offset + slope * np.array(ModelConstants.X_IDXS)
  lines[1], lines[2] = x - 1.75, x + 1.75
  return Observation(lines, np.zeros_like(lines), np.ones(4), np.zeros(2))


def scene() -> Sample:
  road = np.ones((101, 201), dtype=np.int8)
  lane = np.zeros_like(road)
  lane[:, 85:116] = 1
  pose = np.eye(4)
  pose[1, 3] = -1.5
  p2 = np.array([[100., 0., 100., 0.], [0., 100., 50., 0.], [0., 0., 1., 0.]])
  return Sample("um_000000", np.zeros((101, 201, 3), dtype=np.uint8), p2, pose, road, lane, np.eye(4))


class TestRoadFootprint(unittest.TestCase):
  def test_body_axes_dimensions_and_heading_sign(self):
    points = body.footprint(1., 20., 0.)
    self.assertEqual(points.shape, (95, 37, 2))
    np.testing.assert_allclose(points[47, 18], [1., 20.])
    np.testing.assert_allclose(points[0, 0], [.1, 17.685])
    np.testing.assert_allclose(points[-1, -1], [1.9, 22.315])
    turned = body.footprint(0., 30., np.pi / 6)
    np.testing.assert_allclose(turned[-1, 18], [2.315 / 2, 30 + 2.315 * np.cos(np.pi / 6)])
    np.testing.assert_allclose(turned[47, -1], [.90 * np.cos(np.pi / 6), 30 - .45])
    for axis, step in ((0, 4.63 / 94), (1, .05)):
      np.testing.assert_allclose(np.linalg.norm(np.diff(turned, axis=axis), axis=2), step)

  def test_heading_and_camera_offset(self):
    camera = np.array([1., 2.])
    self.assertEqual(body.placement(None, camera, 12.), (0., 0.))
    location = body.placement(observation(.5, -.1), camera, 12.)
    assert location is not None
    np.testing.assert_allclose(location, [.5, np.arctan(-.1)])
    # At 12 m the sampled center is zero, with distinct slopes on its two sides.
    obs = observation(0.)
    knots = np.array(ModelConstants.X_IDXS)
    obs.lines[1:3] += np.maximum(knots - 12., 0.) * .6
    kink = body.placement(obs, np.zeros(2), 12.)
    assert kink is not None
    np.testing.assert_allclose(kink, [0., np.arctan(.3)])

  def test_projection_matches_road_eval(self):
    s = scene()
    h = (s.p2 @ np.linalg.inv(s.rect_to_road))[:, [0, 2, 3]]
    points = body.footprint(-1., 12., 0.)
    pixels, _ = grid(s.p2, s.rect_to_road, x=points[0, :, 0], z=points[:, 0, 1])
    np.testing.assert_allclose(body.project(points, h), pixels)
    with self.assertRaisesRegex(ValueError, "front"):
      body.project(body.footprint(0., 2., 0.), h)

  def test_interior_corners_and_unknown_priority(self):
    mask = np.ones(body.RIGHT.shape, dtype=np.int8)
    pixels = np.moveaxis(np.indices(mask.shape)[::-1], 0, -1)

    def check() -> dict:
      return body.score("road", mask, pixels)

    self.assertEqual(check()["road"], "inside")
    pixels[2, 3, 0] = -1
    self.assertEqual(check()["road"], "unknown")
    mask[12, 13] = 0
    result = check()
    self.assertEqual(result["road"], "outside")
    self.assertEqual((result["road_outside_points"], result["road_unknown_points"]), (1, 1))
    self.assertEqual([result[k] for k in ("road_rear", "road_mid", "road_front")], ["inside"] * 3)
    mask[12, 13], mask[0, 0], mask[-1, -1] = 1, -1, 0
    result = check()
    self.assertEqual([result[k] for k in ("road_rear", "road_mid", "road_front")], ["unknown", "inside", "outside"])

  def test_four_modes_on_same_masks(self):
    s = scene()
    crossed = observation(0.)
    crossed.lines[1] = crossed.lines[2]
    obs = {"aligned": observation(3.), "repeat6": crossed, "identity": observation(50.)}
    rows = {(r["mode"], r["z_m"]): r for r in body.evaluate(s, obs)}
    self.assertEqual(set(rows), {(m, z) for m in body.MODES for z in (12, 20, 30)})
    self.assertEqual(rows["straight", 12]["lane"], "inside")
    self.assertEqual(rows["aligned", 12]["road"], "inside")
    self.assertEqual(rows["aligned", 12]["lane"], "outside")
    self.assertTrue(rows["repeat6", 12]["crossed"])
    self.assertEqual(rows["repeat6", 12]["road"], "unknown")
    self.assertEqual(rows["repeat6", 12]["road_unknown_points"], "")
    self.assertFalse(rows["identity", 12]["crossed"])
    self.assertEqual(rows["identity", 12]["road_unknown_points"], 3515)
