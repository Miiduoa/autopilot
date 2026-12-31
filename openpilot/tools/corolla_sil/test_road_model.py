"""Check the pinned road model protocol without weights or runtime downloads."""
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from openpilot.tools.corolla_sil import road_model as rm

P2 = np.array([[720., 0., 612., 44.], [0., 718., 173., .2], [0., 0., 1., .01]])
STATES = {"state_img_q": ((2, 5, 6, 128, 256), np.uint8), "state_desire_q": ((132, 1, 8), np.float32),
          "state_feat_q": ((128, 1, 512), np.float32)}


def response(step: int) -> list[np.ndarray]:
  raw = np.zeros((1, 2580), np.float32)
  raw[0, 0] = step
  return [raw, *(np.full(shape, step + j, dtype) for j, (shape, dtype) in enumerate(STATES.values()))]


class TestRoadModel(unittest.TestCase):
  def test_pinned_weights_checked_before_session(self):
    self.assertEqual(rm.MODEL_SHA, "586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c")
    ort = Mock()
    with patch.object(rm, "import_module", return_value=ort), patch.object(Path, "read_bytes", return_value=b"wrong weights"), self.assertRaises(ValueError):
      rm.session_for(Path("model.onnx"))
    ort.InferenceSession.assert_not_called()

  def test_inverse_rays_and_angle_directions(self):
    # Rectified camera is rolled 90 degrees. Both translations must drop out for rays at infinity.
    pose = np.array([[0., -1., 0., .2], [1., 0., 0., -1.6], [0., 0., 1., .3], [0., 0., 0., 1.]])
    for view, f, cy in ((0, 910., 47.6), (1, 455., 151.8)):
      point = np.array([256 + .2*f, cy - .1*f, 1.])
      for mode, ray in (("identity", [.2, -.1, 1.]), ("aligned", [-.1, -.2, 1.])):
        np.testing.assert_allclose(rm.warp(P2, pose, mode, view) @ point, P2[:, :3] @ ray, atol=5e-5)
      for mode, yaw, pitch in (("left", -1.5, 0.), ("right", 1.5, 0.), ("up", 0., -1.), ("down", 0., 1.)):
        pixel = rm.warp(P2, np.eye(4), mode, view) @ [256, cy, 1.]
        ray = np.linalg.solve(P2[:, :3], pixel)
        np.testing.assert_allclose(np.rad2deg(np.arctan2(ray[:2], ray[2])), [yaw, pitch], atol=1e-5)
    for mode, view in (("bad", 0), ("aligned", 2)):
      with self.assertRaises(ValueError):
        rm.warp(P2, pose, mode, view)

  @unittest.skipUnless(find_spec("cv2"), "OpenCV color conversion requires the road inference environment")
  def test_odd_rgb_primaries(self):
    rgb = np.array([[[255, 0, 0], [0, 0, 0], [0, 0, 255]], [[0, 255, 0], [255, 255, 255], [0, 0, 0]],
                    [[0, 255, 0], [0, 0, 0], [255, 255, 255]]], np.uint8)
    for full_range, expected in (
      (False, ([[82, 16, 41], [145, 235, 16], [145, 16, 235]], [[90, 240], [54, 128]], [[240, 110], [34, 128]])),
      (True, ([[76, 0, 29], [150, 255, 0], [150, 0, 255]], [[85, 255], [43, 128]], [[255, 107], [21, 128]])),
    ):
      for plane, values in zip(rm.planes(rgb, full_range=full_range), expected, strict=True):
        np.testing.assert_array_equal(plane, np.array(values, np.uint8), strict=True)
    for bad in (rgb[:1], rgb[:, :, :2], rgb.astype(float)):
      with self.assertRaises(ValueError):
        rm.planes(bad)

  def test_pack_plane_order_clamping_and_subsampling(self):
    y = np.arange(63, dtype=np.uint8).reshape(9, 7)
    u = np.arange(20, dtype=np.uint8).reshape(5, 4) + 70
    v = u + 100
    transform = np.array([[1., 0., 2.], [0., 1., -2.], [0., 0., 1.]], np.float32)
    packed, outside = rm.pack((y, u, v), transform)
    self.assertEqual((packed.shape, packed.dtype, outside), ((6, 128, 256), np.uint8, 512 * 256 - 5 * 9))
    np.testing.assert_array_equal(packed[:, 2, 1], [y[2, 4], y[3, 4], y[2, 5], y[3, 5], u[1, 2], v[1, 2]])
    np.testing.assert_array_equal(packed[:, 0, 0], [2, 2, 3, 3, 71, 171])
    np.testing.assert_array_equal(packed[:, -1, -1], [62, 62, 62, 62, 89, 189])

  def test_projective_division_and_nearest_uv(self):
    matrix = np.array([[1., .1, 5.], [0., 1., 7.], [.01, .02, 1.]], np.float32)
    r, c, _ = rm.indices(matrix, (200, 300), 2)
    for row, col in ((7, 91), (35, 232), (120, 1)):
      x, y, z = matrix @ [col * 2, row * 2, 1]
      self.assertEqual((r[row, col], c[row, col]), (round(y / z / 2), round(x / z / 2)))
    for bad in (np.full((3, 3), np.nan), np.zeros((3, 3)), np.diag([1., 1., -1.])):
      with self.assertRaises(ValueError):
        rm.indices(bad, (200, 300), 2)

  def test_lane_edge_y_log_std_and_probability_indices(self):
    raw = np.full((1, 2580), -9., np.float32)
    values = np.arange(198, dtype=np.float32).reshape(6, 33)
    logs = np.linspace(-5., 12., 198, dtype=np.float32).reshape(6, 33)
    raw[0, :264:2], raw[0, 536:668:2] = values[:4].ravel(), values[4:].ravel()
    raw[0, 264:528:2], raw[0, 668:800:2] = logs[:4].ravel(), logs[4:].ravel()
    raw[0, [529, 531, 533, 535]] = [-3., -1., 0., 2.]
    lines, stds, probs = rm.decode(raw)
    np.testing.assert_array_equal(lines, values)
    np.testing.assert_allclose(stds, np.exp(np.minimum(logs, 11.)))
    np.testing.assert_allclose(probs, 1 / (1 + np.exp([3., 1., 0., -2.])), rtol=2e-7)
    for bad in (raw[0], raw[:, :-1], raw.astype(float), np.full_like(raw, np.inf)):
      with self.assertRaises(ValueError):
        rm.decode(bad)

  def test_synchronous_inputs_state_replacement_and_reset(self):
    images = np.zeros((2, 6, 128, 256), np.uint8)
    images[1] = 247
    steps = iter([1, 2, 3, 4, 5, 6, 1])

    def run(names, inputs):
      step = next(steps)
      self.assertEqual(names, ["outputs", "next_state_img_q", "next_state_desire_q", "next_state_feat_q"])
      self.assertEqual(set(inputs), {"new_img", "desire", "traffic_convention", "action_t", *STATES})
      np.testing.assert_array_equal(inputs["new_img"], images, strict=True)
      np.testing.assert_array_equal(inputs["desire"], np.zeros(8, np.float32), strict=True)
      np.testing.assert_array_equal(inputs["traffic_convention"], np.array([[1., 0.]], np.float32), strict=True)
      np.testing.assert_array_equal(inputs["action_t"], np.array([[.395, .525]], np.float32), strict=True)
      for j, (key, spec) in enumerate(STATES.items()):
        value = inputs[key]
        self.assertEqual((value.shape, value.dtype), spec)
        self.assertTrue(np.all(value == (step - 1 + j if step > 1 else 0)))
      return response(step)

    session = Mock()
    session.run.side_effect = run
    for n, expected in ((6, [1, 6]), (1, [1])):
      self.assertEqual([lines[0, 0] for lines, _, _ in rm.infer(session, images, n)], expected)
    for bad, repeats in ((images[0], 1), (images.astype(float), 1), (images, 2)):
      with self.assertRaises(ValueError):
        list(rm.infer(session, bad, repeats))
    self.assertEqual(session.run.call_count, 7)

  def test_reject_bad_states_before_yield_and_nonfinite_intermediate_step(self):
    images = np.zeros((2, 6, 128, 256), np.uint8)
    session = Mock()
    for index, value in ((1, np.zeros((2, 5), np.uint8)), (2, np.zeros((132, 1, 8), float)), (3, np.full((128, 1, 512), np.nan, np.float32))):
      bad = response(1)
      bad[index] = value
      session.run.return_value = bad
      with self.assertRaises(ValueError):
        next(rm.infer(session, images, 1))
    middle = response(2)
    middle[0][0, -1] = np.nan
    session.run.side_effect = [response(1), middle]
    with self.assertRaises(ValueError):
      list(rm.infer(session, images, 6))

  def test_only_um_gets_ablations_and_neutral_chroma_black(self):
    rgb = np.zeros((8, 10, 3), np.uint8)
    yuv = tuple(np.full((8, 10), v, np.uint8) for v in (85, 63, 239))

    def predict(session, frames, repeats):
      yield frames, None, None
      if repeats == 6:
        yield frames, None, None

    with patch.object(rm, "planes", return_value=yuv) as planes, patch.object(rm, "infer", side_effect=predict):
      for prefix in ("um", "umm", "uu"):
        rows = rm.evaluate(None, prefix + "_000000", rgb, P2, np.eye(4))
        self.assertEqual([r[1] for r in rows], list(rm.MODES) if prefix == "um" else ["aligned", "repeat6"])
        if prefix == "um":
          planes.assert_called_with(rgb, full_range=True)
          views = {r[1]: r[3] for r in rows}
          for mode, blank in (("no_narrow", {0}), ("no_wide", {1}), ("black", {0, 1})):
            for j in (0, 1):
              expected = [16] * 4 + [128, 128] if j in blank else [85] * 4 + [63, 239]
              self.assertTrue(np.all(views[mode][j] == np.array(expected)[:, None, None]))
