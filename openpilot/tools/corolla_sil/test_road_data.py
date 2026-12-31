"""Synthetic KITTI Road archive and calibration checks. No dataset needed."""
from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image

from openpilot.tools.corolla_sil import road_data as data

CALIB = """P2: 700 0 620 45 0 700 180 -0.3 0 0 1 0.005
R0_rect: 0 -1 0 1 0 0 0 0 1
Tr_cam_to_road: 1 0 0 2 0 0 -1 -1.5 0 1 0 0.3
"""
KEYS = ("um_000000", "umm_000000", "uu_000000")


def png(pixels: list[tuple[int, int, int]]) -> bytes:
  buf = io.BytesIO()
  Image.fromarray(np.array([pixels], dtype=np.uint8)).save(buf, "PNG")
  return buf.getvalue()


@contextmanager
def archive(changes: dict[str, bytes] | None = None):
  black, red, blue, magenta = (0, 0, 0), (255, 0, 0), (0, 0, 255), (255, 0, 255)
  members = {"gt_image_2/um_lane_000000.png": png([red, magenta, black, magenta])}
  for kind in ("um", "umm", "uu"):
    members[f"image_2/{kind}_000000.png"] = png([(1, 2, 3), red, blue, magenta])
    members[f"calib/{kind}_000000.txt"] = CALIB.encode()
    members[f"gt_image_2/{kind}_road_000000.png"] = png([black, red, blue, magenta])
  with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "data_road.zip"
    with zipfile.ZipFile(path, "w") as z:
      # No testing image should be opened, even if it shares a basename with training.
      z.writestr("data_road/testing/image_2/um_000000.png", b"invalid")
      for name, content in reversed((members | (changes or {})).items()):
        z.writestr("data_road/training/" + name, content)
    with patch.object(data, "KEYS", KEYS), patch.object(data, "ROAD_SHA", hashlib.sha256(path.read_bytes()).hexdigest()):
      yield path


class TestRoadData(unittest.TestCase):
  def test_keys_and_pixels(self):
    self.assertEqual(len(set(data.KEYS)), 289)
    self.assertEqual([data.KEYS[i] for i in [0, 94, 95, 190, 191, 288]],
                     ["um_000000", "um_000094", "umm_000000", "umm_000095", "uu_000000", "uu_000097"])
    with archive() as path:
      samples = list(data.load(path))
    self.assertEqual(tuple(s.key for s in samples), KEYS)
    for s in samples:
      self.assertEqual(s.rgb.dtype, np.uint8)
      np.testing.assert_array_equal(s.rgb[0, 0], [1, 2, 3])
      self.assertEqual(s.road.dtype, np.int8)
      np.testing.assert_array_equal(s.road, [[-1, 0, -1, 1]])
      self.assertEqual(s.road_ignored_blue, 1)
      if s.key.startswith("um_"):
        self.assertIsNotNone(s.lane)
        assert s.lane is not None
        self.assertEqual(s.lane.dtype, np.int8)
        np.testing.assert_array_equal(s.lane, [[0, 1, -1, 1]])
      else:
        self.assertIsNone(s.lane)

  def test_transform_direction_and_order(self):
    with archive() as path:
      s = next(data.load(path))
    for matrix in (s.p2, s.cam_to_road, s.rect, s.rect_to_road):
      self.assertEqual(matrix.dtype, np.float64)
    np.testing.assert_array_equal(s.p2, [[700, 0, 620, 45], [0, 700, 180, -.3], [0, 0, 1, .005]])
    # Raw point [3, 4, 5] rectifies to [-4, 3, 5]. Transforming either to road must agree.
    point = [3, 4, 5, 1]
    np.testing.assert_array_equal(s.rect @ point, [-4, 3, 5, 1])
    np.testing.assert_allclose(s.cam_to_road @ point, [5, -6.5, 4.3, 1])
    np.testing.assert_allclose(s.rect_to_road @ [-4, 3, 5, 1], [5, -6.5, 4.3, 1])

  def test_independent_masks_and_duplicate_rgb(self):
    with archive({"image_2/uu_000000.png": png([(1, 2, 4)] * 4)}) as path:
      first, repeated, unique = data.audit(data.load(path))
    self.assertEqual([r["duplicate_of"] for r in (first, repeated, unique)], ["", KEYS[0], ""])
    self.assertEqual([first[k] for k in ("road_positive", "road_background", "road_ignore", "road_ignored_blue")], [1, 1, 2, 1])
    self.assertEqual([first[k] for k in ("lane_positive", "lane_background", "lane_ignore", "lane_ignored_blue")], [2, 1, 1, 0])
    self.assertEqual([first[k] for k in ("validity_mismatch", "lane_on_background", "lane_on_ignore")], [1, 1, 0])
    self.assertEqual(repeated["lane_positive"], "")

  def test_verify_before_parsing_and_reject_unknown_members(self):
    with archive() as path:
      path.write_bytes(b"invalid")
      with self.assertRaisesRegex(ValueError, "digest"):
        next(data.load(path))
    with archive({"../other.png": b"invalid"}) as path, self.assertRaisesRegex(ValueError, "member"):
      next(data.load(path))

  def test_incremental_decode_and_mask_errors(self):
    for pixels, error in (([(255, 0, 0)], "dimensions"), ([(255, 1, 0)] * 4, "colors"), ([(255, 0, 1)] * 4, "colors")):
      with self.subTest(error=error), archive({"gt_image_2/umm_road_000000.png": png(pixels)}) as path:
        samples = data.load(path)
        self.assertEqual(next(samples).key, KEYS[0])
        with self.assertRaisesRegex(ValueError, error):
          next(samples)

  def test_reject_bad_calibration(self):
    for bad in (CALIB + CALIB, CALIB.replace("700", "nan"), CALIB.replace("R0_rect", "R1_rect"),
                CALIB.replace("0 -1 0 1", "0 1 0 1"), CALIB.replace("1 0 0 2", "2 0 0 2")):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        data._calibration(bad)
