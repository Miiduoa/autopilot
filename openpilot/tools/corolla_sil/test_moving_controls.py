"""Selection is retrospective. A missing frame or nearby label disqualifies the whole interval."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil.kitti_band import Band
from openpilot.tools.corolla_sil.kitti_motion import Motion
from openpilot.tools.corolla_sil.moving_controls import LENGTH, select


def setup(n=LENGTH):
  poses = np.repeat(np.eye(4)[None, :, :], n, axis=0)
  motion = Motion(poses.copy(), poses, np.ones(n), np.ones(n), np.ones(n))
  centers = np.zeros((n, 3), bool)
  band = Band(centers, centers.copy(), np.zeros(n, bool), np.zeros(n, bool), np.ones(n, bool), np.zeros(n, bool), centers.copy())
  return motion, band, np.zeros(n, bool), np.zeros(n, bool)


class TestControlSelection(unittest.TestCase):
  def test_needs_a_warning_in_search_subinterval(self):
    m, b, c, e = setup()
    c[[7, 51]] = True
    self.assertEqual(select(m, b, c, e), {"eligible": 1, "cross_frames": 0, "either_frames": 0, "start": None})
    c[[8, 50]] = True
    self.assertEqual(select(m, b, c, e)["cross_frames"], 2)

  def test_first_tie_and_secondary_count(self):
    m, b, c, e = setup(LENGTH + 1)
    c[[8, 51]] = True
    self.assertEqual(select(m, b, c, e)["start"], 0)
    e[51] = True
    self.assertEqual(select(m, b, c, e)["start"], 1)

  def test_entire_segment_exclusions(self):
    for reason in ("missing", "person", "near", "other", "edge", "position", "lateral", "angle", "speed"):
      m, b, c, e = setup()
      c[8] = True
      if reason == "missing":
        b.annotated[-1] = False
      elif reason == "person":
        b.center[-1, 0] = True
      elif reason == "near":
        b.expanded_z[4] = True
      elif reason == "other":
        b.center[2, 1] = True
      elif reason == "edge":
        b.extent[0, 2] = True
      elif reason == "position":
        m.posacc[60] = 1.01
      elif reason == "lateral":
        m.integrated[30, 0, 3] = 2.01
      elif reason == "angle":
        m.integrated[60, :3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
      else:
        m.speed[0] = .49
      self.assertEqual(select(m, b, c, e)["eligible"], 0, reason)

  def test_malformed_or_short_clips(self):
    m, b, c, e = setup(30)
    self.assertEqual(select(m, b, c, e)["eligible"], 0)
    with self.assertRaises(ValueError):
      select(m, b, c, e[:-1])
    with self.assertRaises(ValueError):
      select(m, b, c.astype(int), e)
