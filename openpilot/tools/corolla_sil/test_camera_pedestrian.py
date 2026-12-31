"""Verify the delay intervention separately from scoring and preserve both directions of change."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian as cp
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def key(row):
  return tuple(row[k] for k in ("seq", "start", "end", "plant", "source"))


class TestCameraDelivery(unittest.TestCase):
  def test_delivery_never_uses_a_future_detection_or_extends_the_clip(self):
    depths = ((1., 3.), (), (4.,), (7.,), (8., 9.))
    for ref in (None, depths[::-1]):
      plan = Virtual(depths, False, reference=ref, stopped_hold=12)
      for d in cp.ADDED_FRAMES:
        changed = cp.delayed(plan, d)
        self.assertEqual(len(changed), len(plan))
        self.assertEqual(changed.stopped_hold, 12)
        self.assertEqual(changed.hold, 3)
        self.assertFalse(changed.combine)
        for i, current in enumerate(changed.depths):
          self.assertEqual(current, () if i < d else depths[i-d])
          if ref is not None:
            assert changed.reference is not None
            self.assertEqual(changed.reference[i], () if i < d else ref[i-d])
          else:
            self.assertIsNone(changed.reference)
    for d in (-1, len(depths), True):
      with self.assertRaises(ValueError):
        cp.shift(depths, d)

  def test_no_invalid_can_from_first_engagement(self):
    enabled = np.array([0, 0, 1, 1, 0])
    self.assertEqual(cp.startup(np.array([0, 1, 1, 1, 1]), enabled),
                     {"can_invalid_ticks": 1, "last_invalid_tick": 0, "first_enabled_tick": 2})
    self.assertIsNone(cp.startup(np.ones(5), enabled)["last_invalid_tick"])
    for i in (2, 3, 4):
      valid = np.ones(5)
      valid[i] = 0
      with self.assertRaises(RuntimeError):
        cp.startup(valid, enabled)
    for bad in (np.array([0]), np.zeros(5), np.full(5, np.nan), np.full(5, -1)):
      with self.assertRaises(ValueError):
        cp.startup(np.ones(5), bad)

  def test_all_zero_delay_arms_equal_the_previous_replays(self):
    rows = read("camera_pedestrian")
    self.assertEqual([int(r["run"]) for r in rows], list(range(192)))
    known = {}
    for src in ("public", "square", "faster", "controls"):
      for r in read("restart_" + src):
        self.assertNotIn(key(r), known)
        known[key(r)] = r, "control" if src == "controls" else "approach"
    self.assertEqual(len(known), 64)
    for i in range(0, len(rows), 3):
      base, group = known.pop(key(rows[i]))
      for j, d in enumerate(cp.ADDED_FRAMES):
        row = rows[i+j]
        self.assertEqual(row["method"], f"{group}_plus_{d}")
        self.assertEqual(key(row), key(base))
        for column in ("initial_kph", "set_kph", "hold"):
          self.assertEqual(row[column], base[column])
        self.assertEqual(row["contact_ids"], row["contact_id"])
        self.assertEqual(bool(row["contact_id"]), row["contact"] == "True")
        self.assertEqual(bool(row["impact_kph"]), row["contact"] == "True")
        check = {"can_invalid_ticks": "1", "last_invalid_tick": "0", "first_enabled_tick": "51"}
        self.assertEqual({k: row[k] for k in check}, check)
        if d == 0:
          self.assertEqual(row, {**base, "method": row["method"], "run": row["run"], **check})
    self.assertFalse(known)

  def test_paired_contacts_and_false_brake_proxies(self):
    rows = read("camera_pedestrian")
    counts = ((20, 19, 16, 4), (21, 21, 19, 6), (18, 17, 23, 6))
    for d, expected in zip(cp.ADDED_FRAMES, counts, strict=True):
      approaches = [r for r in rows if r["method"] == f"approach_plus_{d}" and r["source"] != "labels"]
      control = [r for r in rows if r["method"] == f"control_plus_{d}"]
      self.assertEqual(len(approaches), 36)
      self.assertEqual(len(control), 16)
      self.assertTrue(all(r["contact"] == r["terminal_stop"] == "False" for r in control))
      self.assertEqual((sum(bool(r["contact_id"]) for r in approaches), sum(float(r["impact_kph"] or 0.) > 0. for r in approaches),
                        sum(r["gps_contact"] == "True" for r in approaches), sum(float(r["peak_decel"]) >= 2. for r in control)), expected)
    for j, totals in ((1, (2, 1, 3, 13, 3)), (2, (2, 4, 4, 10, 2))):
      changes: Counter = Counter()
      for a, b in zip(rows[::3], rows[j::3], strict=True):
        if a["source"] == "labels" or a["method"].startswith("control"):
          continue
        if not b["contact_id"]:
          changes["lost"] += int(bool(a["contact_id"]))
        elif not a["contact_id"]:
          changes["new"] += 1
        elif a["contact_id"] != b["contact_id"]:
          changes["different"] += 1
        else:
          self.assertNotEqual(float(a["impact_kph"]), float(b["impact_kph"]))
          changes["higher" if float(a["impact_kph"]) < float(b["impact_kph"]) else "lower"] += 1
      self.assertEqual(tuple(changes[k] for k in ("new", "lost", "different", "higher", "lower")), totals)

  def test_more_delay_can_change_first_contact_identity_and_gps_conclusion(self):
    rows = read("camera_pedestrian")
    subset = [r for r in rows if r["seq"] == "15" and r["start"] == "30"]
    slow = [r for r in subset if r["source"] == "regionlets" and r["plant"] == "slow"]
    self.assertEqual([(r["contact"], r["gps_contact"]) for r in slow], [("False", "True"), ("True", "False"), ("False", "True")])
    self.assertEqual((slow[1]["contact_type"], slow[1]["impact_kph"]), ("front", "21.2437"))
    direct = [r for r in subset if r["source"] == "labels" and r["plant"] == "nominal"]
    self.assertEqual([r["contact_id"] for r in direct], ["8"] * 3)
    self.assertEqual([float(r["impact_kph"]) for r in direct], [2.25493, 4.70769, 6.94425])
    region = [r for r in subset if r["source"] == "regionlets" and r["plant"] == "nominal"]
    self.assertEqual([r["contact_id"] for r in region], ["8", "8", "7"])
