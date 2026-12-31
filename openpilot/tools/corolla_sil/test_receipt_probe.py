"""Checks for timing attribution and the offline counterfactual contact tables."""
from collections import Counter
from itertools import pairwise
import unittest

import numpy as np

from openpilot.tools.corolla_sil import receipt_probe as probe
from openpilot.tools.corolla_sil.moving_trace import Box, Tick
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestTiming(unittest.TestCase):
  def test_stage_chain_after_delayed_delivery_and_held_selection(self):
    gt = np.zeros((2, 9))
    gt[:, :2] = [[4, 0], [1, 0]]
    reports: list[list[Box]] = [[] for _ in range(12)]
    reports[8].append(Box(8, 0, 38., None))
    stream = probe.Captures({0: 3}, reports)
    candidate = tuple(reports[8])
    other = Box(2, -1, 20., None)
    tags = [Tick((), (), None)] * 23
    tags[4] = Tick((other,), (other,), None)
    tags[20] = Tick(candidate, candidate, None)
    self.assertEqual(probe.stages(gt, 0, stream, 3, tags, 51),
                     {"enabled": 51, "any": 20, "label": 10, "capture": 30, "receipt": 80, "swept": 80, "candidate": 100, "chosen": 100})
    stream.first.clear()
    with self.assertRaises(ValueError):
      probe.stages(gt, 0, stream, 3, tags, 51)

  def test_missing_and_late_events_have_different_clocks(self):
    gt = np.zeros((1, 9))
    stream = probe.Captures({0: 8}, [[] for _ in range(10)])
    tags = [Tick((), (), None)] * 19
    info = probe.stages(gt, 0, stream, 3, tags, 51)
    self.assertEqual(info["label"], 0)
    self.assertEqual(info["receipt"], 130)
    self.assertIsNone(info["swept"])
    self.assertIsNone(info["chosen"])
    self.assertIsNone(probe.stages(gt, None, stream, 3, tags, 51)["label"])

  def test_grid_starts_at_engagement_and_ends_at_contact(self):
    self.assertEqual(probe.grid(51, .509), [])
    self.assertEqual(probe.grid(51, .51), [51])
    self.assertEqual(probe.grid(51, .799), [51, 60, 70])
    self.assertEqual(probe.grid(60, .8), [60, 70, 80])

  def test_cancel_launch_even_if_positive_requests_are_still_queued(self):
    from openpilot.tools.corolla_sil.plant import ACCEL_MIN
    from openpilot.tools.corolla_sil.test_earliest_brake import trajectory

    for plant, hold in (("nominal", 75), ("slow", 100)):
      requests = np.ones(150)
      original = trajectory(plant, 0., requests)
      self.assertGreater(original.cols["x"][-1], 0.)
      tick = hold - 2
      self.assertEqual(original.cols["v_true"][tick], 0.)
      front, fixed, launch = probe.response(original, plant, tick)
      requests[tick:] = ACCEL_MIN
      actual = trajectory(plant, 0., requests)
      self.assertTrue(launch)
      self.assertEqual(fixed, tick)
      np.testing.assert_array_equal(front, actual.cols["x"] + probe.BUMPER)
      np.testing.assert_array_equal(front, np.full(151, probe.BUMPER))

  def test_reconstruct_original_queue_and_reject_a_wrong_curve(self):
    from openpilot.tools.corolla_sil.test_earliest_brake import trajectory

    requests = np.zeros(200)
    requests[53:91] = -.4
    original = trajectory("slow", 9., requests)
    original.cols["permit_braking"] = np.ones(201)
    original.cols["pcm_cmd"] = np.append(requests, 0.)
    fronts = {j: probe.response(original, "slow", j)[0] for j in (51, 70, 104, 199)}
    probe.audit_motion(original, "slow", fronts)
    fronts[70][88] += .01
    with self.assertRaisesRegex(ValueError, "Response mismatch"):
      probe.audit_motion(original, "slow", fronts)
    original.cols["pcm_cmd"][55] = .5
    with self.assertRaisesRegex(ValueError, "Original motion mismatch"):
      probe.audit_motion(original, "slow", {51: fronts[51]})


STAGES = ("enabled", "any", "label", "capture", "receipt", "swept", "candidate", "chosen")


class TestTable(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("receipt_probe")
    cls.original = [r for r in read("moving_recheck") if r["source"] != "labels" and r["method"].startswith("approach")]
    cls.primary = cls.rows[::2]
    cls.gps = cls.rows[1::2]

  def test_baseline_identity(self):
    self.assertEqual(len(self.rows), 216)
    for p, g, previous in zip(self.primary, self.gps, self.original, strict=True):
      for row, pose, prefix in ((p, "integrated", ""), (g, "gps", "gps_")):
        self.assertEqual(row["pose"], pose)
        for k in ("run", "source", "method", "seq", "start", "end", "plant"):
          self.assertEqual(row[k], previous[k])
        self.assertEqual(row["contact_s"], previous[prefix+"contact_s"])
        self.assertEqual(row["any_s"], previous["wait_s"])
        self.assertEqual(row["enabled_s"], str(int(previous["first_enabled_tick"])/100.))
      self.assertEqual(p["person"], previous["contact_id"])
      self.assertEqual(p["kind"], previous["contact_type"])
      self.assertEqual(p["curves"], g["curves"])
      self.assertEqual(p["canceled_launch_s"], g["canceled_launch_s"])

  def test_clock_and_outcome(self):
    for r in self.rows:
      end = float(r["contact_s"]) if r["contact_s"] else (int(r["end"]) - int(r["start"]))/10.
      prior = -1.
      for k in STAGES:
        raw, start, hit, outcome = (r[k + "_" + f] for f in ("s", "start_s", "contact_s", "outcome"))
        if k not in ("enabled", "any"):
          current = float(raw or "inf")
          self.assertGreaterEqual(current, prior)
          prior = current
        self.assertEqual(bool(raw), bool(outcome))
        self.assertEqual(bool(start), outcome in ("0", "S", "D", "B"))
        self.assertEqual(bool(hit), outcome in ("S", "D", "B"))
        self.assertEqual(bool(hit), bool(r[k+"_ids"]) and bool(r[k+"_kind"]))
        if raw and not start:
          self.assertEqual(outcome, "late")
          self.assertGreater(float(raw), end)
        if start:
          self.assertEqual(float(start), max(float(raw), .51))
          self.assertLessEqual(float(start), end)
        if hit:
          self.assertGreaterEqual(float(hit), float(start))
          self.assertEqual(r["person"] in r[k+"_ids"].split("+"), outcome == "S")

  def test_grid_independent_of_later_contact_clock(self):
    for row in self.rows:
      mask = row["grid"]
      self.assertEqual(bool(mask), bool(row["contact_s"]))
      if not mask:
        self.assertFalse(row["last_clear_s"])
        continue
      times = [.51] + [i/10 for i in range(6, 1 + int(float(row["contact_s"]) * 10))]
      self.assertEqual(len(mask), len(times))
      self.assertEqual(mask[0], row["enabled_outcome"])
      self.assertLessEqual(set(mask), set("0SDB"))
      clears = [s for s, bit in zip(times, mask, strict=True) if bit == "0"]
      self.assertEqual(row["last_clear_s"], str(max(clears)) if clears else "")
      self.assertEqual(row["reopened"], str(any(a != "0" and b == "0" for a, b in pairwise(mask))))
      for k in STAGES:
        if row[k+"_start_s"] and float(row[k+"_start_s"]) in times:
          self.assertEqual(row[k+"_outcome"], mask[times.index(float(row[k+"_start_s"]))])

  def test_timing_transitions_and_new_contacts(self):
    for rows, totals in ((self.primary, [57, 40, 56, 44, 38, 22, 22, 22]), (self.gps, [59, 44, 56, 44, 43, 27, 27, 27])):
      hits = [r for r in rows if r["person"]]
      self.assertEqual([sum(r[k+"_outcome"] == "0" for r in hits) for k in STAGES], totals)
      self.assertEqual(sum(r["receipt_outcome"] == "0" and r["swept_outcome"] == "S" for r in hits), 16)
      self.assertEqual([r["run"] for r in hits if r["chosen_outcome"] == "late"], ["98"])
    self.assertEqual([r["run"] for r in self.primary if not r["person"] and r["any_outcome"] == "D"], ["86", "88", "89", "119"])
    self.assertEqual(sum(bool(r["any_ids"]) and not r["person"] for r in self.gps), 0)
    self.assertEqual(sum(int(r["curves"]) for r in self.primary), 2764)
    self.assertEqual({r["run"]: r["canceled_launch_s"] for r in self.primary if r["canceled_launch_s"]}, {"138": "10.5", "141": "10.7+10.8"})

  def test_nonmonotone_sweep_and_counterexamples(self):
    self.assertEqual(Counter("".join(r["grid"] for r in self.primary)), {"0": 1025, "S": 1132, "D": 94, "B": 28})
    self.assertEqual(Counter("".join(r["grid"] for r in self.gps)), {"0": 924, "S": 1163, "D": 55, "B": 86})
    self.assertEqual([int(r["run"]) for r in self.primary if r["reopened"] == "True"], list(range(78, 84)))
    self.assertEqual([int(r["run"]) for r in self.gps if r["reopened"] == "True"], list(range(75, 78)))
    sample = next(r for r in self.primary if r["run"] == "78")
    self.assertEqual(sample["grid"], "0"*10 + "D"*9 + "0"*2 + "S"*8)
    self.assertEqual((sample["capture_s"], sample["receipt_s"], sample["receipt_ids"]), ("2.4", "2.6", "5"))
