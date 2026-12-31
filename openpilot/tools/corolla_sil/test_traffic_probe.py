"""Analytic contact, causality, intervention and US-101 evidence checks. Requires no source tracks."""
from collections import Counter
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic, traffic_probe
from openpilot.tools.corolla_sil import traffic_probe_replay as replay
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read
from openpilot.tools.corolla_sil.traffic_probe import Trace, Tracks, feedback, overlap, predict


def actor(x, y, vx=0., vy=0., steps=1, uid=7):
  frame = np.arange(steps)
  t = frame*traffic_probe.DT
  return Tracks(frame, np.full(steps, uid), x+t*vx, y+t*vy, np.full(steps, vx), np.full(steps, vy),
                np.full(steps, 1.8), np.full(steps, 5.), np.full(steps, .1))


def combined(a, b):
  return Tracks(*(np.concatenate([getattr(a, k), getattr(b, k)]) for k in Tracks.__dataclass_fields__))


def requested(step):
  return tuple(i == step for i in range(16))


class TestProbe(unittest.TestCase):
  def test_tangent_and_two_roots_between_samples(self):
    path = Trace(np.zeros(2), np.array([.09, -.09]), np.array([-1.8, 0.]))
    # With 1.8 m combined half-width the two sample instants are clear.
    tangent = overlap(path, actor(1.80225, 0.))
    assert tangent is not None
    self.assertAlmostEqual(tangent.time, .05)
    hidden = overlap(path, actor(1.80144, 0.))
    assert hidden is not None
    self.assertAlmostEqual(hidden.time, .02)
    self.assertIsNone(overlap(path, actor(1.80226, 0.)))

  def test_overlap_requires_simultaneous_longitudinal_and_lateral_occupancy(self):
    path = predict(0., 0., 0., 1)
    self.assertIsNone(overlap(path, actor(1.78, 5.06, 1., -1.)))
    self.assertIsNone(overlap(path, actor(-1.78, 5.06, -1., -1.)))
    crossing = actor(-1.74, 5.06, -1., -1.)
    contact = overlap(path, combined(crossing, actor(1.74, 5.06, 1., -1., uid=5)))
    assert contact is not None
    self.assertAlmostEqual(contact.time, .06)
    self.assertEqual(contact.ids, (5, 7))
    self.assertIsNone(overlap(path, crossing, -.01))
    rear = overlap(path, actor(0., -traffic.LENGTH-.1, 0., 1.))
    assert rear is not None
    self.assertAlmostEqual(rear.time, .1)

  def test_first_hit_matches_boundary_roots(self):
    # Independent enumeration of both X and Y boundaries on randomized near-edge pairs.
    rng = np.random.default_rng(41)
    for _ in range(180):
      x = rng.choice([-1., 1.])*rng.uniform(1.5, 2.2)
      y = rng.choice([-1., 1.])*rng.uniform(4., 6.)
      vx, vy = rng.uniform(-4., 4.), rng.uniform(-14., 14.)
      acc = rng.uniform(-1.8, 1.8)
      path = Trace(np.array([0., .005*acc]), np.array([0., .1*acc]), np.array([acc, 0.]))
      boundaries = [0., .1, (5.-y)/vy, (-traffic.LENGTH-y)/vy]
      for side in (-1.8, 1.8):
        boundaries.extend(float(root.real) for root in np.roots([-.5*acc, vx, x-side]) if not root.imag)
      candidates = [t for t in boundaries if 0. <= t <= .1 and abs(x+vx*t-.5*acc*t*t) <= 1.8+1e-9
                    and -traffic.LENGTH-1e-9 <= y+vy*t <= 5.+1e-9]
      measured = overlap(path, actor(x, y, vx, vy))
      if not candidates:
        self.assertIsNone(measured)
      else:
        assert measured is not None
        self.assertAlmostEqual(measured.time, min(candidates))

  def test_late_indication_changes_acceleration_not_position(self):
    def unused(_):
      raise AssertionError("No observation required")
    alert = requested(9)
    direct = feedback(0., 0., 3.5, "commit", alert, unused)
    back = feedback(0., 0., 3.5, "return", alert, unused)
    self.assertEqual(back.switch, 9)
    np.testing.assert_array_equal(direct.x[:10], back.x[:10])
    np.testing.assert_array_equal(direct.vx[:10], back.vx[:10])
    self.assertGreater(back.x[10], back.x[9])
    self.assertLess(back.ax[9], direct.ax[9])
    self.assertLessEqual(np.max(np.abs(back.ax)), 1.8)
    self.assertTrue(traffic_probe.settled(back, 0.))
    self.assertTrue(traffic_probe.settled(direct, 3.5))
    self.assertIsNone(feedback(0., 0., 3.5, "checked", requested(15), unused).switch)

  def test_check_both_paths_with_current_velocity(self):
    target = actor(3.5, 0., steps=20)
    origin = actor(0., 8., vy=-2.5, steps=20, uid=8)
    alert = requested(2)
    self.assertEqual(feedback(0., 0., 3.5, "checked", alert, lambda _: target).switch, 2)
    self.assertIsNone(feedback(0., 0., 3.5, "checked", alert, lambda _: combined(origin, target)).switch)
    self.assertIsNone(feedback(0., 0., 3.5, "checked", alert, lambda _: actor(3.5, 15., steps=20)).switch)
    self.assertEqual(feedback(0., 0., 3.5, "clear", alert, lambda _: actor(3.5, 15., steps=20)).switch, 2)
    self.assertIsNone(feedback(0., 0., 3.5, "clear", alert, lambda _: combined(origin, target)).switch)
    self.assertTrue(traffic_probe.settled(feedback(0., 0., -3.5, "commit", alert, lambda _: target), -3.5))

  @staticmethod
  def track(uid, start, end, offset):
    t = np.arange(start, end+1)
    a = np.zeros((len(t), 18))
    a[:, 0], a[:, 1], a[:, 5] = uid, t, (200.+t+offset)/traffic.FT
    a[:, 8:10] = np.array([5., 1.8])/traffic.FT
    return a

  def test_delayed_forecast_uses_only_received_frames(self):
    data = np.vstack((self.track(1, 0, 60, 0.), self.track(2, 0, 60, 10.)))
    data[61:, 4] = np.arange(61)*.1/traffic.FT
    event = traffic.Event("steady", 30, 2, 3)
    args = (data, *replay.traffic_probe_launch.index(data), event, "burst", 3)
    before = replay.observed(*args)
    # At 0.8 s the latest delivered packet is 0.5 s. The nominal 0.0 s history was lost.
    data[(data[:, 1] > 15) | np.isin(data[:, 1], [10, 11, 12]), 4:6] += 100.
    data[:, 11:14] += 100.
    after = replay.observed(*args)
    np.testing.assert_allclose(before.x, 1.8+np.arange(20)*.1)
    np.testing.assert_array_equal(before.x, after.x)
    np.testing.assert_array_equal(before.y, after.y)
    np.testing.assert_array_equal(before.vy, after.vy)

  def test_missing_neighbor_endpoints_are_not_joined(self):
    data = np.vstack((self.track(1, 0, 60, 0.), self.track(2, 0, 15, 10.), self.track(3, 16, 60, -10.)))
    args = (data, *replay.traffic_probe_launch.index(data), traffic.Event("steady", 30, 2, 3))
    path = predict(0., 0., 0., 40)
    self.assertIsNone(overlap(path, replay.scoring(*args)[0]))
    data[76, 5] -= 10./traffic.FT
    hit = overlap(path, replay.scoring(*args)[0])
    assert hit is not None
    self.assertEqual((hit.time, hit.ids), (0., (2,)))

  def test_return_is_decided_from_current_state_and_past_packets(self):
    alerts = requested(11)
    target = actor(3.5, 0., steps=20)
    no_warning = feedback(0., 0., 3.5, "commit", alerts, lambda _: target, v0=1.3)
    moving = feedback(0., 0., 3.5, "checked", alerts, lambda _: target, v0=1.3)
    stopped = feedback(0., 0., 3.5, "return", alerts, lambda _: target)
    self.assertEqual(no_warning.vx[0], 1.3)
    self.assertAlmostEqual(no_warning.x[1], no_warning.x[0]+.1*no_warning.vx[0]+.005*no_warning.ax[0])
    self.assertGreater(no_warning.x[11], 1.75)
    self.assertLess(stopped.x[11], 1.75)
    np.testing.assert_array_equal(moving.x, no_warning.x)
    self.assertIsNone(moving.switch)
    self.assertEqual(stopped.switch, 11)


class TestProbeEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.launches = read("traffic_probe_launch")

  def test_launch_and_full_warning_masks(self):
    self.assertEqual([int(r["case"]) for r in self.launches], list(range(1, 483)))
    old = {(r["kind"], r["timing"]): r for r in read("traffic_release") if r["nudge_s"] == "0.5" and r["policy"] == "held"}
    for (kind, timing), ref in old.items():
      rows = [r for r in self.launches if r["kind"] == kind]
      self.assertEqual(len(rows), int(ref["cases"]))
      self.assertEqual(sum(r[timing] == "True" for r in rows), int(ref["requests"]))
      self.assertEqual(sum(bool(r[timing+"_late_s"]) for r in rows), int(ref["late"]))
      for r in rows:
        bits = int(r[timing+"_mask"], 16)
        self.assertLess(bits, 2**21)
        issued = r["eligible"] == "True" and not (bits & (1 << 5))
        self.assertEqual(str(issued), r[timing])
        expected = next((str(i/10.) for i in range(6, 21) if issued and bits & (1 << i)), "")
        self.assertEqual(r[timing+"_late_s"], expected)

  def test_support_and_paired_counterfactuals(self):
    for suffix in ("", "_velocity"):
      data = read("traffic_probe"+suffix)
      by_key = {(r["kind"], r["timing"], r["scope"], r["mode"]): r for r in data}
      self.assertEqual(len(by_key), len(data))
      for (kind, timing, scope, mode), row in by_key.items():
        n, hit = int(row["requests"]), int(row["contact"])
        self.assertEqual(n, hit+sum(int(row[k]) for k in ("target", "origin", "unfinished")))
        self.assertTrue(0 <= int(row["narrow"]) <= hit <= int(row["wide"]) <= n)
        self.assertTrue(0 <= int(row["switched"]) <= int(row["late"]) <= n)
        for other in ("commit", "stay"):
          ref = by_key[kind, timing, scope, other]
          self.assertEqual(ref["requests"], row["requests"])
          self.assertEqual(hit-int(ref["contact"]), int(row["added_vs_"+other])-int(row["avoided_vs_"+other]))
        if scope == "all":
          group = [r for (k, t, s, m), r in by_key.items() if (k, t, m) == (kind, timing, mode) and s != "all"]
          self.assertEqual(n, sum(r["kind"] == kind and r[timing] == "True" for r in self.launches))
          for field in row.keys()-{"kind", "scope", "timing", "mode"}:
            self.assertEqual(int(row[field]), sum(int(g[field]) for g in group))
      cases = read("traffic_probe"+suffix+"_cases")
      self.assertEqual(len(cases), len({(r["case"], r["timing"]) for r in cases}))
      for r in cases:
        launch = self.launches[int(r["case"])-1]
        self.assertEqual(launch[r["timing"]], "True")
        self.assertEqual(r["late_s"], launch[r["timing"]+"_late_s"])
        if r["sample_s"]:
          self.assertLessEqual(float(r["sample_s"]), float(r["late_s"]))
        for mode in traffic_probe.MODES:
          time = r[mode+"_hit_s"]
          self.assertEqual(bool(time), r[mode+"_end"] == "contact")
          self.assertEqual(bool(time), bool(r[mode+"_id"]))
          if time:
            self.assertTrue(.5 <= float(time) <= 4.5)
          if mode in ("return", "clear", "checked") and r[mode+"_s"]:
            self.assertGreaterEqual(float(r[mode+"_s"]), float(r["late_s"]))
            if time:
              self.assertLess(float(r[mode+"_s"]), float(time))
      for mode in traffic_probe.MODES:
        detail = Counter((r["kind"], r["timing"]) for r in cases if r[mode+"_hit_s"])
        totals = {(k, t): int(r["contact"]) for (k, t, s, m), r in by_key.items() if s == "all" and m == mode}
        self.assertEqual(detail, Counter(totals))

  def test_later_contact_witnesses(self):
    details = {(r["case"], r["timing"]): r for r in read("traffic_probe_cases")}
    audit = read("traffic_probe_witness")
    self.assertEqual(len(audit), 16)
    for r in audit:
      row = details[r["case"], r["timing"]]
      mode = r["mode"]
      self.assertEqual(row[mode+"_hit_s"], r["contact_s"])
      self.assertEqual(row[mode+"_id"], r["actor"])
      self.assertEqual(r["check_s"], row["late_s"] or "0.5")
      if r["contact_s"]:
        self.assertAlmostEqual(max(float(r["side_gap_m"]), float(r["long_gap_m"])), 0.)
        self.assertGreater(float(r["contact_s"]), float(r["check_s"]))
      for key in ("first_predicted_s", "actor_predicted_s"):
        if r[key]:
          self.assertTrue(0 <= float(r[key])-float(r["check_s"]) <= 2.+1e-5)
    picks = {(r["case"], r["mode"]): r for r in audit}
    self.assertEqual(picks["41", "commit"]["first_predicted_id"], "332")
    self.assertEqual(picks["41", "commit"]["actor"], "332")
    self.assertEqual(picks["212", "commit"]["first_predicted_id"], "1397")
    self.assertEqual(picks["212", "return"]["actor"], "1406")
    self.assertEqual(picks["212", "return"]["actor_observed"], "True")
    self.assertEqual(picks["212", "return"]["actor_predicted_s"], "")
    self.assertEqual(picks["201", "commit"]["class"], "3")

  def test_adverse_cases_and_initial_velocity(self):
    examples = {(r["case"], r["timing"]): r for r in read("traffic_probe_cases")}
    moving = {(r["case"], r["timing"]): r for r in read("traffic_probe_velocity_cases")}
    for case in (examples, moving):
      a = case["41", "delay"]
      self.assertEqual((a["late_s"], a["sample_s"], a["commit_id"]), ("0.8", "0.5", "332"))
      self.assertEqual((a["return_end"], a["checked_end"]), ("origin", "origin"))
      b = case["212", "burst"]
      self.assertEqual((b["commit_end"], b["return_id"], b["clear_id"], b["checked_id"]), ("target", "1406", "1406", "1406"))
      c = case["315", "fresh"]
      self.assertEqual((c["commit_end"], c["return_id"], c["checked_end"]), ("target", "2039", "target"))
    self.assertEqual(float(examples["128", "fresh"]["initial_vx_mps"]), 0.)
    self.assertNotEqual(float(moving["128", "fresh"]["initial_vx_mps"]), 0.)
    self.assertEqual(examples["128", "fresh"]["commit_id"], "3104")
    self.assertEqual(moving["128", "fresh"]["commit_end"], "target")

  def test_recorded_change_and_hypothetical_change_differ(self):
    for suffix, expected in (("", (5, 6)), ("_velocity", (2, 3))):
      rows = [r for r in read("traffic_probe"+suffix) if r["scope"] == "all"]
      self.assertEqual(len(rows), 30)
      for kind, contacts in (("change", expected), ("steady", (21, 3))):
        before, after = (sum(int(r["contact"]) for r in rows if r["mode"] == m and r["kind"] == kind) for m in ("commit", "clear"))
        self.assertEqual((before, after), contacts)
      primary = [r for r in rows if r["mode"] == "clear"]
      self.assertEqual(sum(int(r["added_vs_commit"]) for r in primary), 1)
      self.assertEqual(sum(int(r["avoided_vs_commit"]) for r in primary), 18)
      self.assertEqual(sum(int(r["requests"]) for r in primary), 841)
