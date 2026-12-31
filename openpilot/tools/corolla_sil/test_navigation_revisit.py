"""Paired arrival regressions on discontinuities, ambiguous roads and unseen windows."""
from collections import Counter
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, navigation_arrival as arrival, navigation_gap as gap, navigation_revisit as revisit
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestRevisit(unittest.TestCase):
  def setUp(self):
    guard = self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("Network access")))
    self.addCleanup(guard.assert_not_called)

  def test_reconnect_requires_straight_motion_and_inner_chord(self):
    def check(b=.0, before=1., elapsed=1., angle=0., speed=5., after=5.):
      q = np.array([-2., b])
      v = np.array([np.cos(angle), np.sin(angle)]) * after
      coords = np.array([q - [before * speed, 0.], q, q + elapsed * v]) / arrival.nav.SCALE
      return revisit.supported(*coords, np.zeros(2), before, elapsed)

    self.assertTrue(check(b=2.999, before=.5, elapsed=2.))
    self.assertTrue(check(angle=np.deg2rad(9.9)))
    self.assertFalse(check(angle=np.deg2rad(10.1)))
    self.assertFalse(check(b=3.001))
    self.assertFalse(check(before=1.51))
    self.assertFalse(check(elapsed=2.01))
    self.assertFalse(check(after=7.01))
    self.assertFalse(check(speed=1.99, after=2.))
    self.assertFalse(check(after=1.99, speed=2.))
    self.assertFalse(check(after=-5.))

  def test_acceleration_after_gap_without_backdating(self):
    t = np.arange(71) / 10. - 2.5
    path = np.zeros((71, 3))
    path[:, 0] = (14. * t + t**2 / 2.) / arrival.nav.SCALE
    goal = np.zeros(2)
    for mode in ("skip", "stale", "jump", "switch_jump"):
      data = list(arrival.observations(path, mode))
      before = revisit.run([r for r in data if r.time <= 3], goal, "revisit")
      self.assertIsNone(before["visit_s"])
      prefix = revisit.run([r for r in data if r.time <= 4], goal, "revisit")
      self.assertEqual((prefix["visit_s"], prefix["removed_s"]), (4, None))
      baseline, restored = revisit.paired(data, goal, path)
      self.assertTrue(baseline["missed_removal"])
      self.assertEqual((restored["arrival_ref_s"], restored["visit_s"], restored["removed_s"]), (3, 4, 5))
      self.assertFalse(restored["missed_removal"] or restored["early_removal"])

  def test_no_cross_route_interpolation(self):
    sm = arrival._Receiver()
    params = gap._Params(NavDestination={"longitude": 0., "latitude": 0.})
    with patch.object(arrival.navd, "os", environ={"MAPBOX_TOKEN": "offline"}):
      engine = revisit.Revisit(sm, None, params)
    latest = arrival.Observation(3, 3, gap.INTERNAL, (7. / arrival.nav.SCALE, 0.), 90.)
    sm.consume(latest)
    engine.last_position = latest.location
    engine.nav_destination = (0., 0.)
    engine.route = []
    engine.accepted_fixes = [(101., (-21. / arrival.nav.SCALE, 0.), []), (102., (-7. / arrival.nav.SCALE, 0.), engine.route)]
    self.assertEqual(engine.observe(gap.INTERNAL), (True, False))
    self.assertIsNone(engine.previous_fix)

  def test_aliases_give_identical_reports_and_opposite_labels(self):
    probes = {name: (reports, track) for name, reports, track in revisit.stresses()}
    for one, two in (("edge_straight", "edge_bend"), ("step_center", "step_parallel")):
      data, path = probes[one]
      identical, other = probes[two]
      self.assertEqual(data, identical)
      for arm in revisit.ARMS:
        result = revisit.run(data, np.zeros(2), arm)
        good = arrival.grade(path, np.zeros(2), result)
        bad = arrival.grade(other, np.zeros(2), result)
        self.assertLess(good["min_m"], 5.)
        self.assertGreater(bad["min_m"], 5.)
        self.assertNotEqual(good["missed_removal"], bad["early_removal"])
    self.assertEqual(revisit.run(probes["step_parallel"][0], np.zeros(2), "revisit")["removed_s"], 5)
    self.assertIsNone(revisit.run(probes["edge_straight"][0], np.zeros(2), "revisit")["removed_s"])

  def test_delayed_fix_outside_departure_radius(self):
    data, path = next((obs, gt) for name, obs, gt in revisit.stresses() if name == "past_gate")
    for result in revisit.paired(data, np.zeros(2), path):
      self.assertEqual((result["visit_s"], result["removed_s"]), (None, None))
      self.assertTrue(result["missed_visit"] and result["missed_removal"])

  def test_existing_gap_fixtures_and_hidden_parallel_paths(self):
    cases = list(revisit.synthetic())
    self.assertEqual(len(cases), 2 * len(gap.SCENARIOS))
    for (_, _, center), (_, _, parallel) in zip(cases[::2], cases[1::2], strict=True):
      for a, b in zip(center, parallel, strict=True):
        self.assertEqual((a["visit_s"], a["removed_s"]), (b["visit_s"], b["removed_s"]))
        self.assertIsNone(b["departure_ref_s"])
    self.assertIs(gap.ContinuousArrival, arrival.MotionCheck.__bases__[0])
    self.assertIs(arrival.ConsistencyCheck, revisit.ARMS["consistent"])

  def test_validation_windows_use_disjoint_samples(self):
    totals = Counter()
    for n, *_ in kitti_labels._EXPECTED:
      used = set()
      for suite, windows in (("previous", arrival.starts(n)), ("middle", revisit.middle_starts(n))):
        for start in windows:
          span = set(range(start, start + arrival.LENGTH))
          self.assertLess(max(span), n)
          self.assertTrue(used.isdisjoint(span))
          used.update(span)
          totals[suite] += 1
    self.assertEqual(totals, {"previous": 40, "middle": 64})


class TestRevisitEvidence(unittest.TestCase):
  def test_design_and_paired_failures(self):
    rows = read("navigation_revisit")
    pairs = {(r["suite"], r["mode"], r["arm"]): Counter({k: int(v) for k, v in r.items() if k not in ("suite", "mode", "arm")}) for r in rows}
    self.assertEqual(len(rows), len(pairs))
    supplied = list(product(("previous", "middle"), arrival.MODES))
    supplied += [("gap", "center"), ("gap", "parallel")] + [("stress", name) for name, *_ in revisit.stresses()]
    self.assertEqual(set(pairs), {(suite, mode, arm) for suite, mode in supplied for arm in revisit.ARMS})
    for suite, mode in supplied:
      base = pairs[suite, mode, "consistent"]
      row = pairs[suite, mode, "revisit"]
      self.assertEqual(row["cases"], {"previous": 120, "middle": 192, "gap": 16, "stress": 1}[suite])
      for field in ("expected_visit", "expected_removal", "cases"):
        self.assertEqual(base[field], row[field])
      for event in ("early_removal", "missed_removal"):
        self.assertEqual(base[event] - row["fixed_" + event] + row["new_" + event], row[event])
      self.assertLessEqual(row["invalid"], row["updates"])
      self.assertLessEqual(row["missed_removal"] + row["late_removal"], row["expected_removal"])
      self.assertLessEqual(row["missed_visit"] + row["late_visit"], row["expected_visit"])
    for suite, expected, early, old, improved in (("previous", 140, 21, 44, 20), ("middle", 259, 39, 81, 42)):
      before, after = (sum((pairs[suite, mode, arm] for mode in arrival.MODES), Counter()) for arm in revisit.ARMS)
      self.assertEqual((before["expected_removal"], before["early_removal"], before["missed_removal"]), (expected, early, old))
      self.assertEqual((after["early_removal"], after["missed_removal"], after["fixed_missed_removal"]), (early, improved, old - improved))
      self.assertEqual(after["new_early_removal"] + after["new_missed_removal"], 0)
      self.assertEqual(pairs[suite, "bias", "revisit"]["early_removal"], early)
      self.assertEqual(pairs[suite, "clean", "revisit"]["missed_removal"], 0)

  def test_saved_prior_counts_and_counterexamples(self):
    historical = [r for r in read("navigation_arrival") if r["arm"] == "consistent"]
    rows = read("navigation_revisit")
    for row in rows:
      if row["suite"] == "previous" and row["arm"] == "consistent":
        batch = [r for r in historical if r["mode"] == row["mode"]]
        for field in ("early_visit", "missed_visit", "early_removal", "missed_removal"):
          self.assertEqual(sum(r[field] == "True" for r in batch), int(row[field]))
        for field in ("updates", "invalid"):
          self.assertEqual(sum(int(r[field]) for r in batch), int(row[field]))
    synthetic = list(revisit.synthetic())
    synthetic.extend(("stress", name, revisit.paired(reports, np.zeros(2), path)) for name, reports, path in revisit.stresses())
    saved = [r for r in rows if r["suite"] in ("gap", "stress")]
    self.assertEqual(saved, [{k: str(v) for k, v in r.items()} for r in revisit.summarize(synthetic)])
