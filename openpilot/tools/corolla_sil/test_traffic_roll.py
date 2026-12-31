"""US-101 rolling diagnostics, tested with synthetic packets and published derived counts."""
from collections import Counter
from itertools import pairwise
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic, traffic_delay, traffic_probe_launch, traffic_roll_choices, traffic_roll_tail, traffic_roll_witness
from openpilot.tools.corolla_sil import traffic_probe as probe
from openpilot.tools.corolla_sil import traffic_roll as roll
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def indication(*times):
  return tuple(t in times for t in range(45))


def conflict(j, goal):
  return probe.Hit(.1, (1,)) if goal == 0. and j % 2 == 0 else None


class TestRoll(unittest.TestCase):
  def test_delay_and_missing_history_across_extension(self):
    for timing in traffic_delay.TIMING:
      for tick in range(45):
        sample = roll.clock(tick, timing)
        if tick <= 20:
          self.assertEqual(sample, traffic_delay.clock(tick, timing))
        if tick > 20:
          self.assertEqual(sample.latest, tick-(0 if timing == "fresh" else 3))
          self.assertEqual(sample.latest-sample.older, 5)
        if timing == "burst":
          self.assertTrue({0, 1, 2}.isdisjoint({sample.latest, sample.recent, sample.older}))
    with self.assertRaises(ValueError):
      roll.clock(45, "fresh")

  def test_extended_packet_ignores_future_positions_lane_labels_and_speed(self):
    data = np.zeros((122, 18))
    t = np.tile(np.arange(61), 2)
    data[:, 0] = np.repeat([1., 2.], 61)
    data[:, 1] = t
    data[:, 5] = (200.+t)/traffic.FT
    data[:, 8:10] = [14., 6.]
    data[:, 13] = 2.
    data[61:, 4] = (4.+np.arange(61)*.1)/traffic.FT
    data[61:, 13] = 3.
    args = (data, *traffic_probe_launch.index(data), traffic.Event("steady", 30, 2, 3), "burst")
    before = roll.packet(*args, 19, 40)
    prefix = roll.warnings(*args)[:25]
    # At 2.4 s, capture 2.1 s relative to the blinker at source frame 10.
    data[t > 31, 4:6] += 100.
    data[t > 31, 13] = 6.
    data[:, 11:13] = 99.
    after = roll.packet(*args, 19, 40)
    np.testing.assert_allclose(before.x, 7.4+np.arange(40)*.1)
    np.testing.assert_array_equal(before.x, after.x)
    np.testing.assert_array_equal(before.y, after.y)
    self.assertEqual(prefix, roll.warnings(*args)[:25])

  def test_extension_does_not_decide_earlier(self):
    warning = indication(21)
    prior, extended = [roll.roll(-.9, 0., 0., 3.5, "fresh", warning, lambda *_: None, roll.MODES[name])
                       for name in ("baseline", "extended")]
    self.assertEqual(prior.changes, ())
    self.assertEqual(extended.changes, (16,))
    np.testing.assert_array_equal(prior.path.x[:17], extended.path.x[:17])
    np.testing.assert_array_equal(prior.path.vx[:17], extended.path.vx[:17])
    np.testing.assert_array_equal(prior.path.ax[:16], extended.path.ax[:16])

  def test_conflicting_snapshots_and_switch_cap(self):
    def alternating(j, x, v, goal, horizon):
      return conflict(j, goal)
    warning = indication(*range(6, 45))
    args = (0., 0., 0., 3.5, "delay", warning, alternating)
    repeated = roll.roll(*args, roll.MODES["repeat"])
    self.assertEqual(repeated.changes[:5], (1, 2, 3, 4, 5))
    self.assertEqual(roll.roll(*args, roll.MODES["cap"]).changes, (1, 2))
    self.assertEqual(roll.roll(*args, roll.MODES["confirm"]).changes, (1,))
    self.assertEqual(roll.roll(*args, roll.MODES["quiet"]).changes, (1,))

  def test_confirmation_and_held_warning_are_distinct(self):
    def risk(j, x, v, goal, horizon):
      return probe.Hit(.2, (2,)) if goal == 0. and j >= 2 else None
    args = (0., 0., 0., 3.5, "fresh", indication(6, 7, 8), risk)
    self.assertEqual(roll.roll(*args, roll.MODES["confirm"]).changes, (1, 3))
    self.assertEqual(roll.roll(*args, roll.MODES["quiet"]).changes, (1, 5))

  def test_post_contact_cutoff_and_segment_velocity(self):
    trace = probe.Trace(np.zeros(4), np.array([.2, -.2, .2, -.2]), np.array([-4., 4., -4., 0.]))
    motion = roll.Motion(trace, (1, 2, 3))
    self.assertEqual(roll.before_contact(motion, probe.Hit(.2, (1,))), (1,))
    self.assertEqual(roll.reversals(trace, None), 3)
    self.assertEqual(roll.reversals(trace, probe.Hit(.16, (1,))), 1)
    self.assertEqual(roll.reversals(trace, probe.Hit(.19, (1,))), 2)

  def test_fixed_reentry_never_rewrites_the_prefix(self):
    trace = probe.predict(.5, .7, 0., 40)
    after = traffic_roll_witness.resume(trace, 12, 3.5)
    np.testing.assert_array_equal(after.x[:13], trace.x[:13])
    np.testing.assert_array_equal(after.vx[:13], trace.vx[:13])
    np.testing.assert_array_equal(after.ax[:12], trace.ax[:12])
    self.assertLess(trace.x[13], after.x[13])

  def test_frozen_goal_keeps_entire_scored_prefix(self):
    path = traffic_roll_tail.path(.5, .5, 0., 3.5, (1, 15))
    before = probe.predict(.5, .5, 3.5, 40)
    midway = traffic_roll_witness.resume(before, 1, 0.)
    restored = traffic_roll_witness.resume(midway, 15, 3.5)
    np.testing.assert_array_equal(path.x[:41], restored.x)
    np.testing.assert_array_equal(path.vx[:41], restored.vx)
    np.testing.assert_array_equal(path.ax[:40], restored.ax[:40])
    np.testing.assert_array_equal(path.x[40:], probe.predict(path.x[40], path.vx[40], 3.5, 20).x)
    with self.assertRaises(ValueError):
      traffic_roll_tail.path(.5, .5, 0., 3.5, (1, 40))


class TestRollEvidence(unittest.TestCase):
  def test_grid_and_prior_identical_baseline(self):
    summary = read("traffic_roll")
    grid = {(r["kind"], r["timing"], r["initial"], r["mode"]): r for r in summary}
    self.assertEqual(len(summary), 108)
    self.assertEqual(len(grid), len(summary))
    for initial, suffix in (("zero", ""), ("estimated", "_velocity")):
      requests = Counter()
      for row in read("traffic_probe"+suffix):
        if row["scope"] != "all" or row["mode"] != "clear":
          continue
        key = row["kind"], row["timing"], initial
        requests[row["kind"]] += int(row["requests"])
        for mode in roll.MODES:
          r = grid[(*key, mode)]
          self.assertEqual(sum(int(r[k]) for k in ("target", "origin", "unfinished", "contact")), int(row["requests"]))
          self.assertEqual(r["requests"], row["requests"])
          self.assertEqual(r["late_warning"], row["late"])
          self.assertLessEqual(int(r["narrow"]), int(r["contact"]))
          self.assertLessEqual(int(r["contact"]), int(r["wide"]))
          self.assertEqual(int(r["contact"]), int(row["contact"])+int(r["added"])-int(r["removed"]))
          if mode in ("baseline", "extended"):
            self.assertEqual(r["returned"], row["switched"])
            self.assertEqual(r["different"], "0")
            for k in ("contact", "target", "origin", "unfinished", "narrow", "wide"):
              self.assertEqual(r[k], row[k])
      self.assertEqual(requests, {"change": 713, "steady": 128})

  def test_changes_against_original_masks_and_decision_constraints(self):
    launches = {r["case"]: r for r in read("traffic_probe_launch")}
    details = read("traffic_roll_cases")
    indexed = {(r["case"], r["timing"], r["initial"], r["mode"]): r for r in details}
    self.assertEqual(len(indexed), len(details))
    totals = {}
    for (case, timing, initial, name), row in indexed.items():
      mode = roll.MODES[name]
      mask = int(row["warning"], 16)
      self.assertEqual(mask & ((1 << 21)-1), int(launches[case][timing+"_mask"], 16))
      self.assertEqual(launches[case][timing], "True")
      ticks = [round(float(t)*10.) for t in row["changes_s"].split("|") if t]
      self.assertEqual(ticks, sorted(set(ticks)))
      self.assertLessEqual(len(ticks), mode.limit)
      for j, tick in enumerate(ticks):
        self.assertTrue(5 < tick <= mode.last)
        if row["hit_s"]:
          self.assertLess(tick/10., float(row["hit_s"]))
        if j % 2 == 0:
          self.assertTrue(mask & (1 << tick))
        elif mode.require_clear:
          self.assertFalse(mask & (3 << (tick-1)))
      active = any(mask & (1 << t) for t in ticks[1::2])
      self.assertEqual(int(row["under_warning"]), active)
      base = indexed[case, timing, initial, "baseline"]
      hit = bool(row["hit_s"])
      self.assertEqual(hit, row["end"] == "contact")
      self.assertEqual(hit, bool(row["id"]))
      totals.setdefault((row["kind"], timing, initial, name), Counter()).update(
        contact=hit, added=hit and not base["id"], removed=not hit and bool(base["id"]),
        different=row["changes_s"] != base["changes_s"], returned=bool(ticks), resumed=len(ticks) >= 2,
        repeated=len(ticks) >= 3, under_warning=active, after_settled=int(row["after_settled"]),
        after_two=any(t > 20 for t in ticks), rapid=any(b-a <= 5 for a, b in pairwise(ticks)), switches=len(ticks))
    for row in read("traffic_roll"):
      counts = totals[row["kind"], row["timing"], row["initial"], row["mode"]]
      self.assertEqual(counts, {k: int(row[k]) for k in counts})

  def test_case_212_all_decisions_prior_to_contact(self):
    rows = read("traffic_roll_witness")
    self.assertEqual([float(r["time_s"]) for r in rows], [j/10. for j in range(6, 41)])
    for r in rows:
      self.assertAlmostEqual(float(r["time_s"])-float(r["capture_s"]), .3)
      self.assertEqual((r["h2_seen_1406"], r["h4_seen_1406"]), ("True", "True"))
    for key, first in (("h2_pred_1406_s", "1.9"), ("h4_pred_1406_s", "0.6"), ("wide_hit_s", "1.8"),
                       ("resume_hit_s", "2.6"), ("narrow_hit_s", "3.2")):
      self.assertEqual(next(r["time_s"] for r in rows if r[key]), first)
    self.assertEqual([r["resume_end"] for r in rows], ["target"]*8 + ["unfinished"]*12 + ["contact"]*15)
    self.assertEqual({(r["resume_id"], r["resume_hit_s"]) for r in rows if r["resume_id"]}, {("1406", "4.02508")})

  def test_selected_two_path_conflicts(self):
    selected = read("traffic_roll_choices")
    self.assertEqual(len(selected), sum(b-a+1 for *_, a, b in traffic_roll_choices.WINDOWS))
    cases = {(r["case"], r["timing"], r["mode"]): r for r in read("traffic_roll_cases") if r["initial"] == "zero"}
    for r in selected:
      case = cases[r["case"], r["timing"], r["mode"]]
      self.assertEqual(r["switch"] == "True", r["time_s"] in case["changes_s"].split("|"))
      self.assertEqual(r["held"] == "True", bool(int(case["warning"], 16) & (1 << round(float(r["time_s"])*10.))))
      self.assertLessEqual(float(r["capture_s"]), float(r["time_s"]))
      if r["switch"] == "True" and r["prior_goal"] == "origin":
        self.assertTrue(r["origin_id"])
        self.assertFalse(r["target_id"])
    self.assertEqual(cases["364", "burst", "repeat"]["changes_s"], "0.6|1.1|1.5")
    self.assertEqual(cases["364", "burst", "quiet"]["changes_s"], "0.6")
    for name in ("cap", "confirm", "long"):
      self.assertEqual(cases["364", "burst", name]["id"], "2258")

  def test_tail_preserves_initial_contacts_and_counts_late_outcomes_once(self):
    totals = Counter()
    for r in read("traffic_roll"):
      key = r["kind"], r["initial"], r["mode"]
      for column in ("requests", "contact", "unfinished"):
        totals[key, column] += int(r[column])
    tail = read("traffic_roll_tail")
    self.assertEqual(len(tail), 54)
    for r in tail:
      key = r["kind"], r["initial"], r["mode"]
      for column in ("requests", "contact", "unfinished"):
        totals[key, column] -= int(r[column if column == "requests" else column+"_45"])
      self.assertEqual(r["unknown"], "0")
      self.assertEqual(int(r["contact_65"]), int(r["contact_45"])+int(r["later"]))
      self.assertEqual(sum(int(r[k]) for k in ("contact_65", "target", "origin", "unfinished")), int(r["requests"]))
      if r["mode"] == "quiet":
        self.assertEqual((r["later_unfinished"], r["added"]), ("0", "0"))
    self.assertFalse(any(totals.values()))
    examples = {(r["case"], r["timing"]): r for r in read("traffic_roll_tail_cases") if r["initial"] == "zero"}
    for key in traffic_delay.TIMING:
      self.assertEqual((examples["26", key]["baseline"], examples["26", key]["quiet"]), ("140@5.09157", "target"))
    self.assertEqual(examples["212", "burst"]["quiet"], "target")
    case = examples["474", "delay"]
    self.assertEqual((case["scope"], case["quiet"], case["commit"]), ("edge", "2977@5.31226", "target"))
    self.assertEqual(case["long_confirm"], "target")

  def test_fixed_controls_replicate_short_report_and_match_tail(self):
    fixed = read("traffic_roll_fixed")
    self.assertEqual(len(fixed), 48)
    prior = {(r["kind"], r["timing"], initial, r["mode"]): r for initial, suffix in (("zero", ""), ("estimated", "_velocity"))
             for r in read("traffic_probe"+suffix) if r["scope"] == "all"}
    main = {(r["kind"], r["timing"], r["initial"], r["mode"]): r for r in read("traffic_roll")}
    totals = Counter()
    for row in fixed:
      key = row["kind"], row["timing"], row["initial"]
      self.assertEqual(row["reference_45"], prior[(*key, row["reference"])]["contact"])
      self.assertEqual(row["contact_45"], main[(*key, row["mode"])]["contact"])
      self.assertEqual(row["requests"], main[(*key, row["mode"])]["requests"])
      self.assertEqual(int(row["contact_65"]), int(row["reference_65"])+int(row["added"])-int(row["removed"]))
      totals[row["kind"], row["initial"], row["mode"], row["reference"]] += int(row["contact_65"])
    for row in read("traffic_roll_tail"):
      if row["mode"] in ("baseline", "quiet"):
        for ref in ("stay", "commit"):
          totals[row["kind"], row["initial"], row["mode"], ref] -= int(row["contact_65"])
    self.assertFalse(any(totals.values()))

  def test_real_changes_against_commit_do_not_inherit_hypothetical_benefit(self):
    rows = [r for r in read("traffic_roll_fixed") if r["reference"] == "commit" and r["mode"] == "quiet" and r["initial"] == "zero"]
    for kind, expected in (("change", (713, 8, 9, 1, 0)), ("steady", (128, 37, 15, 0, 22))):
      columns = "requests", "reference_65", "contact_65", "added", "removed"
      self.assertEqual(tuple(sum(int(r[k]) for r in rows if r["kind"] == kind) for k in columns), expected)
