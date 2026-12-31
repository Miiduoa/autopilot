"""Check fixed-depth assumptions, delayed replay evidence and lost matches without local media."""
from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import focus_pair, focus_unmatched, focus_unmatched_labels
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def stream(t, x, z):
  pts = np.column_stack((t, np.ones(len(t)), x, np.zeros(len(t)), z))
  return focus_pair.Stream(np.array(t), np.ones(len(t), dtype=int), np.zeros((len(t), 4)), np.ones(len(t)), pts)


class TestCheck(unittest.TestCase):
  def setUp(self):
    self.p2 = np.eye(3, 4)
    self.motion = SimpleNamespace(integrated=np.tile(np.eye(4), (10, 1, 1)))

  def test_changing_scale_alone_and_true_lateral_motion(self):
    for z, kept in (([26., 24., 22.], False), ([22., 22., 22.], True)):
      video = stream([0, 1, 2], [2.6, 2.4, 2.2], z)
      audit = focus_unmatched.check(video, self.motion, self.p2, 2)
      self.assertTrue(audit.forecast.original[2])
      self.assertAlmostEqual(audit.forecast.vx[2], -2.)
      self.assertEqual(audit.keep[2], kept)
      for fit in (audit.slope, audit.median):
        self.assertAlmostEqual(fit[2], -2. if kept else 0.)
    current = stream([0, 1, 2], [-.5, -.9, -1.2], [22.]*3)
    self.assertTrue(focus_unmatched.check(current, self.motion, self.p2).keep[2])

  def test_future_frames_do_not_change_prefix_and_gap_resets_fit(self):
    video = stream([0, 1, 2, 4, 5], [2.6, 2.4, 2.2, 1., -2.], [26., 24., 22., 21., 20.])
    a = focus_unmatched.check(video, self.motion, self.p2)
    video.points[-2:, 2] = 8.
    self.motion.integrated[3:, 0, 3] = 8.
    b = focus_unmatched.check(video, self.motion, self.p2)
    np.testing.assert_array_equal(a.keep, [True, True, False, True, True])
    np.testing.assert_array_equal(a.keep, b.keep)
    np.testing.assert_array_equal(a.slope, b.slope)
    self.assertTrue(np.isnan(b.slope[-1]))

  def test_does_not_remove_primary_or_use_past_window_packets(self):
    s = stream([0, 1, 2, 3], [0.]*4, [25.]*4)
    all_true = np.ones(4, dtype=bool)
    off = ~all_true
    flags = focus_pair.Selection(all_true, all_true, off, all_true, np.arange(4.)+25., np.arange(4.)+30.)
    plans, _ = focus_unmatched.alternatives(s, s, flags, off, 1, 4, 2)
    self.assertEqual(plans["plane"], plans["prior"])
    self.assertEqual(plans["plane"], ((), (), (26.,), (27.,)))
    self.assertEqual(plans["confirmed"], ((), (), (26., 31.), (27., 32.)))
    with self.assertRaises(ValueError):
      focus_unmatched.alternatives(s, s, flags, off[:2], 1, 4, 2)

  def test_moving_camera_in_fixed_axes(self):
    # A stationary object viewed while the camera moves both rightward and forward.
    # Holding the camera center constant would incorrectly suggest a crossing.
    self.motion.integrated[:3, 0, 3] = [0., .1, .2]
    self.motion.integrated[:3, 2, 3] = [0., 1., 2.]
    self.p2[0, 3] = -.35
    video = stream([0, 1, 2], [2.5, 2.4, 2.3], [24., 23., 22.])
    checked = focus_unmatched.check(video, self.motion, self.p2, 0)
    self.assertAlmostEqual(checked.slope[2], 0.)
    self.assertAlmostEqual(checked.forecast.x[2], 2.5)
    self.assertFalse(checked.keep[2])

  def test_box_fraction_and_projected_footprint(self):
    box = np.array([1., 1., 3., 3.])
    labels = np.array([[0., 0., 10., 10.], [0., 0., 2., 2.], [3., 0., 4., 4.]])
    np.testing.assert_array_equal(focus_unmatched_labels.fraction(box, labels), [1., .25, 0.])
    self.assertEqual(focus_unmatched_labels.fraction(box, labels[:0]).size, 0)
    for angle, gap in ((0., .35), (np.pi/2, 1.10)):
      actor = np.array([1.7, .5, 2., 2.25, 0., 10., angle])
      rigid = np.eye(4)
      self.assertAlmostEqual(focus_unmatched_labels.transformed(actor, rigid)[2], gap)
      rigid[0, 3] = -1.3
      self.assertAlmostEqual(focus_unmatched_labels.transformed(actor, rigid)[2], gap-1.3)


class TestEvidence(unittest.TestCase):
  def test_attribution_and_occlusion(self):
    src = read("focus_unmatched_tracks")
    self.assertEqual(len(src), 28)
    active = [r for r in src if r["alert"] == "True"]
    self.assertEqual([int(r["frame"]) for r in active], [194, 195, 196, 197, 201, 202, 203])
    for r in active:
      self.assertEqual(r["plane"], str(r["source"] == "square"))
      if r["frame"] == "201":
        self.assertEqual((r["person"], r["occlusion"], r["capture_alert"]), ("25", "1", "False"))
        self.assertGreater(float(r["regionlets_iou"]), .8)
        self.assertEqual(r["history"], "6")
      else:
        self.assertEqual((r["person"], r["rider_cover"], r["ignore_cover"]), ("-1", "1.0", "0.0"))
        self.assertIn("23", r["riders_covering_90pct"].split("|"))
        self.assertLess(float(r["person_iou"]), .08)
        self.assertLess(float(r["regionlets_iou"]), .11)
        self.assertEqual(r["capture_alert"], "True")
    actors = read("focus_unmatched_actors")
    self.assertEqual(len(actors), 6)
    for r in actors:
      self.assertEqual(sum(int(r[f"occlusion_{i}"]) for i in range(4)), int(r["samples"]))
      for prefix in ("", "gps_"):
        self.assertLessEqual(int(r["first"]), int(r[prefix+"gap_frame"]))
        self.assertLessEqual(int(r[prefix+"gap_frame"]), int(r["last"]))
        self.assertGreater(float(r[prefix+"min_side_gap_m"]), 0.)
    self.assertEqual(min(float(r["gps_min_side_gap_m"]) for r in actors), .29328)

  def test_losses_and_denominators(self):
    losses = read("focus_unmatched_losses")
    self.assertEqual(Counter(r["seq"] for r in losses), {"16": 13, "17": 5, "19": 3})
    self.assertEqual(len(losses), 21)
    self.assertEqual(max(int(r["next_kept_frames"]) for r in losses), 24)
    self.assertEqual(len({(r["seq"], r["person"]) for r in losses}), 8)
    for r in losses:
      self.assertTrue(0 < int(r["next_kept_frames"]) <= int(r["entry_frames"]) <= 32)
    old = {r["seq"]: r for r in read("focus_coverage") if r["mode"] == "confirmed"}
    totals = {"confirmed": Counter(), "plane": Counter()}
    current = read("focus_unmatched_coverage")
    self.assertEqual(len(current), 14)
    for r in current:
      previous = old[r["seq"]]
      if r["mode"] == "confirmed":
        for k in r.keys() & previous.keys():
          self.assertEqual(r[k], previous[k])
      else:
        diff = sum(int(previous[k])-int(r[k]) for k in ("present", "soon", "later"))
        self.assertEqual(diff, sum(x["seq"] == r["seq"] for x in losses))
      fields = ("unmatched", "repeat", "present", "soon", "later", "outside", "short")
      self.assertEqual(sum(int(r[k]) for k in fields), int(r["warnings"]))
      totals[r["mode"]].update({k: int(v) for k, v in r.items() if k not in ("mode", "seq")})
    for name, count in (("confirmed", 1871), ("plane", 1850)):
      self.assertEqual(sum(totals[name][k] for k in ("present", "soon", "later")), count)
      self.assertEqual(totals[name]["moving_hits"], 14)
    for key, expected in (("unmatched", [413, 347]), ("warnings", [2703, 2535]), ("hit_frames", [900, 894])):
      self.assertEqual([r[key] for r in totals.values()], expected)

  def test_isolated_track_results(self):
    group = [r for r in read("focus_unmatched_replay") if r["run"] == "c04_188_slow_2"]
    self.assertEqual([r["mode"] for r in group], ["prior", "confirmed", "plane", "first", "rest"])
    self.assertEqual([int(r["added"]) for r in group], [0, 5, 0, 4, 1])
    self.assertEqual([int(r["first_frame"]) for r in group], [202, 194, 202, 194, 201])
    self.assertEqual([float(r["peak_decel"]) for r in group], [.60853, 2.63939, .60853, 2.52674, .99867])
    for r in group:
      self.assertFalse(r["contact_s"] or r["gps_contact_s"] or r["rear_contact_s"])
      self.assertEqual(float(r["wait_s"]), (int(r["first_frame"])-188+2)/10.)
    self.assertEqual(group[3]["first_person"], "-1")
    self.assertEqual(group[4]["first_person"], "25")

  def test_replayed_and_reused_trajectories(self):
    old = {(r["run"], r["mode"]): r for r in read("focus_replay")}
    replay = read("focus_unmatched_replay")
    remaining = read("focus_unmatched_remaining")
    self.assertEqual((len(replay), len(remaining)), (26, 36))
    new = {(r["run"], r["mode"]): r for r in replay+remaining}
    self.assertEqual(len(new), 62)
    self.assertEqual(sum(not r["reused"] for r in new.values()), 54)
    for k, r in new.items():
      if k in old:
        for field in old[k].keys() & r.keys():
          self.assertEqual(r[field], old[k][field], (k, field))
      if r["reused"]:
        ref = new[r["run"], r["reused"]]
        self.assertEqual(r, {**ref, "mode": r["mode"], "reused": r["reused"]})
      self.assertLessEqual(float(r["paired_2m_s"]), float(r["common_end_s"]))
      self.assertLessEqual(float(r["slower_2m_kph"]), float(r["slower_kph"]))
      self.assertLessEqual(int(r["focus_ticks"]), int(r["chosen_ticks"]))
      self.assertEqual(bool(r["wait_s"]), bool(r["first_frame"]))

    def key(r):
      return r["seq"], r["start"], r["end"], r["delay_s"]

    windows = {key(r): r for r in read("focus_unmatched_windows")}
    self.assertEqual(len(windows), 36)
    self.assertEqual(Counter(key(r) for r in old.values() if r["mode"] == "prior"), Counter(dict.fromkeys(windows, 2)))
    final = {}
    counts = Counter()
    for (run, mode), base in old.items():
      if mode == "prior":
        w = windows[key(base)]
        self.assertEqual(w["prior"], base["boxes"])
        self.assertEqual(int(w["confirmed"]), int(w["prior"])+int(old[run, "confirmed"]["added"]))
        p, c = w["as_prior"] == "True", w["as_confirmed"] == "True"
        counts[p, c] += 1
        final[run] = old[run, "prior"] if p else old[run, "confirmed"] if c else new[run, "plane"]
        self.assertEqual(int(w["plane"]), int(w["prior"])+int(final[run]["added"]))
    self.assertEqual(counts, {(True, False): 18, (False, True): 24, (False, False): 18, (True, True): 12})
    self.assertEqual(final["86"]["contact_id"], "8")

    def silent_key(r):
      return r["seq"], r["start"], r["end"], r["plant"]

    silent = {silent_key(r): r for r in read("focus_control")}
    selected = set()
    for run in final:
      if run.startswith("c"):
        s = silent[silent_key(old[run, "prior"])]
        if not (s["contact_s"] or s["gps_contact_s"]):
          selected.add(run)
    self.assertEqual(len(selected), 33)
    for mode, expected in (("prior", (19, 15, 24, 13, 0, 0)), ("confirmed", (15, 11, 27, 21, 14, 2)), ("plane", (15, 11, 24, 13, 6, 1))):
      all_runs = final if mode == "plane" else {run: old[run, mode] for run in final}
      subset = [all_runs[run] for run in selected]
      got = (sum(bool(r["contact_s"]) for r in all_runs.values()), sum(bool(r["gps_contact_s"]) for r in all_runs.values()),
             sum(float(r["peak_decel"]) >= .5 for r in subset), sum(float(r["peak_decel"]) >= 2. for r in subset),
             sum(float(r["slower_kph"]) >= 5. for r in subset), sum(bool(r["rear_contact_s"]) for r in subset))
      self.assertEqual(got, expected)
    self.assertEqual(final["c13_279_nominal_5"]["rear_contact_s"], "5.03084")
    self.assertEqual(final["c13_279_slow_5"]["rear_min_gap_m"], "0.06777")
    for run, candidate in final.items():
      for field in ("contact_s", "gps_contact_s", "impact_kph", "gps_impact_kph"):
        self.assertEqual(candidate[field], old[run, "confirmed"][field])
