"""Cross-check the 19 additional clips and deceleration controls with their earlier scores."""
from collections import Counter
import unittest

from openpilot.tools.corolla_sil import crossing_other
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestOtherClips(unittest.TestCase):
  def test_extra_frame_losses_and_preserved_originals(self):
    prior = {(r["seq"], r["method"]): r for r in read("crossing_other")}
    rows = read("plane_capture")
    self.assertEqual([int(r["seq"]) for r in rows], list(crossing_other.KEYS))
    for r in rows:
      old, ext = (prior[r["seq"], k] for k in ("original", "proposed"))
      for field in ("hits", "warnings", "future_hits", "negative_warn", "unmatched_warn"):
        self.assertLessEqual(int(old[field]), int(r[field]))
        self.assertLessEqual(int(r[field]), int(ext[field]))
      for field, part in (("warnings", "lost"), ("hits", "lost_early"), ("later_hits", "lost_later"),
                          ("extended_negative_warn", "lost_clear"), ("extended_unknown_warn", "lost_unknown"),
                          ("unmatched_warn", "lost_unmatched")):
        self.assertEqual(int(r[field])+int(r[part]), int(ext[field]))
      self.assertEqual(int(r["lost"]), sum(int(r[k]) for k in ("lost_early", "lost_later", "lost_clear", "lost_unknown", "lost_unmatched")))
      self.assertEqual(int(r["exclusive_hits"]), int(r["hits"])-int(old["hits"]))

  def test_retain_lost_hits_on_other_clips(self):
    rows = read("plane_capture")
    counts = sum((Counter({k: int(v) for k, v in r.items()}) for r in rows), Counter())
    self.assertEqual([counts[k] for k in ("warnings", "hits", "later_hits", "lost", "lost_clear")], [1149, 691, 54, 214, 80])
    self.assertEqual({r["seq"] for r in rows if int(r["lost_early"])+int(r["lost_later"])}, {"16", "17"})

  def test_same_stress_windows_and_identical_input_paths(self):
    prior = {(r["seq"], r["start"], r["plant"], r["method"]): r for r in read("crossing_stress")}
    rows = read("plane_stress")
    keys = {(r["seq"], r["start"], r["plant"]) for r in rows}
    self.assertEqual((len(rows), len(keys)), (34, 34))
    self.assertEqual(keys, {k[:3] for k in prior})
    for r in rows:
      key = r["seq"], r["start"], r["plant"]
      old, ext = prior[*key, "original"], prior[*key, "extended"]
      self.assertEqual((r["initial_kph"], r["capture_kph"]), (old["initial_kph"], old["capture_kph"]))
      self.assertLessEqual(0, int(r["extra_initial"]))
      self.assertLessEqual(int(r["extra_initial"]), int(r["kept_extra"]))
      self.assertLessEqual(int(r["kept_extra"]), int(r["extended_extra"]))
      if int(r["kept_extra"]) in (0, int(r["extended_extra"])):
        same = old if int(r["kept_extra"]) == 0 else ext
        for k in r.keys() & same:
          self.assertEqual(r[k], same[k])
