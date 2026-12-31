"""Matched desktop runs, quantization, remaining impacts and stationary oscillation."""
from itertools import product
import unittest
from xml.etree import ElementTree

from openpilot.tools.corolla_sil import brake_choice as bc, brake_plot, brake_study as bs, cruise_restart as cr, departure_hold as dh
from openpilot.tools.corolla_sil.test_departure_evidence import seconds
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


def key(row):
  return tuple(row[k] for k in ("plant", "world", "cut_s", "return_s", "method"))


class TestBrakeEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.main = read("brake_choice")
    cls.sweep = read("brake_sweep")
    cls.rest = read("brake_rest")
    cls.rows = cls.main + cls.sweep + cls.rest
    cls.table = {key(r): r for r in cls.rows}
    cls.pairs = read("brake_pair")

  def test_grid(self):
    expected = set()
    for vehicle, case in product(cr.PLANTS, (*dh.scenes(), *bs.SWEEP)):
      methods = list(bs.MAIN)
      if case.cut in bc.REST_CUTS and case.duration is None:
        methods.append("rest")
      for m in methods:
        expected.add((vehicle, case.world, seconds(case.cut), seconds(case.back), m))
    self.assertEqual((len(self.main), len(self.sweep), len(self.rest)), (184, 40, 18))
    self.assertEqual(len(self.table), len(self.rows))
    self.assertEqual(set(self.table), expected)

  def test_reused_controls(self):
    old = {key(r): r for r in read("departure_hold") if r["method"] in bs.PRIOR}
    self.assertEqual(len(old), 92)
    for k, reference in old.items():
      r = self.table[k]
      for field in reference.keys() & r.keys():
        self.assertEqual(r[field], reference[field])
      self.assertEqual(r["used"], reference["latch_extra_ticks"])
      self.assertEqual(r["first_vote_s"], reference["extra_s"])
      self.assertEqual(r["first_send_s"], reference["receipt_s"])

  def test_vote_and_first_packet(self):
    for r in self.rows:
      self.assertEqual([r[k] for k in ("blocked", "rx_invalid", "can_invalid")], ["0"]*3)
      self.assertEqual(r["end_s"], r["contact_s"] or "21.99")
      self.assertEqual(bool(r["impact_kph"]), bool(r["contact_s"]))
      self.assertEqual(int(r["eligible"]), int(r["used"])+int(r["skipped"]))
      self.assertEqual(bool(r["first_vote_s"]), int(r["used"]) > 0)
      self.assertEqual(bool(r["used_at_send"]), bool(r["first_send_s"]))
      if r["first_vote_s"]:
        tick = round(100*float(r["first_vote_s"]))
        self.assertEqual(round(100*float(r["first_send_s"])), ((tick+2)//3)*3)
        if r["method"] in bc.ALL:
          self.assertLessEqual(float(r["voted_control"]), float(r["base_control"]))
      if r["method"] == "receipt":
        self.assertEqual(r["higher_selected"], "0")
      if r["method"] == "rest":
        self.assertEqual(r["higher_moving"], "0")

  def test_ambiguous_sensors(self):
    rows = read("brake_twins")
    expected = {k for k in self.table if k[1] != "roll8" and (*k[:1], "roll8", *k[2:]) in self.table}
    self.assertEqual(len(rows), len(expected))
    self.assertEqual({key(r) for r in rows}, expected)
    for r in rows:
      a = self.table[r["plant"], "roll8", r["cut_s"], r["return_s"], r["method"]]
      b = self.table[key(r)]
      self.assertEqual([r["a_contact"], r["b_contact"]], [str(bool(x["contact_s"])) for x in (a, b)])
      self.assertEqual(int(r["same_packets"]), (int(r["common_ticks"])+4)//5)
      if not a["contact_s"] and not b["contact_s"]:
        self.assertEqual(r["common_ticks"], "2200")
        self.assertEqual(a["move_m"], b["move_m"])

  def test_independent_disagreement(self):
    self.assertEqual(len(self.pairs), 74)
    expected = {k for k in self.table if k[-1] in ("rest", "receipt")}
    for r in self.pairs:
      k = key({**r, "method": r["alternative"]})
      expected.remove(k)
      self.assertEqual(r["reference"], "command" if r["alternative"] == "receipt" else "receipt")
      if not r["differ_s"]:
        self.assertFalse(r["delivery_s"] or r["motion_s"])
        continue
      self.assertNotEqual(r["reference_used"], r["alternative_used"])
      self.assertEqual(round(100*float(r["differ_s"])) % 3, 0)
      self.assertLessEqual(float(r["additional_control"]), float(r["ordinary_control"]))
      for kind in ("ordinary", "additional"):
        self.assertLessEqual(abs(float(r[kind+"_pcm"])-float(r[kind+"_decoded"])), .00051)
      if r["delivery_s"]:
        self.assertGreaterEqual(float(r["delivery_s"]), float(r["differ_s"]))
      if r["motion_s"]:
        self.assertGreater(float(r["motion_s"]), float(r["delivery_s"]))
    self.assertFalse(expected)

  def test_late_reversal(self):
    key_start = ("nominal", "ghost", "14.5", "")
    a, b = [self.table[*key_start, m] for m in bc.METHODS]
    self.assertEqual((a["first_vote_s"], a["first_send_s"]), ("14.51", "14.52"))
    self.assertEqual((a["used_at_send"], b["used_at_send"]), ("True", "False"))
    self.assertEqual((a["voted_pcm"], b["voted_pcm"]), ("-0.526", "-0.527"))
    self.assertTrue(all(r["contact_s"] for r in (a, b)))
    self.assertGreater(float(b["impact_kph"]), float(a["impact_kph"]))
    p = next(r for r in self.pairs if key({**r, "method": r["alternative"]}) == (*key_start, "receipt"))
    self.assertEqual(p["ordinary_limited"], p["additional_limited"])
    self.assertLess(float(p["additional_control"]), float(p["ordinary_control"]))
    self.assertGreater(float(p["additional_integral"]), float(p["ordinary_integral"]))

  def test_probe_boundary(self):
    for row in self.sweep:
      contact = row["method"] in bs.PRIOR or float(row["cut_s"]) >= 14.2
      self.assertEqual(bool(row["contact_s"]), contact)
      self.assertEqual(row["terminal_stop"], str(not contact))
    p = next(r for r in self.pairs if (r["plant"], r["cut_s"]) == ("nominal", "13.6"))
    self.assertEqual(p["differ_s"], "13.62")
    self.assertEqual((p["ordinary_decoded"], p["additional_decoded"]), ("-0.106", "-0.106"))

  def test_matched_at_rest(self):
    for r in self.rest:
      control = self.table[(*key(r)[:-1], "receipt")]
      for k in ("move_m", "restop_s", "contact_s", "impact_kph"):
        self.assertEqual(r[k], control[k])
    a, b = [self.table["nominal", "roll8", "14.5", "", m] for m in ("receipt", "rest")]
    self.assertEqual([a["rest_switches"], b["rest_switches"]], ["87", "0"])
    self.assertGreater(int(b["higher_selected"]), 0)

  def test_events(self):
    rows = read("brake_events")
    for r in rows:
      self.assertEqual(int(r["sent"]), int(round(100*float(r["t"])) % 3 == 0))
      self.assertEqual(r["stopping"], r["used"])
      if float(r["t"]) >= 20.8:
        self.assertEqual(r["wheel_stop"], "True")
        self.assertEqual(float(r["speed"]), 0.)
    text = brake_plot.render(rows)
    ElementTree.fromstring(text)
    self.assertEqual(text, (ROOT/"brake_modes.svg").read_text())
    with self.assertRaises(ValueError):
      brake_plot.render(rows[:-1])


  def test_remaining_contacts(self):
    for m in bs.MAIN:
      group = [r for r in self.main if r["method"] == m]
      self.assertEqual(sum(bool(r["contact_s"]) for r in group), 24 if m == "progress" else 4)
      if m != "progress":
        self.assertEqual({(r["plant"], r["world"], r["cut_s"]) for r in group if r["contact_s"]},
                         set(product(cr.PLANTS, ("ghost",), ("", "14.5"))))
      self.assertEqual(sum(r["world"] == "exit" and r["terminal_stop"] == "True" for r in group),
                       0 if m == "progress" else 6)
    rolling = [r for r in self.rows if r["world"] != "exit" and not r["contact_s"] and r["terminal_stop"] == "False"]
    self.assertEqual([key(r) for r in rolling], [("slow", "roll8", "12.1", "12.15", "progress")])
    self.assertEqual(key(read("departure_extended")[0]), key(rolling[0]))

  def test_first_receipt_against_baseline(self):
    for m in ("depart", *bc.METHODS):
      rows = [r for r in self.main if r["method"] == m and r["first_send_s"]]
      self.assertEqual(len(rows), 32)
      self.assertEqual(sum(float(r["voted_pcm"]) > float(r["base_pcm"]) for r in rows), 0 if m == "receipt" else 19)
      self.assertEqual(sum(r["used_at_send"] == "False" for r in rows), 19 if m == "receipt" else 0)
    p = next(r for r in self.pairs if r["cut_s"] == "13.6" and r["plant"] == "nominal")
    self.assertEqual((p["delivery_s"], p["motion_s"]), ("13.68", "13.74"))

  def test_unrounded_and_switch_counts(self):
    def totals(rows):
      return tuple(sum(int(r[k]) for r in rows) for k in ("sent_checks", "higher_selected", "higher_moving", "rest_switches"))
    self.assertEqual(totals([r for r in self.main if r["method"] == "command"]), (9207, 391, 73, 0))
    self.assertEqual(totals([r for r in self.main if r["method"] == "receipt"]), (9207, 0, 0, 3205))
    self.assertEqual(totals(self.rest), (4743, 180, 0, 0))
    self.assertEqual(totals([self.table[(*key(r)[:-1], "receipt")] for r in self.rest]), (4743, 0, 0, 1561))
    for r in self.rows:
      self.assertEqual((r["relaunch_s"], r["rest_positive"]), ("", "0"))

  def test_rear_after_false_stop(self):
    rows = read("brake_rear")
    self.assertEqual(len(rows), 120)
    expected = set(product(cr.PLANTS, ("12.1", "13.25", "14.5"), (*bs.MAIN, "rest"), ("0.5", "1.5"), ("0.75", "2.5")))
    for r in rows:
      self.assertEqual(r["world"], "exit")
      expected.remove(tuple(r[k] for k in ("plant", "cut_s", "method", "lag_s", "brake")))
      self.assertEqual(bool(r["closing_kph"]), bool(r["contact_s"]))
      self.assertEqual(float(r["loss_m"]) >= 1., bool(r["contact_s"]))
    self.assertFalse(expected)
    for method in (*bs.MAIN, "rest"):
      counts = [sum(bool(r["contact_s"]) for r in rows if r["cut_s"] == s and r["method"] == method)
                for s in ("12.1", "13.25", "14.5")]
      self.assertEqual(counts, [0, 0, 0] if method == "progress" else [0, 5, 6])
