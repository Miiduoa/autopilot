"""Boundary, reset, and paired outcome checks for the desktop expiry-order study."""
from itertools import product
import unittest

from openpilot.tools.corolla_sil import cruise_restart as cr, departure_hold as dh, lead_departure as ld
from openpilot.tools.corolla_sil import restart_order as order, restart_wheel as wheel
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


LEAD = ld.Reading(7, .01, 0., .01, 0.)


def enter(mode):
  memory = order.Expiry(mode)
  memory.step(True, True, 0., True, LEAD)
  return memory


class TestExpiry(unittest.TestCase):
  def test_modes_and_original_path(self):
    with self.assertRaises(ValueError):
      order.Expiry("unknown")
    for mode in order.MODES:
      ordinary = dh.Memory("depart")
      experiment = order.Expiry(mode)
      for row in ((True, True, 0., True, LEAD), (True, False, .2, False, None), (True, False, .1, True, None),
                  (True, True, 0., True, LEAD), (False, True, 0., True, None)):
        self.assertEqual(ordinary.step(*row), experiment.step(*row))

  def test_same_step(self):
    for mode, speed in product(order.MODES, (1., 1.5)):
      memory = enter(mode)
      observed = memory.step(True, False, speed, True, None)
      expected = dh.State(None, False) if mode == "original" else dh.State(.01, True)
      self.assertEqual(observed, expected)
      self.assertEqual(memory.events[-1][0], dh.State(None, False))

  def test_age_and_nonupdate(self):
    for mode, loss in product(order.MODES, (5, 10)):
      memory = enter(mode)
      self.assertEqual(memory.step(True, False, 1., True, LEAD), dh.State(None, False))
      for i in range(1, loss):
        # A missing value on a control-only step cannot trigger a hold.
        self.assertEqual(memory.step(True, False, 1., i % 5 == 0, LEAD if i % 5 == 0 else None), dh.State(None, False))
      observed = memory.step(True, False, 1., True, None)
      self.assertEqual(observed.latched, mode == "next" and loss == 5)
      if observed.latched:
        self.assertEqual(memory.step(True, True, 0., True, LEAD), observed)
        self.assertEqual(memory.step(False, True, 0., False, None), dh.State(None, False))

  def test_reset_and_reacquisition(self):
    for mode in order.MODES:
      memory = enter(mode)
      memory.step(True, False, 1., True, LEAD)
      memory.step(False, True, 0., False, None)
      self.assertEqual(memory.step(True, False, 1., True, None), dh.State(None, False))
      other = ld.Reading(8, 3., 0., 3., 0.)
      self.assertEqual(memory.step(True, True, 0., True, other), dh.State(3., False))
      self.assertEqual(memory.step(True, False, 1., True, None), dh.State(2.99, True))


class TestOrderEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.rows = read("restart_order")
    cls.table = {(r["plant"], r["world"], round(float(r["cut_s"])*100), r["order"]): r for r in cls.rows}

  def test_design_and_prior(self):
    self.assertEqual((len(self.rows), len(self.table)), (48, 48))
    self.assertEqual(order.CUTS, (1495, 1500, 1505, 1510))
    self.assertEqual(set(self.table), {(v, t.case.world, t.case.cut, mode) for v in cr.PLANTS for t, _, mode in order.grid(v)})
    previous = {(r["plant"], r["world"]): r for r in read("restart_wheel")
                if r["cut_s"] == "15.0" and r["flag_delay_s"] == "0.0" and float(r["bias_mps"]) == wheel.arms(r["plant"])[4].bias}
    self.assertEqual(len(previous), 4)
    for (v, world), old in previous.items():
      row = self.table[v, world, 1500, "original"]
      for k in old.keys() & row.keys():
        self.assertEqual(row[k], old[k], k)

  def test_timing(self):
    for (_, _, cut, mode), row in self.table.items():
      self.assertEqual([row[k] for k in ("can_invalid", "rx_invalid", "blocked")], ["0"]*3)
      self.assertEqual(row["end_s"], row["contact_s"] or "21.99")
      self.assertEqual(row["expiry_s"], "" if cut < 1500 else "15.0")
      self.assertEqual(row["age_s"], "" if cut < 1500 else str((cut-1500)/100.))
      self.assertEqual(bool(row["prior_m"]), cut <= 1500)
      protected = (cut == 1500 and mode != "original") or (cut == 1505 and mode == "next")
      self.assertEqual(row["rescue_s"], row["cut_s"] if protected else "")
      self.assertEqual(bool(row["latched_s"]), protected or cut < 1500)
      self.assertEqual(bool(row["first_vote_s"]), bool(row["latched_s"]))
      self.assertEqual(row["vs_original_decision_s"], row["rescue_s"])
      if protected:
        self.assertLessEqual(float(row["rescue_s"]), float(row["vs_original_delivery_s"]))
        self.assertLess(float(row["vs_original_delivery_s"]), float(row["vs_original_motion_s"]))
        self.assertGreater(float(row["held_reference_m"]), 0.)
      else:
        self.assertFalse(row["vs_original_delivery_s"] or row["vs_original_motion_s"])

  def test_paired_worlds(self):
    for v, cut, mode in product(cr.PLANTS, order.CUTS, order.MODES):
      ghost, departure = (self.table[v, name, cut, mode] for name in ("ghost", "exit"))
      for key in ("probe_kph", "probe_m", "to_origin_m", "expiry_s", "rescue_s", "latched_s", "first_vote_s",
                  "vs_original_delivery_s", "vs_original_motion_s"):
        self.assertEqual(ghost[key], departure[key])
      self.assertFalse(departure["contact_s"] or departure["final_gap_m"] or ghost["lost_progress_m"])
      self.assertEqual(bool(ghost["contact_s"]), not bool(departure["still_s"]))
      self.assertAlmostEqual(float(ghost["to_origin_m"]), float(ghost["stop_gap_m"])-float(ghost["probe_m"]), delta=.000016)
      if ghost["contact_s"]:
        self.assertGreater(float(ghost["impact_kph"]), 3.)
        self.assertGreater(float(departure["last_kph"]), 20.)
        self.assertTrue(departure["four_m_s"])
      else:
        self.assertEqual(ghost["move_m"], departure["move_m"])
        self.assertGreater(float(ghost["final_gap_m"]), .3)
        self.assertGreater(float(departure["still_s"]), 5.)
        self.assertFalse(departure["four_m_s"])
      self.assertEqual(float(departure["lost_progress_m"]) > 20., bool(departure["rescue_s"]))

  def test_late_counterexample(self):
    for mode, count in zip(order.MODES, (6, 4, 2), strict=True):
      rows = [r for r in self.rows if r["order"] == mode]
      self.assertEqual(sum(bool(r["contact_s"]) for r in rows), count)
      self.assertEqual(sum(bool(r["still_s"]) for r in rows if r["world"] == "exit"), 8-count)
      for vehicle in cr.PLANTS:
        self.assertTrue(self.table[vehicle, "ghost", 1510, mode]["contact_s"])

  def test_control_timeline(self):
    timeline = read("restart_order_event")
    self.assertEqual(len(timeline), 215)
    for cut, mode in ((1500, "original"), (1500, "same"), (1505, "same"), (1505, "next"), (1510, "next")):
      rows = [r for r in timeline if r["cut_s"] == str(cut/100.) and r["order"] == mode]
      summary = self.table["slow", "ghost", cut, mode]
      self.assertEqual([round(float(r["time_s"])*100) for r in rows], list(range(1498, 1541)))
      self.assertEqual(next((r["time_s"] for r in rows if r["vote"] == "True"), ""), summary["first_vote_s"])
      for i, r in enumerate(rows, 1498):
        self.assertEqual((r["plant"], r["world"]), ("slow", "ghost"))
        self.assertEqual((r["update"], r["lead"]), (str(i % 5 == 0), str(i < cut)))
        self.assertEqual(bool(r["raw_m"]), i < 1500)
        self.assertEqual(r["rescued"], str(i >= cut and bool(summary["rescue_s"])))
        self.assertEqual(r["latched"], r["rescued"])
        self.assertEqual(r["sent"], str(i % 3 == 0))
        if i > 1498 and i % 3:
          self.assertEqual(r["received"], rows[i-1499]["received"])

  def test_first_received_change(self):
    timeline = read("restart_order_event")
    a, b = ([r for r in timeline if r["cut_s"] == "15.05" and r["order"] == mode] for mode in ("same", "next"))
    def difference(fields):
      return next(x["time_s"] for x, y in zip(a, b, strict=True) if any(x[k] != y[k] for k in fields))
    self.assertEqual(difference(("rescued",)), "15.05")
    self.assertEqual(difference(("received", "permit")), "15.21")
    self.assertEqual(difference(("speed_mps",)), "15.37")
