"""Temporal isolation, physical bounds and table checks for the 13 motion-notice pairs."""
from collections import Counter
from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

from openpilot.tools.corolla_sil import crossing_notice as exp, crossing_notice_score as study
from openpilot.tools.corolla_sil.test_moving_replay_evidence import ROOT, read


class TestNotice(unittest.TestCase):
  def test_reference(self):
    cases, saved = exp.references(ROOT)
    self.assertEqual(Counter(saved[c.vehicle, c.delay, c.scene, "fixed"]["result"] for c in cases), {"L": 11, "P": 2})
    self.assertEqual(len({(c.vehicle, c.delay) for c in cases}), 3)
    for c in cases:
      self.assertEqual(c.receive("delivered")-c.receive("instant"), c.delay)
      self.assertAlmostEqual(study.crossing(c, exp.sim.Sensor(c.scene, {}).scene.gt)-c.start/10., 2.4)
    for key, value in (("vehicle", "unknown"), ("delay", 0), ("delay", 2.), ("scene", "z240_0"), ("scene", "blank")):
      with self.assertRaises(ValueError):
        replace(cases[0], **{key: value})

  def test_causal_input(self):
    class Sensor:
      def __init__(self):
        self.raw = SimpleNamespace(world=SimpleNamespace(frames=[]))

      def capture(self, i, travel):
        return exp.sim.EMPTY

    for arm in exp.ARMS[1:]:
      for delay in (2, 5):
        sensor = Sensor()
        live = exp.Perfect(sensor, delay, arm)
        for tick in range(28):
          # No future frames available. After a single change the new position is retained.
          if tick % 2 == 0:
            box = SimpleNamespace(left=-5.1+.15*int(tick >= 6), front=24.9)
            sensor.raw.world.frames.append((None, box))
          values = live.at(tick, 0.)
          expect = 6+(2*delay if arm == "delivered" else 0)
          self.assertEqual(values, () if tick < expect else (23.4,))
        self.assertEqual(live.tick, 28)

  def test_controls_preserved(self):
    sensor = exp.sim.Sensor("z240_145", {})
    live = exp.Perfect(sensor, 2, "delivered")
    for tick in range(306):
      values = live.at(tick, 0.)
      self.assertEqual(values[:len(live.sent[-1])], live.sent[-1])
      self.assertEqual(20.4 in values, tick >= 296)
    self.assertIn((18., 20.4), live.inputs)

  def test_extrema(self):
    # 7 m/s at 3.5 m/s² needs exactly seven metres. Touch is occupied.
    m = study.envelope(13., 7., 20., 1., 1.)
    self.assertAlmostEqual(m["stop_margin_m"], 0.)
    self.assertTrue(m["constrained"])
    self.assertFalse(study.envelope(12.999, 7., 20., 1., 1.)["constrained"])
    self.assertFalse(study.envelope(13., 7., 20., 2., 1.)["constrained"])
    self.assertAlmostEqual(study.envelope(10., 3.22, 20., .2, .92)["ideal_stop_m"], 1.61)
    for invalid in (-.1, math.nan, math.inf):
      with self.assertRaises(ValueError):
        study.envelope(13., 7., 20., invalid, 1.)


def keyed(rows, field):
  return {(exp.Case(r["plant"], int(r["delay"]), r["scene"]), r[field]): r for r in rows}


class TestNoticeEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.cases, cls.refs = exp.references(ROOT)
    cls.sil = keyed(read("crossing_notice"), "arm")
    cls.physics = keyed(read("crossing_notice_bounds"), "event")

  def test_pairing(self):
    self.assertEqual(len(read("crossing_notice")), 39)
    self.assertEqual(len(read("crossing_notice_bounds")), 39)
    self.assertEqual(set(self.sil), {(c, a) for c in self.cases for a in exp.ARMS})
    self.assertEqual(set(self.physics), {(c, a) for c in self.cases for a in ("instant", "delivered", "probe")})
    for c in self.cases:
      fixed = self.sil[c, "fixed"]
      original = self.refs[c.vehicle, c.delay, c.scene, "fixed"]
      for field in ("result", "contact_s", "impact_kph", "end_m", "gap2_m", "tail_s", "probe_s"):
        self.assertEqual(fixed[field], original[field])
      self.assertEqual(fixed["still_tail_s"], self.refs[c.vehicle, c.delay, c.still, "fixed"]["tail_s"])
      self.assertEqual(fixed["spread_select_s"], self.refs[c.vehicle, c.delay, c.scene, "spread"]["next_s"])
      for arm in exp.ARMS:
        r = self.sil[c, arm]
        self.assertEqual([r[k] for k in ("invalid", "blocked", "rx_invalid")], ["0"]*3)
        self.assertAlmostEqual(float(r["entry_s"])-float(r["still_tail_s"]), float(r["still_reserve_s"]), delta=.000011)
        if arm != "fixed":
          self.assertAlmostEqual(float(r["select_s"]), c.receive(arm)/10.)
          self.assertGreaterEqual(float(r["negative_pcm_s"]), float(r["select_s"]))
          self.assertGreaterEqual(float(r["negative_a_s"]), float(r["negative_pcm_s"]))
        if r["result"] == "L":
          self.assertEqual(r["entry_s"], r["contact_s"])
          self.assertEqual(r["entry_kph"], r["impact_kph"])
          self.assertLess(float(r["front_s"]), float(r["entry_s"]))
          self.assertLessEqual(float(r["entry_x_m"]), c.edge+study.BODY)
          self.assertFalse(r["tail_s"])
        if r["result"] == "S":
          self.assertFalse(any(r[k] for k in ("tail_s", "contact_s", "front_s")))
          self.assertLess(float(r["end_m"]), c.edge)

  def test_bounds(self):
    events = Counter()
    for (c, arm), r in self.physics.items():
      at = float(r["notice_s"])
      self.assertAlmostEqual(at, float(r["probe_s"]) if arm == "probe" else c.receive(arm)/10.)
      self.assertAlmostEqual(float(r["slack_s"]), float(r["last_tick_s"])-at)
      gain = .92 if c.vehicle == "slow" else 1.
      v, x, t = float(r["kph"])/3.6, float(r["x_m"]), float(r["to_entry_s"])
      self.assertAlmostEqual(float(r["stop_margin_m"]), c.edge-x-v**2/(7.*gain), delta=.00002)
      self.assertAlmostEqual(float(r["max_tail_margin_m"]), x+v*t+gain*t*t-c.edge-5.23, delta=.00002)
      stop = float(r["stop_margin_m"]) > 0.
      clear = float(r["max_tail_margin_m"]) > 0.
      self.assertEqual(r["constrained"] == "True", not (stop or clear))
      self.assertEqual(float(r["slack_s"]) >= 0., stop)
      if arm == "probe":
        events[r["prior"], stop, clear] += 1
      else:
        self.assertTrue(stop)
    self.assertEqual(events, {("L", False, False): 7, ("L", True, False): 4, ("P", False, True): 2})

  def test_pass_to_contact(self):
    for scene, earlier, later in (("z240_145", .13727, 8.35367), ("z300_145", 0., 4.57037)):
      c = exp.Case("nominal", 2, scene)
      base, normal, early = (self.sil[c, arm] for arm in exp.ARMS)
      self.assertEqual([r["result"] for r in (base, normal, early)], ["P", "L", "L"])
      self.assertLess(float(base["tail_s"]), 16.9)
      self.assertAlmostEqual(float(early["impact_kph"]), earlier, delta=.00001)
      self.assertAlmostEqual(float(normal["impact_kph"]), later, delta=.00001)
      self.assertTrue(float(normal["margin_pcm_m"]) > 0. > float(normal["margin_a_m"]))
      self.assertGreater(float(early["margin_a_m"]), 0.)
      if earlier == 0.:
        self.assertLess(float(early["front_s"]), float(early["stop2_s"]))
        self.assertLess(float(early["stop2_s"]), float(early["contact_s"]))
        self.assertGreater(float(early["stop2_m"]), c.edge)
      before = exp.Case("nominal", 2, scene.replace("145", "135"))
      self.assertEqual([self.sil[before, arm]["result"] for arm in exp.ARMS], ["L", "S", "S"])

  def test_half_second(self):
    for scene, positive in (("z240_145", False), ("z300_145", True)):
      c = exp.Case("nominal", 5, scene)
      fixed, delayed, early = (self.sil[c, arm] for arm in exp.ARMS)
      self.assertEqual([r["result"] for r in (fixed, delayed, early)], ["L", "L", "S"])
      self.assertEqual(float(delayed["margin_a_m"]) > 0., positive)
      self.assertLess(float(early["stop2_s"]), float(early["entry_s"]))
      self.assertAlmostEqual(float(early["stop2_m"]), 19.0509, delta=.00001)

  def test_near_miss_and_totals(self):
    c = exp.Case("slow", 2, "z240_145")
    report = self.sil[c, "delivered"]
    self.assertAlmostEqual(float(report["gap2_m"]), .00757, delta=.00001)
    self.assertGreater(float(report["stop2_s"]), float(report["entry_s"]))
    self.assertGreater(float(self.sil[c, "instant"]["gap2_m"]), 1.)
    self.assertEqual(Counter((r["prior"], r["arm"], r["result"]) for r in self.sil.values()),
                     {("L", "fixed", "L"): 11, ("L", "instant", "S"): 11, ("L", "delivered", "S"): 9,
                      ("L", "delivered", "L"): 2, ("P", "fixed", "P"): 2, ("P", "instant", "L"): 2, ("P", "delivered", "L"): 2})
