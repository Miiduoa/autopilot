"""Causality and detection boundaries in the synthetic timestamp and motion studies."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import unittest

from openpilot.tools.corolla_sil import crossing_fresh as study, crossing_fresh_pause as pause, crossing_fresh_pause_score
from openpilot.tools.corolla_sil import crossing_fresh_score as score, crossing_fresh_wheel as wheel, crossing_fresh_wheel_score
from openpilot.tools.corolla_sil.test_crossing_passage_loss import sample


def header(i, cm):
  return study.Header(i % 16, 100*i, cm)


def fixture(i, cm, wheel_cm, reason="", patches=None):
  data = sample()
  if patches is not None:
    data = replace(data, patches=patches)
  return study.Frame(data.original, data.patches, not reason, header(i, cm), wheel_cm, reason, data)


class TestMetadata(unittest.TestCase):
  def test_timer_tolerance_and_counter_wrap(self):
    for rule in study.RULES:
      check = study.Check(rule)
      for i in range(33):
        self.assertEqual(check.evaluate(i, header(i, 0), 0, ()), "")
      self.assertEqual(check.evaluate(33, header(32, 0), 0, ()), "time")
      self.assertEqual(check.evaluate(34, study.Header(1, 3400, 0), 0, ()), "time")
      for j, offset in enumerate((-25, 25, 26, -26), 35):
        reason = check.evaluate(j, study.Header(j % 16, j*100+offset, 0), 0, ())
        self.assertEqual(reason, "time" if abs(offset) > 25 else "")

  def test_motion_difference_and_anchor(self):
    check = study.Check("pose")
    for i in range(8):
      self.assertFalse(check.evaluate(i, header(i, 200+i*12), i*12, ()))
    self.assertEqual(check.evaluate(8, header(8, 284), 96, ()), "")
    for i in range(9, 30):
      self.assertEqual(check.evaluate(i, header(i, 284), 97, ()), "pose")
    self.assertEqual(check.evaluate(30, header(30, 297), 97, ()), "")

  def test_same_content_is_not_proof_of_failure(self):
    regular, strict = (study.Check(rule) for rule in ("pose", "copy"))
    for i in range(40):
      self.assertFalse(regular.evaluate(i, header(i, i), i, ()))
      self.assertEqual(strict.evaluate(i, header(i, i), i, ()), "copy" if i > 12 else "")
    self.assertFalse(strict.evaluate(40, header(40, 40), 40, (1,)))

  def test_injection_preserves_current_optical(self):
    def capture(i, x):
      reading = sample()
      return replace(reading, original=replace(reading.original, optical=x, corners=20.+x))
    src = SimpleNamespace(capture=capture, scene=SimpleNamespace(end=8))
    for fault in study.FAULTS:
      channel = study.Source(src, fault, "clock", cut=2, length=3)
      frames = [channel.capture(i, float(i)) for i in range(8)]
      score.verify_filter(frames, "clock")
      for i, f in enumerate(frames):
        held = 2 <= i < 5 and fault != "clean"
        self.assertEqual(f.original.optical, float(i))
        self.assertEqual(f.received.original.corners, 21. if held else 20.+i)
        self.assertEqual(f.valid, not (held and fault == "repeat"))
        pose = 1 if held and fault in ("repeat", "retag") else i
        self.assertEqual(f.header.registered_cm, study.measure(pose, float(pose))[0].registered_cm)
      with self.assertRaises(ValueError):
        channel.capture(11, 0.)

  def test_no_information_from_future_loss(self):
    src = SimpleNamespace(capture=lambda i, x: sample(), scene=SimpleNamespace(end=8))
    full = study.Source(src, "clean", "pose", cut=3)
    held = study.Source(src, "retag", "pose", cut=3)
    for i in range(3):
      self.assertEqual(full.capture(i, i), held.capture(i, i))
    self.assertFalse(held.capture(3, 3).valid)
    self.assertTrue(full.capture(3, 3).valid)

  def test_only_observable_packets_are_scored(self):
    frames = [fixture(i, i, i, "copy" if 3 <= i < 6 else "") for i in range(10)]
    for delay in (2, 5):
      info = score.receipts(frames, delay, (4+delay)/10., "retag", 4, 7)
      self.assertEqual((info["stale"], info["miss"], info["false"]), (1, 0, 1))
      self.assertIsNone(info["resume_s"])
      info = score.receipts(frames, delay, (8+delay)/10., "retag", 4, 7)
      self.assertEqual((info["miss"], info["resume_s"]), (1, (8+delay)/10.))


class TestOdometer(unittest.TestCase):
  def test_integrates_only_current_and_past_speed(self):
    meter = wheel.Odometer(1.)
    for tick, speed in enumerate((0., 2., 2.)):
      meter.step(tick, speed)
      self.assertEqual(meter.distance, (0., 5., 15.)[tick])
    for t, speed in ((4, 3.), (3, float("inf")), (3, float("nan"))):
      with self.assertRaises(ValueError):
        meter.step(t, speed)

  def test_recovery_needs_six_consistent_positions(self):
    check = wheel.Check(True)
    frames = []
    for i in range(8):
      x = i*5
      z = x+(20 if i else 0)
      trigger = check.evaluate(i, header(i, z), x, ())
      self.assertEqual(trigger, "pose" if 1 <= i <= 5 else "")
      frames.append(fixture(i, z, x, trigger))
    self.assertEqual(crossing_fresh_wheel_score.verify(frames, True)[0], [6])
    with self.assertRaises(ValueError):
      crossing_fresh_wheel_score.verify(frames, False)

  def test_stale_registration_cannot_requalify_while_stopped(self):
    for reset in (False, True):
      sensor = wheel.Check(reset)
      sensor.evaluate(0, header(0, 0), 0, ())
      for i in range(1, 26):
        self.assertEqual(sensor.evaluate(i, header(i, 0), min(30, i*15), ()), "pose")

  def test_clock_gap_breaks_chain(self):
    sensor = wheel.Check(True)
    for i in range(12):
      h = header(i, i*10+int(i != 0)*30)
      issue = sensor.evaluate(i, header(4, 0) if i == 5 else h, i*10, ())
      self.assertEqual(issue, "" if i in (0, 11) else "time" if i == 5 else "pose")


class TestReturn(unittest.TestCase):
  def test_no_early_response_before_first_delivery(self):
    for delay in (2, 5):
      source = SimpleNamespace(capture=lambda i, d: fixture(i, 0, 0), scene=SimpleNamespace(end=7))
      live = pause.Return(source, delay)
      for j in range(2*delay+1):
        live.at(j, 1.)
        item = live.inputs[-1]
        if not isinstance(item, study.sim.Item):
          self.fail("Missing observer state")
        self.assertFalse(item.degraded)

  def test_short_gap_requires_same_side_and_motion(self):
    first = sample().patches[0]
    for change, gap in product((.05, .15, .30), (0, 1, 2, 3)):
      last = replace(first, radius=first.radius-change)
      history = [fixture(0, 0, 0, patches=(first,))]
      history.extend(fixture(i, 0, 0, patches=()) for i in range(1, gap+1))
      history.append(fixture(gap+1, 0, 0, patches=(last,)))
      self.assertEqual(crossing_fresh_pause_score.triggers(history), [gap+1] if change >= .1 and gap in (1, 2) else [])
      history[-1] = replace(history[-1], patches=(replace(last, sign=1),))
      self.assertEqual(crossing_fresh_pause_score.triggers(history), [])

  def test_pause_and_corrupted_return_change_only_intended_fields(self):
    for kind, hidden in product(pause.KINDS, (True, False)):
      scene = pause.scene(240, 180, kind, hidden, {})
      crossing_fresh_pause_score.truth(scene, 180, kind, hidden)
      gt = scene.scene.gt
      x = gt[gt[:, 1] == 2, 6]
      self.assertTrue((x[182:193] == x[182]).all())
      self.assertEqual(x[193] > x[192], kind in ("walk", "run"))
