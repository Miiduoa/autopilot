import unittest

from openpilot.tools.corolla_sil.signals import CASES, SignalMemory, evaluate


class TestSignalMemory(unittest.TestCase):
  def test_green_must_be_continuous(self):
    memory = SignalMemory()
    self.assertFalse(memory.update(.0, "unknown"))
    self.assertTrue(memory.update(.1, "red"))
    self.assertTrue(memory.update(.2, "green"))
    self.assertTrue(memory.update(.6, "green"))
    self.assertTrue(memory.update(.65, "unknown"))
    self.assertTrue(memory.update(.7, "green"))
    self.assertTrue(memory.update(1.1, "green"))
    self.assertFalse(memory.update(1.2, "green"))

  def test_observations_independent_of_true_phase(self):
    missed = next(c for c in CASES if c.name == "unseen_red")
    self.assertGreater(missed.green_at, 1.)
    self.assertEqual(missed.sample(1.), "unknown")
    self.assertEqual(missed.sample(missed.green_at), "green")
    phantom = next(c for c in CASES if c.name == "false_red_then_loss")
    self.assertEqual(phantom.green_at, 0.)
    self.assertEqual(phantom.sample(1.), "red")
    self.assertEqual(phantom.sample(1.2), "unknown")

  def test_clear_and_unseen(self):
    # Neither observation stream reports a red light. The same motion must be
    # scored against the actual light, independent of what the model believed.
    clear, missed = (evaluate(next(c for c in CASES if c.name == name), "nominal", True) for name in ("clear_green", "unseen_red"))
    self.assertTrue(clear.crossed_on_green)
    self.assertFalse(clear.red_entry)
    self.assertTrue(missed.red_entry)
    self.assertFalse(missed.crossed_on_green)
    self.assertEqual(clear.crossing_s, missed.crossing_s)
    self.assertEqual(clear.crossing_speed_kph, missed.crossing_speed_kph)

  def test_late_red_moving_at_line(self):
    late = evaluate(next(c for c in CASES if c.name == "late_red"), "nominal", False)
    self.assertTrue(late.red_entry)
    assert late.crossing_speed_kph is not None
    self.assertGreater(late.crossing_speed_kph, 0.)
    self.assertGreater(late.min_before_line_kph, 0.)

  def test_no_crossing_is_distinct_from_crossing_on_green(self):
    stopped = evaluate(next(c for c in CASES if c.name == "green_unseen"), "nominal", True)
    self.assertIsNone(stopped.crossing_s)
    self.assertIsNone(stopped.crossing_speed_kph)
    self.assertFalse(stopped.red_entry)
    self.assertFalse(stopped.crossed_on_green)
    self.assertGreater(stopped.end_gap_m, 0.)
