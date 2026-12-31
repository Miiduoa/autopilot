"""Invariants for delayed side returns and their independent reconstruction."""
import unittest

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as b, crossing_inward as p, crossing_inward_noise as noise
from openpilot.tools.corolla_sil import crossing_inward_score as score, crossing_inward_sil as sim
from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_station as old


def sample(radius=None, sign=-1, line=23.4, veto=False):
  frame = old.Sample(b.Frame(rays.Evidence(count=3 if veto else 0)))
  return p.Reading(frame, () if radius is None else (p.Patch(sign, line, radius),))


class TestInward(unittest.TestCase):
  def test_same_side_votes_only(self):
    self.assertFalse(p.positions([-1., 1., 1., 5.11], [21.]*4))
    self.assertEqual(p.positions([-.5, -.4, -1., -.2], [21., 21.01, 21.07, 21.61]), (p.Patch(-1, 21., .4),))
    self.assertEqual(p.positions([2.]*3+[-3.]*3, [24.]*3+[20.]*3), (p.Patch(-1, 20., 3.), p.Patch(1, 24., 2.)))
    self.assertFalse(p.positions([0.]*5, [18.6]*5))

  def test_invalid(self):
    for x, z in (([1.], []), ([], [22.]), ([np.inf], [22.]), ([1.], [np.nan]), ([[1.]], [[22.]])):
      with self.assertRaises(ValueError):
        p.positions(x, z)
    for args in ((0, 22., 1.), (1, 18.6, .5), (-1, np.inf, 3.), (1, 23., np.nan), (-1, 23., 5.2)):
      with self.assertRaises(ValueError):
        p.Patch(*args)
    with self.assertRaises(ValueError):
      p.Monitor("bad", 2)
    with self.assertRaises(ValueError):
      p.Monitor("zone", 3)
    with self.assertRaises(ValueError):
      p.Monitor("pulse", 2).step(p.Reading(sim.EMPTY.original, sample(1.).patches*2))

  def test_range_and_reflection(self):
    left = (rays.Box(-5.1, -4.5, 24.9, 25.5, 1.7),)
    self.assertEqual(p.scan(None, 15., 0.), ())
    self.assertEqual(p.scan((), 15., 0.), ())
    self.assertEqual(p.scan(left, 3., 0.), ())
    a, = p.scan(left, 15., 0.)
    right = (rays.Box(4.5, 5.1, 24.9, 25.5, 1.7),)
    z, = p.scan(right, 15., 0.)
    self.assertEqual(a, p.Patch(-1, 23.4, z.radius))
    self.assertEqual(z.sign, 1)
    self.assertGreaterEqual(a.radius, 4.5-1e-9)
    self.assertLessEqual(a.radius, 5.1)
    self.assertFalse(old.planar(left, 15., 0.))

  def test_no_unmatched_join(self):
    for seq in ((sample(4.), sample(3.4)), (sample(4.), sample(3.8, 1)),
                (sample(4.), sample(3.8, line=23.5)), (sample(4.), sim.EMPTY, sample(3.8))):
      for mode in ("pulse", "guard"):
        gate = p.Monitor(mode, 2)
        self.assertFalse(any(gate.step(f) for f in seq))

  def test_no_early_alert(self):
    class Fixed:
      def capture(self, i, travel):
        return sample(4.5-.15*min(i, 1))

    for delay in (2, 5):
      live = sim.Live(Fixed(), "guard", delay)
      received = [live.at(i, 15.) for i in range(20)]
      self.assertEqual(received.index((23.4,)), 2*(delay+1))
      with self.assertRaises(ValueError):
        live.at(23, 15.)

  def test_expiry_and_loss(self):
    seq = [sample(4.5), sample(4.35)]+[sim.EMPTY]*12
    for mode, frames in (("spread", 0), ("zone", 2), ("pulse", 4), ("guard", 13)):
      gate = p.Monitor(mode, 2)
      decisions = [gate.step(f) for f in seq]
      self.assertEqual(decisions.count((23.4,)), frames)

  def test_release_only_on_measured_retreat(self):
    guard = p.Monitor("guard", 2)
    self.assertEqual(guard.step(sample(4.5)), ())
    self.assertEqual(guard.step(sample(4.35)), (23.4,))
    for r in (None, 3., 3.15, 3.29):
      self.assertEqual(guard.step(sample(r)), (23.4,))
    self.assertEqual(guard.step(sample(3.3)), ())

  def test_veto_never_removed(self):
    for mode in p.MODES:
      gate = p.Monitor(mode, 2)
      for i in range(20):
        message = sample(4.5-.15*i, veto=(i == 0))
        self.assertEqual(gate.step(message)[0], 18.)

  def test_random_receipt_reconstruction(self):
    rng = np.random.default_rng(41)
    seq = []
    for i in range(200):
      frame = sample()
      if i % 13:
        frame = sample(3.6+.40*float(np.sin(i*.5)), -1 if i < 120 else 1, 23.4 if i % 29 else 23.5)
      seq.append(p.Reading(old.Sample(frame.original.original, 20.4 if rng.random() < .3 else None), frame.patches))
    for delay in (2, 5):
      plans, _, _ = score.reconstruct(seq, delay)
      for mode in p.MODES:
        gate = p.Monitor(mode, delay)
        self.assertEqual([gate.step(f) for f in [sim.EMPTY]*delay+seq[:-delay]], plans[mode])

  def test_identical_input_different_truth(self):
    a, b0 = sim.Sensor("reverse", {}, {}), sim.Sensor("substitute", {}, {})
    self.assertEqual(a.raw.surface, b0.raw.surface)
    self.assertEqual(a.raw.image, b0.raw.image)
    self.assertFalse(np.array_equal(a.scene.gt, b0.scene.gt))
    self.assertEqual(a.capture(150, 18.), b0.capture(150, 18.))
    self.assertEqual(len(a.scene.gt), 502)
    self.assertGreater(abs(a.scene.gt[a.scene.gt[:, 1] == 2, 6][-1]), 1.2)
    self.assertEqual(b0.scene.gt[b0.scene.gt[:, 1] == 2, 6][-1], 0.)

  def test_faster_entrants(self):
    for name in sim.FAST:
      world = sim.create(name).world
      pts = world.scene.gt[world.scene.gt[:, 1] == 2, 6]
      self.assertAlmostEqual(max(np.abs(np.diff(pts))), .3)
      self.assertEqual(np.count_nonzero(np.diff(pts)), 16)
      self.assertAlmostEqual(pts[-1], 0.)

  def test_noisy_links(self):
    a = sample(4., line=23.4).patches
    b0 = sample(3.85, line=23.3).patches
    c = sample(3.7, line=23.4).patches
    self.assertFalse(noise.entering([a, b0], c, "bin"))
    self.assertEqual(noise.entering([a], b0, "near"), {23.3})
    self.assertFalse(noise.entering([a], b0, "two"))
    self.assertEqual(noise.entering([a, b0], c, "two"), {23.4})
    self.assertFalse(noise.entering([a, ()], c, "two"))
    with self.assertRaises(ValueError):
      noise.distort("bad", 0)


if __name__ == "__main__":
  unittest.main()
