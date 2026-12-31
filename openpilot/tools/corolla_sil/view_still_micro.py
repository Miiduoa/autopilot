"""Scripted sensor bench, not closed loop. No controller output or external CAN."""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from openpilot.tools.corolla_sil import moving_replay, moving_trace, view_onset
from openpilot.tools.corolla_sil.view_still import Verified, Wheel


@dataclass(frozen=True)
class Motion:
  name: str
  speed: float  # mm/s, constant within each moving 10 ms slot
  phase: str = "start"
  fault: str = "clean"
  resolution: int = 10  # mm, zero means exact position

  def __post_init__(self):
    if not 0 <= self.speed <= 100 or self.phase not in ("roll", "start", "tap") or self.resolution not in (0, 10):
      raise ValueError("Invalid motion")
    if self.fault not in ("clean", "delayed", "retimed", "frozen") or (self.phase == "roll" and self.fault != "clean"):
      raise ValueError("Invalid wheel feed")

  @property
  def begin(self):
    return 0 if self.phase == "roll" else 40

  def speed_at(self, i):
    if self.phase == "roll":
      return self.speed
    return self.speed if self.begin < i <= self.begin+(2 if self.phase == "tap" else 100) else 0.

  def position(self, i):
    # Right-end velocity in slot i applies throughout (i - 1, i].
    count = max(0, i-self.begin)
    return self.speed * (min(count, 2) if self.phase == "tap" else count) / 100.

  def readout(self, i):
    mm = self.position(i)
    if self.resolution:
      mm = int(mm/self.resolution+.5) * self.resolution
    return 2. + mm/1000.

  def monitor(self, i, samples):
    if self.fault == "clean" or i <= self.begin:
      return samples[i]
    if self.fault == "frozen":
      return replace(samples[self.begin], stamp=i)
    packet = samples[i-8]  # only after the 40-slot warm-up in start/tap
    return replace(packet, stamp=i) if self.fault == "retimed" else packet


def motions():
  for phase in ("roll", "start"):
    for speed in (0., 1., 1.38, 1.39, 2., 20.):
      yield Motion(f"{phase}{speed:g}", speed, phase)
  for phase, speed in (("tap", 50.), ("start", 20.)):
    for fault in ("clean", "delayed", "retimed", "frozen"):
      if phase == "start" and fault == "clean":
        continue
      yield Motion(phase+"_"+fault, speed, phase, fault=fault)
  yield Motion("exact", 1., resolution=0)


def evaluate(motion, samples):
  """Never use true motion to choose a hold. Join truth only after each decision."""
  if len(samples) != motion.begin+101 or any(f.stamp != i or not f.valid for i, f in enumerate(samples)):
    raise ValueError("Invalid source")
  candidate = Verified()
  old = view_onset.Pending()
  log = {"pending": [], "verified": []}
  nonzero = None
  for i, packet in enumerate(samples):
    if not packet.zero(i) and nonzero is None:
      nonzero = i/100.
    candidate.observe(motion.monitor(i, samples))
    if i % 5:
      continue
    x = motion.readout(i)
    ordinary = (6.,) if not i else ()
    for key, policy in (("pending", old), ("verified", candidate)):
      out = policy.apply(ordinary, x, i >= 10)
      if i >= 10:
        if out not in ((), (6.,)):
          raise ValueError("Unexpected position")
        log[key].append((i, bool(out), motion.position(i) > motion.position(i-5)))
  for key, entries in log.items():
    after = [(i, held, moved) for i, held, moved in entries if i > motion.begin]
    errors = [i for i, held, moved in after if held and moved]
    holds = [i for i, held, _ in after if held]
    yield {"motion": motion.name, "phase": motion.phase, "speed_mm_s": motion.speed, "resolution_mm": motion.resolution,
           "fault": motion.fault, "policy": key, "wheel_mm_s": max(p.speed for p in samples)*1000., "nonzero_s": nonzero,
           "before": next((held for i, held, _ in entries if i == motion.begin), None),
           "ticks": len(after), "moved": sum(moved for _, _, moved in after), "held": len(holds), "false_still": len(errors),
           "first_error_s": errors[0]/100. if errors else None, "last_error_s": errors[-1]/100. if errors else None,
           "first_off_s": next((i/100. for i, held, _ in after if not held), None),
           "at_last_mm": motion.position(holds[-1]) if holds else None, "end_mm": motion.position(len(samples)-1)}


def run():
  with moving_replay.isolated_params():
    # Reuse the stock virtual Corolla, CAN packer and Toyota parser. Do not
    # engage, run the controls loop, or send anything to a physical interface.
    loop = moving_replay.Replay(((),)*2, 0., "slow")
    now = 0

    def read(i, speed):
      nonlocal now
      now += 10_000_000
      loop.car.plant.v = speed/1000.
      cs, _ = loop.CI.update([(now, loop.car.can_frames())])
      return Wheel.read(i, cs)

    for i in range(100):
      read(i, 0.)
    rows = []
    for motion in motions():
      packets = [read(i, motion.speed_at(i)) for i in range(motion.begin+101)]
      rows.extend(evaluate(motion, packets))
    return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"view_still_micro.csv", run())


if __name__ == "__main__":
  main()
