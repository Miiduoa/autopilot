"""Identical reported scenes with different physical occupants. Only for the synthetic station study."""
import numpy as np

from openpilot.tools.corolla_sil import crossing_body as body, crossing_corridor as corridor, crossing_corridor_finish as finish
from openpilot.tools.corolla_sil import crossing_station as station, crossing_station_sil as sim, moving_replay as replay, moving_trace

MODES = ("fixed", "spread", "memory", "confirmed")


class Confirmed:
  """Offer each new return immediately, remember only repeated positions. Never remove an original veto."""
  def __init__(self, delay):
    self.latest = station.Positions("spread", delay)
    self.previous: set[float] = set()
    self.history: set[float] = set()

  def step(self, sample):
    current = self.latest.step(sample)
    seen = {s for s in current if s > station.BEYOND}
    self.history.update(self.previous & seen)
    self.previous = seen
    return tuple(sorted(self.history.union(current)))


def twin(name):
  """The alternative truth moves from 11.3 to 14.5 seconds; the external sensor still reports the same stream."""
  if name not in ("flash", "echo"):
    raise ValueError("Unexpected paired trial")
  source = sim.Sensor(name, {})
  witness = corridor.Sweep("z540_113", True)
  original = witness.world.frames
  ident = [i for i in range(145, body.N) if source.raw.image[i] == original[i]]
  if ident != list(range(145, 146 if name == "flash" else 152)):
    raise ValueError("Mismatch during true observation")
  # Only the truth used in scoring changes. No re-use of GT by the renderer.
  return source, finish.Continued(witness).scene


def check_inputs(reported, result, selected, samples, sent, delay, policy):
  check = []
  for i in range(finish.END+1):
    obs = reported.capture(i, result.cols["x"][10*i])
    if obs != samples[i]:
      raise ValueError("Changed observations")
    check.append(policy.step(samples[i-delay] if i >= delay else sim.EMPTY))
  if check != sent:
    raise ValueError("A different policy requires its own trajectory")
  for i, z in enumerate(selected):
    x = result.cols["x"][i*5]
    if next((p for p in check[i//2] if p > x), None) != z:
      raise ValueError("Different selection")


def paired(batch):
  from openpilot.tools.corolla_sil.crossing_station_score import outcome, stopping

  plant, delay, archive, records = batch
  rows = []
  for name in ("flash", "echo"):
    sensor, actual = twin(name)
    for mode in MODES:
      if mode == "confirmed":
        # Hypothesis only. Require exact identity of all 251 candidate lists and 501 choices.
        comparator = "spread" if name == "flash" else "memory"
        policy = Confirmed(delay)
      else:
        comparator = mode
        policy = station.Positions(mode, delay)
      index, samples, sent = records[name, comparator]
      result, selected = archive[index]
      check_inputs(sensor, result, selected, samples, sent, delay, policy)
      arrival = moving_trace.first(np.array([v is not None and v > station.BEYOND for v in selected]))
      for condition, scene in (("clear", sensor.scene), ("hidden", actual)):
        info = replay.score(scene.gt, result, -replay.BUMPER)
        end = info["end_s"]
        if arrival is not None and arrival > end:
          raise ValueError("Post-contact intervention")
        stops = stopping(result, end)
        rows.append({"plant": plant, "delay": delay, "scene": name, "mode": mode, "truth": condition, "run": index+1,
                     "next_s": arrival, "result": outcome(info, 23.4), **stops, "contact_s": info["contact_s"],
                     "impact_kph": info["impact_kph"], "end_m": info["advanced_m"]})
  return rows
