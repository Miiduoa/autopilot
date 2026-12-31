"""Offline crossing study after standstill. No detector, driver input, PCS braking or hardware.

Only the synthetic target presented to the existing desktop simulator differs
between hypotheses. Measure launches and contact from a separate truth trace.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.crossing import EDGE, PLANTS, RADIUS, START, Crossing, Track, contact_time
from openpilot.tools.corolla_sil.occlusion import FRAME_MS, OcclusionLoop, Scene, Stream, Trial
from openpilot.tools.corolla_sil.sim import Result, isolated_params

EVENT = 10.  # s after first appearance
END = 21.    # exclusive
DELAY_MS = 150
CLEAR_MARGIN = .30
CLEAR_SPAN_MS = 400
POLICIES = ("retained", "confirm", "continuous")


@dataclass(frozen=True)
class Encounter:
  name: str
  missing_ms: int = 0      # -1 means no later observations
  destination: float = 0.  # true lateral destination after the pause
  wrong_ms: int = 0        # incorrect position before any missing interval
  false_departure: bool = False

  def corrupt(self, elapsed_ms: int, obs: tuple[float, float] | None) -> tuple[float, float] | None:
    """Apply faults at capture. Never inject a target when no measurement exists."""
    if obs is None or elapsed_ms < 0:
      return obs
    if self.false_departure:
      # A synthetic wrong track that matches the visible departure exactly.
      return obs[0], min(3., ((elapsed_ms + EVENT * 1000) / 1000. - EVENT) * 1.2)
    if elapsed_ms < self.wrong_ms:
      return obs[0], 2.0
    if self.missing_ms < 0 or elapsed_ms < self.wrong_ms + self.missing_ms:
      return None
    return obs


EVENTS = (
  Encounter("visible_stay"),
  Encounter("loss_3000", 3000),
  Encounter("loss_3050", 3050),
  Encounter("loss_4000", 4000),
  Encounter("loss_5000", 5000),
  Encounter("loss_6500", 6500),
  Encounter("hidden_stay", -1),
  Encounter("visible_depart", destination=3.),
  Encounter("loss_depart", 5000, 3.),
  Encounter("hidden_depart", -1, 3.),
  Encounter("just_outside", destination=1.32),
  Encounter("wrong_200", wrong_ms=200),
  Encounter("wrong_1500", wrong_ms=1500),
  Encounter("wrong_3000", wrong_ms=3000),
  Encounter("wrong_then_hidden", -1, wrong_ms=600),
  Encounter("false_departure", false_departure=True),
)


@dataclass(frozen=True)
class Walker(Crossing):
  destination: float = 0.

  def y(self, elapsed: float) -> float:
    if elapsed < EVENT:
      return super().y(elapsed)
    return min(self.destination, (elapsed - EVENT) * self.vy)


def walker(event: Encounter) -> Walker:
  return Walker(event.name, 30, 32., y0=-3.6, vy=1.2, walk_for=3., visible_after=0., destination=event.destination)


class ClearanceTrack(Track):
  """Desktop-only hypothesis. Keep a stopped conflict until repeated observed clearance.

  No access to the pedestrian script, dropout schedule, or actual vehicle motion.
  A missing observation cannot distinguish a pedestrian still present from one gone.
  """
  def __init__(self, continuous: bool = False):
    super().__init__()
    self.continuous = continuous
    self.linked = False
    self.standstill = False
    self.remembered: tuple[float, float] | None = None
    self.since_ms: int | None = None
    self.side = 0
    self.last_ms: int | None = None

  def lead(self, now: float, observation: tuple[float, float] | None, mode: str) -> tuple[float, float] | None:
    previous = self.last
    candidate = super().lead(now, observation, mode)
    ms = round(now * 1000)
    if self.standstill and observation is not None and abs(observation[1]) <= EDGE:
      self.remembered = observation
      self.linked = True
    elif self.continuous:
      # Break the association on a gap or abrupt displacement. Reacquire
      # only after another in-path observation at standstill.
      self.linked = (self.linked and previous is not None and observation is not None and
                     round(previous[0] * 1000) == ms - FRAME_MS and abs(observation[1] - previous[2]) <= .25)
    if self.remembered is None:
      return candidate
    if not self.linked or observation is None or abs(observation[1]) <= EDGE + CLEAR_MARGIN:
      self.since_ms = None
    else:
      side = 1 if observation[1] > 0 else -1
      if self.since_ms is None or self.side != side or self.last_ms != ms - FRAME_MS:
        self.since_ms = ms
      self.side = side
      if ms - self.since_ms >= CLEAR_SPAN_MS:
        self.remembered = None
        self.since_ms = None
        return candidate
    self.last_ms = ms
    return self.remembered


class FaultStream(Stream):
  def __init__(self, event: Encounter, policy: str):
    super().__init__(DELAY_MS, "raw", None)
    if policy not in POLICIES:
      raise ValueError(policy)
    if policy != "retained":
      self.track = ClearanceTrack(continuous=policy == "continuous")
    self.event = event
    self.received: list[tuple[int, float, float]] = []

  def update(self, ms: int, obs: tuple[float, float] | None) -> tuple[float, float] | None:
    candidate = super().update(ms, self.event.corrupt(ms - round(EVENT * 1000), obs))
    last = self.track.last
    if last is not None and round(last[0] * 1000) == ms - self.delay_ms:
      self.received.append((ms, last[1], last[2]))
    return candidate


class RestartLoop(OcclusionLoop):
  def __init__(self, event: Encounter, plant: str, policy: str):
    super().__init__(Trial(Scene(walker(event), parked=False), plant, DELAY_MS))
    self.sc.duration = START + END
    self.stream = FaultStream(event, policy)

  def _engaged(self, cs) -> bool:
    if isinstance(self.stream.track, ClearanceTrack):
      self.stream.track.standstill = bool(cs.standstill)
    return super()._engaged(cs)


def run(event: Encounter, plant: str, policy: str) -> tuple[RestartLoop, Result]:
  with isolated_params():
    loop = RestartLoop(event, plant, policy)
    result = loop.run()
  c = result.cols
  if result.blocked_tx or result.can_invalid or result.safety_invalid or result.disengagements:
    raise RuntimeError(f"Invalid run: {result.summary()}")
  if not np.all(c["enabled"][result.t >= START]) or not np.all((c["accel_cmd"] >= -3.5) & (c["accel_cmd"] <= 2.)):
    raise RuntimeError("Inactive or out-of-bounds control")
  return loop, result


def first_contact(event: Encounter, t: np.ndarray, front: np.ndarray, x: float) -> float | None:
  """Split at the change of motion. Include both endpoints at the shared sample."""
  i = int(np.searchsorted(t, EVENT))
  if i == len(t) or abs(t[i] - EVENT) > 1e-9:
    raise ValueError("Missing sample at the change of motion")
  p = walker(event)
  before = Crossing(event.name, p.kph, p.gap, y0=p.y0, vy=p.vy, walk_for=p.walk_for)
  hit = contact_time(before, t[:i+1], front[:i+1], x)
  if hit is not None:
    return hit
  after = Crossing(event.name, p.kph, p.gap, y0=0., vy=p.vy, walk_for=p.destination / p.vy)
  hit = contact_time(after, t[i:] - EVENT, front[i:], x)
  return None if hit is None else EVENT + hit


def score(event: Encounter, plant: str, policy: str, loop: RestartLoop, result: Result) -> dict:
  c, t = result.cols, result.t - START
  x = loop.crossing_x
  assert x is not None
  hit = first_contact(event, t, c["x"], x)
  initial = (t >= EVENT - 1.) & (t <= EVENT)
  i = int(np.searchsorted(t, EVENT))
  start_x = c["x"][i]
  gap = x - RADIUS - start_x
  if (hit is not None and hit <= EVENT) or gap <= 0. or not np.any(initial) or np.any(c["v_true"][initial] != 0.):
    raise RuntimeError("Failed initial stop before dropout")
  if not np.all(c["lead_present"][initial]) or not np.all(c["should_stop"][initial]):
    raise RuntimeError("Failed initial stop before dropout")
  cutoff = hit if hit is not None else t[-1]
  keep = (t >= EVENT) & (t <= cutoff + 1e-9)
  elapsed = t - EVENT

  def first(mask: np.ndarray) -> float | None:
    indices = np.flatnonzero(keep & mask)
    return float(elapsed[indices[0]]) if len(indices) else None

  # Positive requests, actual motion, and appreciable displacement are different events.
  positive = first((c["acc_sent"] > 0.) & (c["cancel_req"] == 0.) & (c["pcm_cmd"] > 0.))
  moving = first(c["v_true"] > 0.)
  person = walker(event)
  exit_time = EDGE / person.vy if event.destination > EDGE else None
  occupied_end = min(cutoff, EVENT + exit_time) if exit_time is not None else cutoff
  occupied_travel = float(np.interp(occupied_end, t, c["x"]) - start_x)
  stopped_again = first((c["v_true"] == 0.) & (elapsed > moving)) if moving is not None else None
  assert isinstance(loop.stream, FaultStream)
  # Compare the measurements to truth only for scoring, never for selecting a lead.
  after = [(ms, y) for ms, _, y in loop.stream.received if EVENT * 1000 + DELAY_MS <= ms <= cutoff * 1000 + 1e-6]
  first_received = after[0][0] / 1000. - EVENT if after else None
  # The first frame at t=EVENT can still be identical in a false departure.
  # Count recovery only after the measurement fault window has ended.
  recovered = next((ms / 1000. - EVENT for ms, y in after if not event.false_departure and
                    ms >= EVENT * 1000 + DELAY_MS + event.wrong_ms and abs(y - person.y((ms - DELAY_MS) / 1000.)) < 1e-9), None)
  terminal_stop = hit is None and bool(np.all(c["v_true"][t >= END - .50] == 0.))
  return {
    "name": event.name, "plant": plant, "policy": policy, "missing_ms": event.missing_ms, "wrong_ms": event.wrong_ms,
    "false_departure": event.false_departure, "destination_m": event.destination, "initial_gap_m": float(gap), "clear_s": exit_time,
    "first_received_s": first_received, "first_correct_s": recovered, "lead_lost_s": first(c["lead_present"] == 0.),
    "stop_flag_off_s": first(c["should_stop"] == 0.), "positive_s": positive, "moved_s": moving,
    "moved_10cm_s": first(c["x"] - start_x >= .10), "moved_occupied": occupied_travel > 1e-9,
    "occupied_travel_m": occupied_travel, "restopped_s": stopped_again, "terminal_stop": terminal_stop if hit is None else None,
    "travel_m": float(np.interp(cutoff, t, c["x"]) - start_x),
    "contact_s": hit - EVENT if hit is not None else None,
    "impact_kph": float(np.interp(hit, t, c["v_true"]) * 3.6) if hit is not None else None,
    "end_gap_m": float(x - RADIUS - c["x"][-1]) if hit is None and exit_time is None else None,
    "end_kph": float(c["v_true"][-1] * 3.6) if hit is None else None,
  }


def evaluate(event: Encounter, plant: str, policy: str) -> dict:
  return score(event, plant, policy, *run(event, plant, policy))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  runs = [(event, plant, policy) for event in EVENTS for plant in PLANTS for policy in POLICIES]
  with ProcessPoolExecutor(args.jobs) as pool, args.csv.open("w", newline="") as f:
    for i, row in enumerate(pool.map(evaluate, *zip(*runs, strict=True))):
      if i == 0:
        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
      writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
