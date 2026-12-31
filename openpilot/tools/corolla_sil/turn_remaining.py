"""Desktop restart audit. Only synthetic signal broadcasts can describe scheduled green time."""
import argparse
from collections import deque
from dataclasses import dataclass
from itertools import product
from math import floor
from pathlib import Path
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_commit as cm
from openpilot.tools.corolla_sil import turn_visibility as tv
from openpilot.tools.corolla_sil.road_eval import write

# All times consumed by a selector are in 100 ms ticks.
SCHEDULES = {"rolling": ("rolling", 3.), "long": ("long", 6.), "brief": ("long", 2.25),
             "middle": ("long", 4.), "extra": ("rolling", 5.)}
PRIMARY = ("base", "hold", "edge", "valid", "bias", "old", "bad", "valid_wait")
SHORT = ("base", "edge", "valid", "bias", "plan", "soon", "slow", "slow_wait", "valid_wait")
SUBSET = (None, 0., 1.5, 2.5, 10.)


@dataclass(frozen=True)
class Message:
  stamp: int
  left: int
  trusted: bool


def countdown(messages, tick: int) -> int | None:
  """Reconstruct a lower bound for the scheduled end from two fresh, consistent packets."""
  if len(messages) != 2:
    return None
  a, b = messages
  if (not a.trusted or not b.trusted or b.stamp - a.stamp != 2 or not 3 <= tick - b.stamp <= 4
      or a.stamp + a.left != b.stamp + b.left or b.left <= 0):
    return None
  return b.stamp + b.left


def entry_ticks(state: tv.State, target: float, station: float) -> int:
  """Project a release with the actual pending queue to the farthest estimated line."""
  if target not in (3., 4.) or len(state.queued) != 4:
    raise ValueError("Unexpected virtual motion")
  d, v = state.distance, state.speed
  for i in range(100):
    requested = state.queued[i] if i < 4 else target
    after = round(v + max(-.2, min(.2, requested - v)), 8)
    d += .05 * (v + after)
    if d > station - tc.RADIUS + tv.MAP_ERROR + 1e-8:
      return i + 1
    v = after
  raise ValueError("Line outside the synthetic approach")


class Restart(cm.Budget):
  """An extra veto on an otherwise permitted restart. No access to the physical phase."""
  def __init__(self, speed, capture, report, policy: str, settle: bool = False):
    super().__init__(speed, "timed", capture, report)
    self.policy = policy
    self.radio: deque[Message] = deque(maxlen=2)
    self.edge: int | None = None
    self.tried: tuple[int, int, int | None] | None = None
    self.predicted: int | None = None
    self.settle = settle
    self.consistent: tuple[int, int] | None = None

  def receive(self, tick: int) -> None:
    super().receive(tick)
    if self.station is None:
      return
    if len(self.seen) == 2 and self.seen[-1].capture == tick - 3:
      a, b = self.seen
      old, new = ([color for d, color in frame.lamps if abs(d - self.station) <= 2.] for frame in (a, b))
      if new != [True] or b.capture - a.capture != 2:
        self.edge = None
      elif old == [False]:
        self.edge = a.capture  # last measured non-green precedes actual onset
    if (self.policy == "clock" and self.allow is not None and self.allow == self.release
        and self.motion.distance + tc.RADIUS + 1. < self.station):
      # A single revised end or lost freshness can revoke but cannot grant.
      msg = self.radio[-1]
      assert self.predicted is not None
      if not msg.trusted or not 3 <= tick - msg.stamp <= 4 or msg.stamp + msg.left <= self.predicted:
        self.reason = "clock"
        self.withdrawal = self.snapshot()
        self.cancel, self.allow, self.check = tick, None, None
        self.until = tick + self.hold

  def act(self, tick: int, speed: float, station: float) -> str:
    stop, release = self.stop, self.release
    action = super().act(tick, speed, station)
    if action != "go" or stop is None:
      self.consistent = None
      return action
    # A provisional permission has not reached the virtual vehicle. Restore
    # the existing stop and timeout if this last check vetoes it.
    need = entry_ticks(self.snapshot(), self.speed, station)
    deadline = None
    if self.policy == "edge" and self.edge is not None:
      deadline = self.edge + 40
    elif self.policy == "clock":
      deadline = countdown(self.radio, tick)
    if self.tried is None:
      self.tried = tick, need, deadline
    ready = self.policy == "base"
    if deadline is not None and deadline > tick + need:
      if self.consistent is None or self.consistent[1] != deadline:
        self.consistent = tick, deadline
      ready = not self.settle or tick - self.consistent[0] >= 10
    else:
      self.consistent = None
    if ready:
      self.consistent = None
      self.predicted = tick + need
      return action
    self.stop, self.release, self.allow, self.check = stop, release, None, None
    return "handoff" if tick - stop >= 60 else "brake"


def broadcast(stamp: int, start: float, scheduled: float, arm: str) -> Message:
  """World-side transmitter. A changed plan can arrive too late or be incorrect."""
  if stamp < 0 or stamp % 2:
    raise ValueError("Expected a 5 Hz capture")
  t = stamp / 10.
  if arm == "bias":
    scheduled += 2.
  if arm in ("plan", "soon", "slow") and (arm == "plan" or t < start + (.8 if arm == "soon" else 1.5)):
    scheduled = start + 6.
  if arm == "ghost" and t >= start + 1.5:
    scheduled = start + 2.25
  source = stamp - 6 if arm == "old" else stamp
  left = max(0, floor(scheduled * 10. + 1e-8) - source) if source / 10. >= start else 0
  return Message(source, left, arm != "bad")


def replay(v: float, road: str, scene: str, offset: float | None, arm: str) -> dict:
  if arm not in (*PRIMARY, *SHORT, "ghost", "ghost_wait"):
    raise ValueError("Unknown radio")
  plan, duration = SCHEDULES[scene]
  nominal = tc.ty.schedule(v, plan, tc.PLANS[plan])
  start = nominal.start
  end = (start if plan == "long" else tc.ty.LINE / v) + duration
  gates: list[Restart] = []

  def factory(speed, original, capture, report):
    if original != "timed":
      raise ValueError("Original visibility veto required")
    gate = Restart(speed, capture, report, arm if arm in ("base", "hold", "edge") else "clock", arm.endswith("_wait"))
    receive = gate.receive
    pending = deque()

    def deliver(tick):
      if gate.policy == "clock" and tick % 2 == 0:
        pending.append((tick + 3, broadcast(tick, start, end, arm.removesuffix("_wait"))))
      while pending and pending[0][0] <= tick:
        gate.radio.append(pending.popleft()[1])
      receive(tick)

    gate.receive = deliver
    gates.append(gate)
    return gate

  with patch.object(tc.ty, "schedule", return_value=tc.ty.Phase(start, end)), patch.object(cm, "Budget", factory):
    row = cm.replay(v, road, plan, offset, "open", "timed")
  gate, = gates
  attempt, need, bound = gate.tried or (None, None, None)
  return {"scene": scene, "v": v, "road": road, "offset": offset, "arm": arm, "outcome": row["outcome"], "end_s": end,
          "choice_s": row["choice_s"], "check_s": row["check_s"], "stop_s": tc.ts.seconds(gate.stops[0]) if gate.stops else None,
          "try_s": tc.ts.seconds(attempt), "need_s": tc.ts.seconds(need), "bound_s": tc.ts.seconds(bound),
          **{k: row[k] for k in ("release_s", "withdraw_s", "cause", "gap_m", "restop_s", "margin_m",
                                 "entry_s", "color", "contact_s", "past_m")}}


def cases():
  for scene, v, road in product(SCHEDULES, (3., 4.), tc.ty.ROADS):
    offsets = (None, *tc.OFFSETS) if scene in ("rolling", "long") else SUBSET
    if scene == "extra":
      arms = ("base", "edge", "valid", "valid_wait")
    elif scene in ("brief", "middle"):
      arms = SHORT
    else:
      arms = (*PRIMARY, "ghost", "ghost_wait") if scene == "long" else PRIMARY
    for offset, arm in product(offsets, arms):
      yield replay(v, road, scene, offset, arm)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(cases()))


if __name__ == "__main__":
  main()
