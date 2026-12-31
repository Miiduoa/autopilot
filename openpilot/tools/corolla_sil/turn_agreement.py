"""Desktop left-turn study with asynchronous synthetic direction-specific countdown displays."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
from itertools import product
from math import ceil
from pathlib import Path
from unittest.mock import patch

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_remaining as tr
from openpilot.tools.corolla_sil.road_eval import write

ARMS = ("radio", "match", "both")
EXTRA = ("padding", "settle")
MAIN = ("ok", "bias", "turn")
SHORT = (*MAIN, "alias", "slow", "shared")
FAULTS = ("alias", "only", "double", "bad", "stale", "blink", "ghost")
WRONG = ("turn", "alias", "only", "double")
CUTS = {f"cut{cs}": ("long", cs / 100.) for cs in (250, 275, 300, 325)}


@dataclass(frozen=True)
class Lamp:
  station: float
  direction: str
  seconds: int
  trusted: bool


@dataclass(frozen=True)
class Panel:
  stamp: int
  lamps: tuple[Lamp, ...]


def interval(frames, tick: int, station: float) -> tuple[int, int] | None:
  """Intersect two whole-second readings in a common clock measured in 100 ms ticks."""
  if len(frames) != 2:
    return None
  a, b = frames
  if b.stamp - a.stamp != 3 or not 2 <= tick - b.stamp <= 4:
    return None
  selected = []
  for frame in frames:
    local = [m for m in frame.lamps if m.direction == "left" and abs(m.station - station) <= 2.]
    if len(local) != 1 or not local[0].trusted or local[0].seconds <= 0:
      return None
    selected.append(local[0])
  if abs(selected[0].station - selected[1].station) > 1.:
    return None
  ends = [f.stamp + m.seconds * 10 for f, m in zip(frames, selected, strict=True)]
  lo, hi = max(ends) - 10, min(ends)
  return (lo, hi) if lo < hi else None


def status(arm: str, projected: int, radio: int, display: tuple[int, int] | None) -> str:
  if arm == "radio":
    return "pass"
  if display is None:
    return "missing"
  lo, hi = display
  if arm == "match" and not lo <= radio <= hi:
    return "conflict"
  return "pass" if lo > projected and radio > projected else "short"


class Agreement(tr.Restart):
  """Additive veto on a restart already accepted by the entire previous selector."""
  def __init__(self, speed, capture, report, arm):
    super().__init__(speed, capture, report, "clock", settle=arm == "settle")
    self.comparison = arm
    self.frames: deque[Panel] = deque(maxlen=2)
    self.first: tuple[int, str, tuple[int, int] | None] | None = None

  def act(self, tick: int, speed: float, station: float) -> str:
    stop, release, predicted = self.stop, self.release, self.predicted
    action = super().act(tick, speed, station)
    if action != "go" or stop is None:
      return action
    assert self.predicted is not None
    bound = tr.countdown(self.radio, tick)
    assert bound is not None
    visible = interval(self.frames, tick, station)
    reason = status(self.comparison, self.predicted, bound, visible)
    if self.comparison == "padding" and visible is not None and visible[0] <= self.predicted + 7:
      reason = "short"
    if self.first is None or (self.first[2] is None and visible is not None):
      self.first = tick, reason, visible
    if reason == "pass":
      return action
    self.stop, self.release, self.predicted = stop, release, predicted
    self.allow, self.check = None, None
    return "handoff" if tick - stop >= 60 else "brake"

  def receive(self, tick: int) -> None:
    super().receive(tick)
    if (self.comparison != "radio" and self.station is not None and self.allow is not None and self.allow == self.release
        and self.motion.distance + tc.RADIUS + 1. < self.station):
      assert self.predicted is not None
      # Original radio gate has checked the latest packet already.
      msg = self.radio[-1]
      evidence = interval(self.frames, tick, self.station)
      reason = status(self.comparison, self.predicted, msg.stamp + msg.left, evidence)
      if reason != "pass":
        self.reason = reason
        self.withdrawal = self.snapshot()
        self.cancel, self.allow, self.check = tick, None, None
        self.until = tick + self.hold


def observe(stamp: int, d: float, start: float, scheduled: float, fault: str) -> Panel:
  """World only. Two same-station displays plus a farther left-turn decoy."""
  if stamp < 1 or stamp % 3 != 1:
    raise ValueError("Panel clock")
  t = stamp / 10.
  ahead = tc.CORNER - d
  focus = d + round(2. * (ahead + (.25, -.2, .12, -.28)[stamp // 3 % 4])) / 2.
  left_end = start + 6. if fault == "shared" and t < start + 1.5 else scheduled

  def display(end):
    return max(0, ceil(end - t - 1e-8)) if t >= start else 0

  lamps = []
  if 3. <= ahead <= 32.:
    wrong = fault in ("alias", "double")
    lamps.append(Lamp(focus, "left" if wrong else "straight", display(scheduled + 3.), True))
    if fault not in ("alias", "only"):
      credible = fault != "bad" and not (fault == "blink" and start + 1.5 <= t < start + 1.8)
      lamps.append(Lamp(focus, "left", display(left_end), credible))
  if 3. <= ahead + 12. <= 32.:
    lamps.append(Lamp(focus + 12., "left", display(scheduled + 5.), True))
  return Panel(stamp, tuple(lamps))


def replay(v: float, road: str, scene: str, offset: float | None, fault: str, arm: str) -> dict:
  if arm not in (*ARMS, *EXTRA) or fault not in (*SHORT, *FAULTS):
    raise ValueError("Unknown trial")
  plan, duration = tr.SCHEDULES[scene]
  start = tc.ty.schedule(v, plan, tc.PLANS[plan]).start
  end = (start if plan == "long" else tc.ty.LINE / v) + duration
  source = "slow" if fault == "shared" else fault if fault in ("bias", "slow", "ghost") else "valid"
  send = tr.broadcast
  gates = []

  def transmitter(stamp, begins, scheduled, kind):
    return send(stamp, begins, scheduled + (3. if fault in WRONG else 0.), kind)

  def factory(speed, capture, report, policy, settle):
    if policy != "clock" or settle:
      raise ValueError("Expected the original radio check")
    gate = Agreement(speed, capture, report, arm)
    receive = gate.receive
    pending = deque()

    def deliver(tick):
      if tick % 3 == 1:
        panel = observe(tick, gate.motion.distance, start, end, fault)
        pending.append((tick + (6 if fault == "stale" else 2), panel))
      while pending and pending[0][0] <= tick:
        gate.frames.append(pending.popleft()[1])
      receive(tick)

    gate.receive = deliver
    gates.append(gate)
    return gate

  with patch.object(tr, "Restart", factory), patch.object(tr, "broadcast", transmitter):
    row = tr.replay(v, road, scene, offset, source)
  gate, = gates
  probe, reason, shown = gate.first or (None, "", None)
  low, high = shown or (None, None)
  return {"scene": scene, "v": v, "road": road, "offset": offset, "fault": fault, "arm": arm,
          **{k: row[k] for k in ("outcome", "end_s", "try_s", "need_s", "bound_s")},
          "probe_s": tc.ts.seconds(probe), "lo_s": tc.ts.seconds(low), "hi_s": tc.ts.seconds(high), "first": reason,
          **{k: row[k] for k in ("release_s", "withdraw_s", "cause", "margin_m", "entry_s", "color", "contact_s", "past_m")}}


def cases(arms=ARMS):
  for scene, v, road in product(("rolling", "long", "brief"), (3., 4.), tc.ty.ROADS):
    offsets = tr.SUBSET if scene == "brief" else (None, *tc.OFFSETS)
    for offset in offsets:
      faults = SHORT if scene == "brief" else (*MAIN, *FAULTS) if scene == "long" and offset is None else MAIN
      for fault, arm in product(faults, arms):
        yield replay(v, road, scene, offset, fault, arm)


def shifted():
  """Empty-road sensitivity test after observing a stop exactly on the boundary."""
  with patch.dict(tr.SCHEDULES, CUTS):
    for scene, speed, road, arm in product(CUTS, (3., 4.), tc.ty.ROADS, (*ARMS, *EXTRA)):
      yield replay(speed, road, scene, None, "alias", arm)


def extra_cases():
  """Post hoc release-only restrictions, with unchanged rechecks."""
  groups: dict[tuple, Counter] = {}
  for runs in (cases(EXTRA), shifted()):
    for row in runs:
      key = (row["scene"], row["fault"], row["arm"], "empty" if row["offset"] is None else "car")
      group = groups.setdefault(key, Counter())
      group["n"] += 1
      group[row["outcome"]] += 1
      group["released"] += int(row["release_s"] is not None)
  for key, counts in groups.items():
    yield {**dict(zip(("scene", "fault", "arm", "traffic"), key, strict=True)),
           **{field: counts[field] for field in ("n", "released", "arrived", "signal_help", "overrun", "late", "contact")}}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--extra", action="store_true", help="Additional conservative release comparisons")
  args = parser.parse_args()
  write(args.csv, list(extra_cases() if args.extra else cases()))


if __name__ == "__main__":
  main()
