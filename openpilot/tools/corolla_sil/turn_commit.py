"""Desktop-only turn audit: does a veto arrive before the queued stopping deadline?"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path

from openpilot.tools.corolla_sil import turn_clearance as tc
from openpilot.tools.corolla_sil import turn_visibility as tv
from openpilot.tools.corolla_sil.road_eval import write

ARMS = ("follow", "single", "reserve", "early", "guard")
SCENES = ("fixed", "open", "high", "clear", "blink")


def margins(state: tv.State, speed: float, station: float) -> tuple[float, float]:
  """Stop now vs issue one more target then stop, at a conservative local line."""
  if len(state.queued) != 4 or speed not in (3., 4.):
    raise ValueError("Expected this desktop model's queue and turn speed")
  line = station - tc.RADIUS - tv.MAP_ERROR
  next_stop = tv.State(state.distance, state.speed, (*state.queued, speed))
  return state.stop_margin(line), next_stop.stop_margin(line)


def new_hit(frames, tick: int, station: float) -> bool:
  """A newly visible, not yet speed-confirmed target. Empty frames are explicit."""
  if len(frames) != 2:
    return False
  (a, old), (b, new) = frames
  return (old is None and new is not None and b - a == 2 and 3 <= tick - b <= 4
          and new + tv.ERROR + tv.MAP_ERROR >= station - 5.)


class Budget(tv.ViewGate):
  """Keep all existing denials, add a first-hit veto and/or a queued last-stop sight check."""
  def __init__(self, speed: float, arm: str, capture, report):
    if arm not in (*ARMS, "timed"):
      raise ValueError("Unknown selector")
    super().__init__(tc.ts.Motion(speed), capture, 10, speed, "follow", 10. if arm == "early" else 6., report)
    self.arm = arm
    self.checked: int | None = None
    self.wait_view = False
    self.checkpoint: tuple[int, float, float, float | None] | None = None
    self.withdrawal: tv.State | None = None
    self.reason = ""

  def snapshot(self) -> tv.State:
    return tv.State(self.motion.distance, self.motion.speed, tuple(self.motion.queue))

  def shortage(self, tick: int, station: float) -> float | None:
    """Positive if the older of two received sight estimates is insufficient at 10 m/s."""
    if len(self.recent) != 2:
      return None
    (a, _), (b, _) = self.recent
    if b - a != 2 or not 3 <= tick - b <= 4:
      return None
    sight = self.views.get(a)
    if sight is None or sight.estimate is None:
      return None
    need = tv.required(self.snapshot(), self.speed, station, sight.odometer, (tick - a) / 10., 10.)
    return need - (sight.estimate - .5)

  def reserve_veto(self, tick: int, station: float) -> bool:
    now, after = margins(self.snapshot(), self.speed, station)
    if after >= -1e-8 and not self.wait_view:
      return False
    short = self.shortage(tick, station)
    if self.checkpoint is None:
      self.checkpoint = tick, now, after, short
    self.wait_view = short is None or short > 0.
    return self.wait_view

  def act(self, tick: int, speed: float, station: float) -> str:
    # If already near the deadline at the very first grant, intervene before launch.
    if self.arm in ("reserve", "guard", "timed") and self.reserve_veto(tick, station):
      self.until = max(tick, self.until)
    return super().act(tick, speed, station)

  def receive(self, tick: int) -> None:
    station = self.station
    active = station is not None and self.allow is not None and self.motion.distance + tc.RADIUS + 1. < station
    if active and tick % 2 == 0:
      d = self.motion.distance
      self.views[tick] = tv.Sight(tick, d, self.reporter(tick, d))
    super().receive(tick)
    if not active or station is None:
      return
    if self.allow is None:
      self.reason = "pair"
    elif (new_hit(self.recent, tick, station) and (self.arm in ("single", "reserve") or
          (self.arm == "timed" and margins(self.snapshot(), self.speed, station)[0] >= 0.))):
      self.reason = "first"
    elif self.arm in ("reserve", "guard", "timed") and self.checked != self.allow:
      if not self.reserve_veto(tick, station):
        if margins(self.snapshot(), self.speed, station)[1] < -1e-8:
          self.checked = self.allow
        return
      self.reason = "sight"
    else:
      return
    self.withdrawal = self.snapshot()
    self.cancel, self.allow, self.check = tick, None, None
    self.until = tick + self.hold


def replay(speed: float, road: str, plan: str, offset: float | None, scene: str, arm: str) -> dict:
  if scene not in SCENES or (scene in ("clear", "blink") and offset is not None):
    raise ValueError("Unsupported visibility trial")
  phase = tc.ty.schedule(speed, plan, tc.PLANS[plan])
  origin = tc.ty.LINE / speed if plan == "rolling" else phase.start
  arrival = None if offset is None else origin + offset
  blink = None

  def reach(d):
    return 84 if scene in ("clear", "blink") or (scene == "open" and d >= 40.) else 48

  def report(tick, d):
    return (84 if scene == "high" else reach(d)) + (-.5, 0., .5, 0.)[tick // 2 % 4]

  def capture(tick, d):
    nonlocal blink
    if scene == "blink" and blink is None and d >= 40.2:
      blink = tick
      return d + 20.
    return tv.measure(tick, d, arrival, reach(d))

  gate = Budget(speed, arm, capture, report)
  run = tv.follow_replay(speed, road, plan, gate)
  row = run.row
  score = {} if arrival is None else tc.score(run, arrival)
  check, now, after, short = gate.checkpoint or (None, None, None, None)
  return {"scene": scene, "v": speed, "road": road, "plan": plan, "offset": offset, "arm": arm,
          "outcome": score.get("outcome", row["outcome"]), "choice_s": row["choice_s"],
          "release_s": row["release_s"], "withdraw_s": row["withdraw_s"],
          "cause": gate.reason or ("lamp" if row["withdraw_s"] is not None else ""),
          "gap_m": gate.withdrawal.stop_margin() if gate.withdrawal else None,
          "restop_s": row["restop_s"], "margin_m": row["margin_m"], "entry_s": row["entry_s"],
          "color": row["color"], "contact_s": score.get("contact_s"),
          "past_m": float(run.trace.d[-1] - tc.ty.LINE) if row["entry_s"] is not None and run.trace.v[-1] == 0. and not score.get("contact_s") else None,
          "check_s": tc.ts.seconds(check), "now_m": now, "next_m": after, "short_m": short, "blink_s": tc.ts.seconds(blink)}


def cases():
  for scene, speed, road, plan in product(SCENES, (3., 4.), tc.ty.ROADS, tc.PLANS):
    offsets = (None,) if scene in ("clear", "blink") else (None, *tc.OFFSETS)
    for offset, arm in product(offsets, ARMS):
      yield replay(speed, road, plan, offset, scene, arm)


def timed_cases():
  """Post hoc conditional first-hit test. Never changes an existing pair or light withdrawal."""
  for scene, speed, plan in product(SCENES, (3., 4.), tc.PLANS):
    for traffic in ("empty", "car"):
      if traffic == "car" and scene in ("clear", "blink"):
        continue
      offsets = tc.OFFSETS if traffic == "car" else (None,)
      trials = [replay(speed, road, plan, offset, scene, "timed") for road, offset in product(tc.ty.ROADS, offsets)]
      counts = Counter(r[key] for r in trials for key in ("outcome", "cause"))
      yield {"scene": scene, "v": speed, "plan": plan, "traffic": traffic, "n": len(trials),
             **{k: counts[k] for k in ("arrived", "signal_help", "late", "overrun", "contact", "first", "pair", "sight", "lamp")}}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--timed", action="store_true", help="Run the exploratory first-hit timing comparison")
  args = parser.parse_args()
  write(args.csv, list(timed_cases() if args.timed else cases()))


if __name__ == "__main__":
  main()
