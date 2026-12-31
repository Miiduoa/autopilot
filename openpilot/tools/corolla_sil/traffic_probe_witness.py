"""Which vehicle was later touched and was it in the two-second forecast? Post-hoc attribution only."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_probe_replay as replay
from openpilot.tools.corolla_sil.road_eval import write

CASES = ((41, "delay"), (96, "fresh"), (128, "fresh"), (167, "delay"), (201, "burst"), (212, "burst"), (315, "fresh"), (467, "delay"))


def audit(data):
  events = traffic.events(data)
  order, offsets = traffic_probe_launch.index(data)
  for number, timing in CASES:
    event = events[number-1]
    signals = traffic_probe_launch.signal(data, order, offsets, event, timing)
    warnings = signals[replay.START*2::2]
    if warnings[0]:
      raise ValueError("Warning at nudge")
    # Take the snapshot at the first subsequent warning. If none occurs, use the nudge itself.
    j = next((k for k, active in enumerate(warnings) if active), 0)
    x0 = float(data[event.anchor-20+replay.START, 4]*traffic.FT)
    origin, target = ((k-.5)*replay.SPACING for k in (event.lane, event.target))
    packet = replay.observed(data, order, offsets, event, timing, j)
    toward = traffic_probe.predict(x0, 0., target, traffic_probe.STEPS)
    x, v = toward.x[j], toward.vx[j]
    tick = j+replay.START
    sample = traffic_delay.clock(tick, timing)
    rows, _ = replay.scoring(data, order, offsets, event)
    for mode, goal in (("commit", target), ("return", origin)):
      # The predictor ignores the midpoint guard. Only the actual trajectory below applies that guard.
      prediction = traffic_probe.predict(x, v, goal, 20)
      forecast = traffic_probe.overlap(prediction, packet, .25, 1.)
      actual = traffic_probe.feedback(x0, origin, target, mode, warnings, lambda _, packet=packet: packet)
      contact = traffic_probe.overlap(actual, rows)
      actor = hit_class = lane = side = separation = matching = None
      if contact is not None:
        if len(contact.ids) != 1 or contact.time <= j*replay.DT:
          raise ValueError("Expected one strictly later contact")
        actor, = contact.ids
        step = min(int(contact.time/replay.DT), traffic_probe.STEPS)
        i, = np.flatnonzero((rows.ids == actor) & (rows.frame == step))
        u = contact.time-step*replay.DT
        lateral = actual.x[step]+u*(actual.vx[step]+.5*u*actual.ax[step])
        side = abs(rows.x[i]+u*rows.vx[i]-lateral) - .5*(rows.width[i]+traffic_probe.WIDTH)
        separation = traffic.gap(rows.y[i]+u*rows.vy[i], rows.length[i])
        if abs(max(side, separation)) > 1e-6:
          raise ValueError("First overlap not on rectangle boundary")
        f = int(data[event.anchor-20+replay.START+step, 1])
        frame = order[offsets[f]:offsets[f+1]]
        n, = frame[data[frame, 0] == actor]
        lane, hit_class = int(data[n, 13]), int(data[n, 10])
        subset = traffic_probe.Tracks(*(getattr(packet, key)[packet.ids == actor] for key in packet.__dataclass_fields__))
        matching = traffic_probe.overlap(prediction, subset, .25, 1.)
      yield {"case": number, "timing": timing, "mode": mode, "late": bool(j), "check_s": tick/10., "sample_s": sample.latest/10.,
             "origin": event.lane, "target": event.target, "first_predicted_id": "|".join(map(str, forecast.ids)) if forecast else None,
             "first_predicted_s": tick/10.+forecast.time if forecast else None,
             "return_s": (actual.switch+replay.START)/10. if actual.switch is not None else None,
             "contact_s": contact.time+replay.START/10. if contact else None, "actor": actor, "class": hit_class,
             "lane_at_sample_before_contact": lane, "side_gap_m": float(side) if side is not None else None,
             "long_gap_m": float(separation) if separation is not None else None,
             "actor_observed": bool(np.any(packet.ids == actor)) if actor is not None else None,
             "actor_predicted_s": tick/10.+matching.time if matching else None}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  write(args.csv, list(audit(ngsim.load(args.path))))


if __name__ == "__main__":
  main()
