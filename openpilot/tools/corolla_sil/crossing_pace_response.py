"""Observe the first few decisions in the six residual late crossings and three false returns."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_pace as study, crossing_pace_envelope as envelope
from openpilot.tools.corolla_sil import crossing_pace_late as late, crossing_pace_score as score, crossing_pace_window as window
from openpilot.tools.corolla_sil import crossing_side_score, moving_replay as replay, moving_trace, recovery_single

EVENTS = ((240, 180), (540, 210), (900, 220))


def close_forecast(item, x, speed, accel):
  """Stress input for the desktop-only synthetic model. Keep its existing stop flag and saturation."""
  predicted, stop = study.action(item, x, speed, accel)
  if item.line is not None and item.line > 18. and item.line-x < 1. and speed > .5:
    predicted = min(predicted, -3.)
  return predicted, stop


def scene(cm, start, speed, cache):
  if speed:
    return late.Extended(cm, start, speed, cache)
  control = late.Extended(cm, 0, 0., cache)
  moving = late.Extended(cm, start, 1.5, cache)
  control.geometry[start+1] = moving.geometry[start+1]
  return control


def trials():
  archives = {"roll": [], "close": []}
  cache, cases = {}, {}
  for cm, start in EVENTS:
    for speed in (1.5, 3., 0.):
      source = scene(cm, start, speed, cache)
      for label, forecast in (("roll", study.action), ("close", close_forecast)):
        group = archives[label]
        found = study.lookup(source, "roll", 2, group)
        if found is None:
          live, trace = study.run(source, "nominal", "roll", 2, forecast=forecast)
          idx = len(group)
          group.append(trace)
        else:
          idx, live = found
        trace = group[idx]
        np.testing.assert_array_equal(trace[0].cols["x"][::5], live.x)
        score.audit("roll", 2, trace, live.frames, live.sent)
        cases[cm, speed, label] = idx, live.frames, live.sent
        print(cm, start, speed, label, idx+1, flush=True)
  return archives, cases

def earliest_loss(result, receipt, edge):
  """First sample where even optimistic braking after the fixed delay would pass the near edge."""
  c = result.cols
  for i in range(receipt, receipt+120):
    j = window.first_effect(result, "nominal", i)
    low, _ = envelope.distances(replay.PLANTS["nominal"], float(c["v_true"][j]), float(c["a_true"][j]), 0, len(result.t)-1-j)
    if c["x"][j]+low > edge+1e-8:
      return i/100.
  return None


def summarize(result, inputs, source, forecast, cm, start, speed):
  t, c = result.t, result.cols
  edge = 18.+cm/100.
  stats = replay.score(source.scene.gt, result, -replay.BUMPER)
  end = stats["end_s"]
  code = score.base.outcome(stats, edge)
  receipt = 10*(start+3)
  tick = receipt//5
  if any(r.line is not None and r.line > 18. for r in inputs[:tick]) or inputs[tick].line != edge:
    raise ValueError("Unexpected first use")
  active = (t >= receipt/100.-1e-9) & (t <= end+1e-9)

  def first(mask):
    return moving_trace.first(active & mask, 100)

  def request(j):
    return forecast(inputs[j], *(c[k][j*5] for k in ("x", "vEgo", "aEgo")))

  initial = request(tick)
  values = range(tick, min(len(inputs), int(end*20.+1e-7)+1))
  released = next((j/20. for j in values if inputs[j].line is None), None)
  flag = next((j/20. for j in values if request(j)[1]), None)
  front = crossing_side_score.cross(t, c["x"], edge, end)
  loss = earliest_loss(result, receipt, edge)
  if loss is not None and loss > end:
    raise ValueError("Late scoring")
  if speed and code not in ("F", "L") and front is None and loss is not None:
    raise ValueError("Unexpected stop")
  return {"use_s": receipt/100., "ahead_m": edge-float(c["x"][receipt]), "speed_mps": float(c["v_true"][receipt]),
          "vEgo": float(c["vEgo"][receipt]), "forecast": float(initial[0]), "model_stop_s": flag,
          "target_s": first(c["a_target"] <= -.1), "request_s": first(c["accel_cmd"] <= -.1),
          "pcm_s": first((c["acc_sent"] > 0.) & (c["pcm_cmd"] <= -.1)), "deceleration_s": first(c["a_true"] <= -.1),
          "loss_s": loss, "peak_decel": float(-min(0., c["a_true"][active].min())), "front_s": front, "release_s": released,
          "tail_s": crossing_side_score.cross(t, c["x"], edge+5.23, end), "result": code, "contact_s": stats["contact_s"],
          "impact_kph": stats["impact_kph"], "end_m": stats["advanced_m"]}


def table(batch, root):
  archives, cases = batch
  evidence = {(int(r["cm"]), float(r["start"]), float(r["mps"])): r
              for r in envelope.bound_report.read(root/"crossing_pace_late.csv") if r["start"] and r["mode"] == "roll"}
  rows = []
  for cm, start in EVENTS:
    for speed in (1.5, 3., 0.):
      source = scene(cm, start, speed, {})
      ordinary = None
      for label, forecast in (("roll", study.action), ("close", close_forecast)):
        idx, frames, sent = cases[cm, speed, label]
        result, inputs = archives[label][idx]
        live = study.Live(source, "roll", 2)
        for i, x in enumerate(result.cols["x"][::5]):
          live.at(i, x)
        if (frames, sent, inputs) != (live.frames, live.sent, live.inputs):
          raise ValueError("Inputs do not match this history")
        if ordinary is None:
          ordinary = result
        else:
          recovery_single.check_prefix(result, ordinary, (start+3)/10.)
        entry = summarize(result, inputs, source, forecast, cm, start, speed)
        if speed and label == "roll":
          old = evidence[cm, start/10., speed]
          moving_trace.verify({k: v for k, v in entry.items() if k in old}, old)
        if not speed:
          _, walking, _ = cases[cm, 1.5, label]
          if frames[:start+2] != walking[:start+2]:
            raise ValueError("Single moving frame differed")
        rows.append({"cm": cm, "start": start/10., "mps": speed, "mode": label, "run": idx+1, **entry})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows = table(trials(), args.reports)
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_pace_response.csv", rows)


if __name__ == "__main__":
  main()
