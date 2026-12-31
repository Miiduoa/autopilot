"""Audit model, plan, new decoded frames and actual motion separately. No commands are sent."""
import numpy as np

from openpilot.tools.corolla_sil import crossing_passage as study, crossing_side_score, moving_replay as replay, moving_trace


def first(t, mask, earliest, latest):
  return moving_trace.first(mask & (t >= earliest-1e-9) & (t <= latest+1e-9), 100)


def pulse(result, original, cm, receipt, end, baseline_end):
  c, before, t = result.cols, original.cols, result.t
  edge = 18.+cm/100.
  front = crossing_side_score.cross(t, c["x"], edge, end)
  tail = crossing_side_score.cross(t, c["x"], edge+study.BODY, end)
  if front is None:
    raise ValueError("Expected a passage in the original late challenges")
  common = min(end, baseline_end)
  last = min(tail, end) if tail is not None else end
  after = (t >= front-1e-9) & (t <= last+1e-9)
  turning = first(t, c["v_true"] == 0., front, last)
  positive = (c["acc_sent"] > 0.) & (c["pcm_cmd"] > 0.)
  new_pcm = (c["acc_sent"] > 0.) | (before["acc_sent"] > 0.)
  # Only time an actual movement difference while both outcomes are still observable.
  target = first(t, np.abs(c["a_target"]-before["a_target"]) > 1e-8, receipt, common)
  command = first(t, new_pcm & (c["pcm_cmd"] != before["pcm_cmd"]), receipt, common)
  physical = first(t, np.abs(c["v_true"]-before["v_true"]) > 1e-8, receipt, common)
  if physical is not None and (command is None or command >= physical):
    raise ValueError("Motion changed before a new request")
  if not after.any():
    raise ValueError("No overlap samples")
  return {"front_s": front, "new_target_s": target, "new_pcm_s": command, "new_speed_s": physical,
          "positive_s": first(t, positive, front, last), "accelerating_s": first(t, c["a_true"] > .01, front, last),
          "zero_s": turning, "min_kph": float(c["v_true"][after].min())*3.6, "tail_s": tail}


def table(batch):
  pair, traces, records = batch
  if pair != ("nominal", 2):
    raise ValueError("Expected the original late challenges")
  rows, samples = [], []
  for cm, start in zip(study.CM, study.NEAR[0], strict=True):
    for kind in ("walk", "run", "one", "two"):
      source = study.scene(cm, start, kind, {})
      baseline = traces[records[cm, "roll", start, kind, "base"][0]][0]
      gt = source.scene.gt
      end = replay.score(gt, baseline, -replay.BUMPER)["end_s"]
      for mode in study.MODES:
        idx, *_ = records[cm, "roll", start, kind, mode]
        result = traces[idx][0]
        stats = replay.score(gt, result, -replay.BUMPER)
        stop = stats["end_s"]
        timing = pulse(result, baseline, cm, (start+3)/10., stop, end)
        rows.append({"cm": cm, "kind": kind, "mode": mode, "receipt_s": (start+3)/10., **timing,
                     "contact_s": stats["contact_s"], "impact_kph": stats["impact_kph"]})
        if cm == 240:
          for j in range(10*start, min(10*start+350, round(100*stop))+1, 5):
            if j/100. > stop+1e-9:
              break
            samples.append({"kind": kind, "mode": mode, "t": j/100., "kph": 3.6*float(result.cols["v_true"][j]),
                            "past_m": float(result.cols["x"][j])-20.4})
  return rows, samples


def write(batch, out):
  rows, samples = table(batch)
  moving_trace.write(out/"crossing_passage_response.csv", rows)
  moving_trace.write(out/"crossing_passage_speed.csv", samples)
