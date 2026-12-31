"""Paired synthetic forecasts with confirmation before near braking, never after the edge."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_passage as study, crossing_passage_close as close
from openpilot.tools.corolla_sil import crossing_passage_margin as margin, crossing_passage_score as score
from openpilot.tools.corolla_sil import crossing_passage_wait, moving_trace, recovery_single


@dataclass(frozen=True)
class Entry(margin.Entry):
  confirmed: bool


class Live(margin.Live):
  def __init__(self, source, delay):
    super().__init__(source, delay)
    self.state = study.History("twice")

  def at(self, tick, distance):
    choices = super().at(tick, distance)
    item = self.inputs[-1]
    if not isinstance(item, margin.Entry):
      raise TypeError("Missing approach observation")
    i = tick//2-self.delay
    data = self.frames[i] if tick % 2 == 0 and i >= 0 else None
    self.state.step(distance, choices, item.line, data)
    self.inputs[-1] = Entry(item.line, item.pace, item.close, item.line in self.state.qualified)
    return choices


def action(item, x, speed, accel):
  return (close.combined if item.confirmed else margin.action)(item, x, speed, accel)


def replay(source, pair, base, archive):
  """Check whether confirmation ever changes the forecast on the unchanged path."""
  live = Live(source, pair[1])
  result, before = base
  for j, item in enumerate(before):
    x, v, a = (result.cols[k][j*5] for k in ("x", "vEgo", "aEgo"))
    live.at(j, x)
    after = live.inputs[-1]
    if not isinstance(after, Entry):
      raise TypeError("Missing confirmation state")
    if margin.Entry(after.line, after.pace, after.close) != item:
      raise ValueError("Advisories differed before any possible change")
    if action(after, x, v, a) != margin.action(item, x, v, a):
      break
  else:
    return live, (result, live.inputs), 0
  candidates = [i for i, (_, steps) in enumerate(archive) if steps[:j+1] == live.inputs]
  for k in range(j+1, len(before)):
    if not candidates:
      break
    live.at(k, archive[candidates[0]][0].cols["x"][k*5])
    candidates = [i for i in candidates if archive[i][1][k] == live.inputs[k]]
  if candidates:
    idx = candidates[0]
    np.testing.assert_array_equal(archive[idx][0].cols["x"][::5], live.x)
  else:
    live, trace = margin.run(source, pair, forecast=action, observer=Live)
    idx = len(archive)
    archive.append(trace)
  return live, archive[idx], idx+1


def batch(pair, waiting, reuse=()):
  """Use exactly the previous 108 challenges and add a second false observation at two onsets."""
  old, archive, cache, rows = list(reuse), [], {}, {}
  for cm in study.CM:
    for tag, start, motion in margin.designs(pair, cm, waiting[cm][0]):
      if motion != "walk":
        continue
      for kind in ("walk", "run", "one", "two"):
        if kind == "two" and tag == "later":
          continue
        source = study.scene(cm, start, kind, cache)
        idx, prior = margin.obtain(source, pair, old)
        live, trace, number = replay(source, pair, old[idx], archive)
        rows[cm, tag, start, kind] = number, old[idx], prior.frames, prior.sent, trace, live.frames, live.sent
        print(*pair, cm, tag, start, kind, number, len(archive), flush=True)
  return pair, rows


def audit(trace, pair, frames, sent):
  """Reconstruct each confirmation directly from the three received raw frames."""
  close.compare.check(trace, pair, "margin", frames, sent)
  result, steps = trace
  delay = pair[1]
  seen, confirmed = set(), set()
  received = [{p.key: p.radius for p in frame.patches} for frame in frames]
  changed, proof = None, None
  for j, item in enumerate(steps):
    i = j//2
    x, v, a = (result.cols[k][5*j] for k in ("x", "vEgo", "aEgo"))
    active = {z for z in sent[i] if z > 18. and x < z+5.23}
    seen.intersection_update(active)
    confirmed.intersection_update(active)
    if item.line in active:
      seen.add(item.line)
    n = i-delay
    if n >= 2 and j % 2 == 0:
      first, second, third = received[n-2:n+1]
      for k in first.keys() & second.keys() & third.keys():
        z = k[1]
        if z in seen and z > x and .10-1e-9 <= first[k]-second[k] <= .5 and .10-1e-9 <= second[k]-third[k] <= .5:
          confirmed.add(z)
    if (item.line in confirmed) != item.confirmed:
      raise ValueError("Unsupported motion confirmation")
    if item.confirmed and proof is None:
      proof = j/20.
    previous, stop = margin.action(item, x, v, a)
    request, flag = action(item, x, v, a)
    allowed = item.confirmed and item.line-x < 1. and v > .5
    if flag != stop or request != (min(previous, -3.) if allowed else previous):
      raise ValueError("Unexpected synthetic forecast")
    if previous != request and changed is None:
      changed = j/20.
  return proof, changed


def outcome(cm, tag, start, kind, pair, settings, refs):
  number, old, prior_frames, prior_sent, new, frames, sent = settings
  close.compare.check(old, pair, "margin", prior_frames, prior_sent)
  proof, changed = audit(new, pair, frames, sent)
  recovery_single.check_prefix(new[0], old[0], changed)
  n = round(20*changed)+1 if changed is not None else 701
  if frames[:(n+1)//2] != prior_frames[:(n+1)//2] or sent[:(n+1)//2] != prior_sent[:(n+1)//2]:
    raise ValueError("Changed sensor history before changed prediction")
  for before, after in zip(old[1][:n], new[1][:n], strict=True):
    if before != margin.Entry(after.line, after.pace, after.close):
      raise ValueError("Early input difference")
  receipt = (start+pair[1]+1)/10.
  if (changed is None) != (number == 0) or (proof is not None and proof < receipt+.1-1e-8):
    raise ValueError("Inconsistent path or timing")
  if kind == "one" and proof is not None:
    raise ValueError("One step cannot suffice")
  source = study.scene(cm, start, kind, {})
  rows = []
  for mode, trace in (("margin", old), ("confirm", new)):
    result = trace[0]
    stats = score.timing(trace, source.scene.gt, cm, start, kind)
    end = 35. if stats["contact_s"] is None else stats["contact_s"]
    mask = (result.t >= receipt-1e-8) & (result.t <= end+1e-8)
    decel = float((-result.cols["a_true"][mask]).max(initial=0.))
    if mode == "margin" and kind != "two":
      moving_trace.verify(stats | {"decel": decel}, refs.pop((cm, tag, start, kind)))
    if mode == "confirm" and number == 0:
      for k in ("x", "v_true", "a_true", "pcm_cmd", "acc_sent", "a_target"):
        np.testing.assert_array_equal(result.cols[k], old[0].cols[k])
    rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "group": tag, "start": start/10., "kind": kind,
                 "mode": mode, "new_run": number if mode == "confirm" else None, "receipt_s": receipt,
                 "proof_s": proof if mode == "confirm" and proof is not None and proof <= end else None,
                 "changed_s": changed if mode == "confirm" and changed is not None and changed <= end else None,
                 "decel": decel, **stats})
  return rows


def table(data, root):
  pair, cases = data
  refs = {(int(r["cm"]), r["group"], round(10*float(r["start"])), r["kind"]): r
          for r in bound_report.read(root/"crossing_passage_close.csv")
          if r["mode"] == "margin" and (r["plant"], int(r["delay"])) == pair}
  if len(refs) != 27 or len(cases) != 33:
    raise ValueError("Incorrect case count")
  rows = []
  for key, settings in cases.items():
    cm, tag, start, kind = key
    if kind == "two":
      walk = cases[cm, tag, start, "walk"]
      first_diff = start+3+pair[1]
      for index in (1, 4):
        recovery_single.check_prefix(settings[index][0], walk[index][0], first_diff/10.)
        if (settings[index][1][:2*first_diff] != walk[index][1][:2*first_diff] or
            settings[index+1][:start+3] != walk[index+1][:start+3] or settings[index+2][:first_diff] != walk[index+2][:first_diff]):
          raise ValueError("Two false frames distinguishable too early")
    rows.extend(outcome(cm, tag, start, kind, pair, settings, refs))
  if refs:
    raise ValueError("Unmatched approach results")
  return rows


def run(pair):
  return batch(pair, margin.controls(pair))


def write(root, out, batches):
  rows, budgets = [], []
  for pair, data in zip(study.PAIRS, batches, strict=True):
    if pair != data[0]:
      raise ValueError("Unexpected batch")
    rows.extend(table(data, root))
    for k, settings in data[1].items():
      if k[-1] in study.WALK:
        budgets.append(crossing_passage_wait.audit(pair, k, settings))
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_passage_confirm.csv", rows)
  moving_trace.write(out/"crossing_passage_wait.csv", budgets)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  with ProcessPoolExecutor(args.jobs) as pool:
    write(args.reports, args.out, pool.map(run, study.PAIRS))


if __name__ == "__main__":
  main()
