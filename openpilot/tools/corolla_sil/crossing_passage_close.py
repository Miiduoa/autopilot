"""Desktop experiment only. Compare R42's stronger near forecast at three R43 onset times."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, crossing_passage as study, crossing_passage_compare as compare
from openpilot.tools.corolla_sil import crossing_passage_margin as margin, crossing_pace_response as earlier
from openpilot.tools.corolla_sil import moving_trace, recovery_single

MODES = ("margin", "combined")
TAGS = ("fixed", "aligned", "later")


def combined(item, x, speed, accel):
  approach, stop = margin.action(item, x, speed, accel)
  urgent, original = earlier.close_forecast(item, x, speed, accel)
  if stop != original:
    raise ValueError("Unexpected change of stopping intent")
  return min(approach, urgent), stop


def batch(pair, waiting, mode, reuse=()):
  if mode not in MODES:
    raise ValueError("Unknown comparison")
  action = margin.action if mode == "margin" else combined
  store = list(reuse) if mode == "margin" else []
  cache, indexes, traces, cases = {}, {}, [], {}
  for cm in study.CM:
    for tag, start, movement in margin.designs(pair, cm, waiting[cm][0]):
      if movement != "walk":
        continue
      for kind in ("walk", "run", "one"):
        source = study.scene(cm, start, kind, cache)
        idx, live = margin.obtain(source, pair, store, forecast=action)
        if idx not in indexes:
          indexes[idx] = len(traces)
          traces.append(store[idx])
          print(*pair, mode, len(traces), cm, tag, start, kind, flush=True)
        cases[cm, tag, start, kind] = indexes[idx], live.frames, live.sent
  return mode, traces, cases


def first_change(trace):
  """Audit the combined action against a separate expression on the same state."""
  result, inputs = trace
  first = None
  for j, item in enumerate(inputs):
    x, v, a = (result.cols[name][5*j] for name in ("x", "vEgo", "aEgo"))
    request, flag = margin.action(item, x, v, a)
    changed, stop = combined(item, x, v, a)
    near = item.line is not None and item.line > 18. and 0. < item.line-x < 1. and v > .5
    if flag != stop or changed != (min(-3., request) if near else request):
      raise ValueError("Unexpected close input")
    if changed != request and first is None:
      first = j/20.
  return first


def check_change(before, after):
  first = first_change(after)
  if first_change(before) != first:
    raise ValueError("Different first opportunity")
  compare.verify(before, after, first)
  end = len(after[1]) if first is None else round(20*first)+1
  if before[1][:end] != after[1][:end]:
    raise ValueError("Inputs differed before the first change")
  return first


def table(pair, waits, batches, root):
  data = {mode: (traces, records) for mode, traces, records in batches}
  if set(data) != set(MODES) or any(len(rows) != 27 for _, rows in data.values()):
    raise ValueError("Incomplete pair")
  references = {}
  for r in bound_report.read(root/"crossing_passage_margin.csv"):
    if (r["plant"], int(r["delay"])) != pair or r["mode"] != "margin" or r["group"] == "still":
      continue
    tag = "fixed" if r["kind"] == "one" else r["group"]
    references[int(r["cm"]), tag, round(10*float(r["start"])), r["kind"]] = r
  if len(references) != 21:
    raise ValueError("Missing approach references")
  rows = []
  for key in data["margin"][1]:
    cm, tag, start, kind = key
    if tag not in TAGS or kind not in ("walk", "run", "one"):
      raise ValueError("Unexpected challenge")
    source = study.scene(cm, start, kind, {})
    first = start+1+pair[1]
    receipt = first/10.
    wait = waits[cm]
    room = 18.+cm/100.-float(wait[0].cols["x"][10*first])
    original = None
    for mode in MODES:
      traces, records = data[mode]
      idx, frames, sent = records[key]
      trace = traces[idx]
      result, inputs = trace
      # Recheck the approach and position inputs, independently of the added close response.
      compare.check(trace, pair, "margin", frames, sent)
      recovery_single.check_prefix(result, wait[0], receipt)
      if inputs[:first*2] != wait[1][:first*2]:
        raise ValueError("Motion anticipated")
      if mode == "margin":
        original, changed = trace, None
      else:
        changed = check_change(original, trace)
        if changed is not None and changed < receipt:
          raise ValueError("Strengthened before first possible receipt")
      stats = compare.score.timing(trace, source.scene.gt, cm, start, kind)
      end = stats["contact_s"] if stats["contact_s"] is not None else 35.
      mask = (result.t >= receipt-1e-8) & (result.t <= end+1e-8)
      decel = float((-result.cols["a_true"][mask]).max(initial=0.))
      if changed is not None and changed > end:
        changed = None
      values = {"receipt_room_m": room, **stats}
      if mode == "margin" and (tag == "fixed" or kind != "one"):
        moving_trace.verify(values, references.pop(key))
      rows.append({"plant": pair[0], "delay": pair[1], "cm": cm, "group": tag, "start": start/10., "kind": kind,
                   "mode": mode, "run": idx+1, "receipt_s": receipt, "changed_s": changed, "decel": decel, **values})
  if references:
    raise ValueError("Unmatched results")
  return rows


def run(pair):
  waiting = margin.controls(pair)
  return waiting, [batch(pair, waiting, mode) for mode in MODES]


def write(root, out, batches):
  rows = []
  for pair, (waiting, groups) in zip(study.PAIRS, batches, strict=True):
    rows.extend(table(pair, waiting, groups, root))
  if len(rows) != 216:
    raise ValueError("Incomplete stress tests")
  out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(out/"crossing_passage_close.csv", rows)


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
