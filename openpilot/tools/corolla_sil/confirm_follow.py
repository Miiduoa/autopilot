"""Offline follower response to two consecutive false inward observations, using the published SIL scene schedule."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, confirm_follow_rear as rear
from openpilot.tools.corolla_sil import crossing_passage_confirm as prior, moving_trace


def references(root):
  refs = {}
  for r in bound_report.read(root/"crossing_passage_confirm.csv"):
    if r["kind"] != "two":
      continue
    key = (r["plant"], int(r["delay"])), int(r["cm"]), r["group"], r["mode"]
    if key in refs:
      raise ValueError("Duplicate two-frame trial")
    refs[key] = r
  if len(refs) != 48:
    raise ValueError("Expected 24 pairs")
  return refs


def subset(pair, refs):
  """Only the previously published scenario onset is used to set up the SIL. No result informs its decisions."""
  cases, cache, old, changed = {}, {}, [], []
  for cm in prior.study.CM:
    for tag in ("fixed", "aligned"):
      start = round(10.*float(refs[pair, cm, tag, "margin"]["start"]))
      source = prior.study.scene(cm, start, "two", cache)
      index, baseline = prior.margin.obtain(source, pair, old)
      live, trace, number = prior.replay(source, pair, old[index], changed)
      cases[cm, tag, start, "two"] = number, old[index], baseline.frames, baseline.sent, trace, live.frames, live.sent
  return pair, cases


def front_trials(batch, refs):
  pair, cases = batch
  for cm in prior.study.CM:
    for tag in ("fixed", "aligned"):
      start = round(10.*float(refs[pair, cm, tag, "margin"]["start"]))
      settings = cases[cm, tag, start, "two"]
      rows = prior.outcome(cm, tag, start, "two", pair, settings, {})
      for row in rows:
        previous = refs[pair, cm, tag, row["mode"]]
        # The independently generated subset has its own run numbers.
        if row.keys() != previous.keys() or bool(row["new_run"]) != bool(int(previous["new_run"] or 0)):
          raise ValueError("Unexpected response record")
        moving_trace.verify({k: v for k, v in row.items() if k != "new_run"}, previous)
      base, trial = rows
      change = trial["changed_s"]
      if (change is None or change != trial["proof_s"] or abs(change-trial["receipt_s"]-.1) > 1e-8
          or any(r["contact_s"] is not None or r["result"] != "P" for r in rows)):
        raise ValueError("Expected paired, complete two-frame passages")
      results = [settings[i][0] for i in (1, 4)]
      leads = [r.cols["v_true"] for r in results]
      for result, v in zip(results, leads, strict=True):
        np.testing.assert_allclose(rear.old.driver.distance(v), result.cols["x"], rtol=0., atol=1e-10)
        if v[0] != 20./3.6 or len(v) != 3501:
          raise ValueError("Unexpected starting speed or clock")
      if base["stop2_s"] is not None or not change < trial["stop2_s"] < trial["go2_s"] < trial["tail_s"]:
        raise ValueError("Unexpected stop timing")
      key = {"plant": pair[0], "delay": pair[1], "cm": cm, "phase": tag}
      timing = {"start_s": trial["start"], "receipt_s": trial["receipt_s"], "change_s": change,
                "stop2_s": trial["stop2_s"], "go2_s": trial["go2_s"], "pause_s": trial["go2_s"]-trial["stop2_s"],
                "margin_tail_s": base["tail_s"], "confirm_tail_s": trial["tail_s"], "extra_s": trial["tail_s"]-base["tail_s"],
                "margin_peak": base["decel"], "confirm_peak": trial["decel"]}
      yield key, timing, leads


def summary(rows):
  """Paired braking costs are only averaged over histories without contact in either forecast."""
  clean = [r for r in rows if r["event"] == "clear"]
  counts = {name: sum(r["event"] == code for r in rows) for name, code in
            (("early", "early"), ("both", "margin+confirm"), ("margin_only", "margin"), ("confirm_only", "confirm"), ("clear", "clear"))}
  if sum(counts.values()) != len(rows):
    raise ValueError("Unknown rear event")
  metrics = {}
  for suffix in ("peak", "loss", "brake_s"):
    differences = [r["confirm_"+suffix]-r["margin_"+suffix] for r in clean]
    metrics[suffix+"_up"] = sum(d >= .1-1e-10 for d in differences)
    metrics[suffix+"_down"] = sum(d <= -.1+1e-10 for d in differences)
    metrics[suffix+"_mean"] = sum(differences)/len(clean) if clean else None
  return {**counts, **metrics, "new_stop": sum(not r["margin_stops"] and r["confirm_stops"] > 0 for r in clean),
          "lost_stop": sum(r["margin_stops"] > 0 and not r["confirm_stops"] for r in clean),
          "closer": sum(r["margin_min_m"]-r["confirm_min_m"] >= .01 for r in clean),
          "min_m": min((r["confirm_min_m"] for r in clean), default=None)}


def matched(rows, speed):
  """For each gap-aware setting compare its speed-only counterpart with the same lag, cap and initial gap."""
  pairs = [(r, speed[r["lag_s"], r["cap"], r["initial_m"]]) for r in rows]
  full = [(r, s) for r, s in pairs if r["event"] == s["event"] == "clear"]
  changes = [r["confirm_peak"]-s["confirm_peak"] for r, s in full]
  return {"speed_early": sum(r["event"] == "confirm" and s["event"] == "early" for r, s in pairs),
          "only_feedback": sum(r["event"] == "confirm" and s["event"] == "clear" for r, s in pairs),
          "only_speed": sum(s["event"] == "confirm" and r["event"] == "clear" for r, s in pairs),
          "all_clear": len(full), "feedback_peak_up": sum(v >= .1-1e-10 for v in changes),
          "feedback_peak_down": sum(v <= -.1+1e-10 for v in changes)}


def chosen(key, trials):
  show = {s[:-1] for s, r in trials.items() if r["event"] not in ("early", "clear")}
  # Show a common 27 m scene at two limits, and a neighbour of the long-delay counterexample.
  if key["plant"] == "slow" and key["cm"] == 900 and key["phase"] == "fixed":
    show.update({("standard", 1., 2.5, 12.), ("gentle", .5, .75, 13.5), ("late", 2.75, 1.5, 18.)})
  # Preserve both extrema in the standard-grid comparison of post-confirmation braking peaks.
  if key["plant"] == "nominal" and key["delay"] == 5 and key["cm"] == 900:
    show.add(("standard", 1., 1.5, 18.) if key["phase"] == "fixed" else ("standard", 2., 4., 18.))
  return show


def timeline(records, change, end):
  """Paired half-second samples with exact breakpoints. Never extrapolate through a contact."""
  times = sorted({i/2. for i in range(int(2*end)+1)} | {change, end})
  for t in times:
    row = {"t": t}
    for alias, name in zip(rear.ALIASES, rear.NAMES, strict=True):
      v, w, g = records[alias]
      axis = np.arange(len(v))*rear.DT
      row[name+"_front"] = float(np.interp(t, axis, v))
      row[name+"_rear"] = float(np.interp(t, axis, w))
      row[name+"_gap"] = max(0., rear.old.prior.at(v, w, g, t))
    yield row


def tables(key, timing, leads, out):
  trials, paths = {}, {}
  for setting, info, records in rear.project(leads, timing["change_s"], key["cm"]):
    trials[setting], paths[setting] = info, records
  out[""].append({**key, **timing})
  for group in ("standard", "gentle", "late"):
    speed = {s[1:4]: r for s, r in trials.items() if s[0] == group and s[4] == 0.}
    for target in (0., 1.5, .5):
      rows = [r for s, r in trials.items() if (s[0], s[4]) == (group, target)]
      if rows:
        comparison = matched(rows, speed)
        out["_grid"].append({**key, "group": group, "target_m": target, **summary(rows),
                             **{k: v if target else None for k, v in comparison.items()}})
  selected = chosen(key, trials)
  for setting, r in trials.items():
    if setting[:-1] not in selected:
      continue
    records = paths[setting]
    rear.check(records, setting, timing["change_s"], r)
    out["_examples"].append({**key, **r})
    if (key["plant"], key["cm"], key["phase"]) == ("slow", 900, "fixed") and (key["delay"], setting) in (
        (2, ("late", 2.5, 2.5, 13.5, .5)), (5, ("late", 3., 1.5, 18., 1.5))):
      for sample in timeline(records, timing["change_s"], r["cut_s"]):
        out["_trace"].append({**key, "lag_s": setting[1], "cap": setting[2], "initial_m": setting[3], "target_m": setting[4], **sample})


def write(batches, refs, directory):
  out = {"": [], "_grid": [], "_examples": [], "_trace": []}
  for pair, batch in zip(prior.study.PAIRS, batches, strict=True):
    if batch[0] != pair:
      raise ValueError("Unexpected trajectory order")
    for key, timing, leads in front_trials(batch, refs):
      tables(key, timing, leads, out)
      print(key, flush=True)
  directory.mkdir(exist_ok=True, parents=True)
  for suffix, rows in out.items():
    moving_trace.write(directory/f"confirm_follow{suffix}.csv", rows)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  refs = references(args.reports)
  write((subset(pair, refs) for pair in prior.study.PAIRS), refs, args.out)


if __name__ == "__main__":
  main()
