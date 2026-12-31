"""Desktop only. Separate loss of warning, low-speed feedback and affirmative clearance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, moving_replay, moving_trace, recheck_response
from openpilot.tools.corolla_sil import parallax_guard_sil as guard

N = guard.EXTENDED
LINE = guard.LINE
# Four previous clips, first warning in each stream with at least 131 frames left, plus a late dropout.
CLIPS = (*guard.STARTS, (15, 53), (16, 3), (17, 1), (19, 1), (6, 97), (16, 78))
TARGET = (19, 730)
PLANTS = ("nominal", "slow")


@dataclass(frozen=True)
class Case:
  seq: int
  start: int
  delay: int
  plant: str
  kph: int

  def key(self, flags):
    if flags.dtype != bool or flags.shape != (N,):
      raise ValueError("Expected 131 flags")
    return (self.plant, self.kph, flags.tobytes())


def cases():
  for (seq, start), delay, plant, speed in product(CLIPS, (2, 5), PLANTS, (20, 30)):
    if speed == 20 or (seq, start) in guard.STARTS:
      yield Case(seq, start, delay, plant, speed)


def scenario(kph, n=N):
  poses = np.repeat(np.eye(4)[None], n, axis=0)
  gt = np.zeros((n, 11))
  gt[:, 0] = np.arange(n)
  gt[:, 8] = LINE + moving_replay.BUMPER + .30
  return moving_replay.Window(0, 0, n-1, kph/3.6, poses, gt, gt.copy())


def simulate(key):
  plant, kph, code = key
  flags = np.frombuffer(code, dtype=bool)
  plan = tuple((LINE,) if a else () for a in flags)
  scores, result, log = moving_replay.execute(scenario(kph, len(flags)), plan, plant)
  observed = np.array([d.line is not None for d in log])
  np.testing.assert_array_equal(observed, np.repeat(flags, 2)[:-1] & (result.cols["x"][::5] < LINE))
  return scores, result


def baseline(reports):
  rows = bound_report.read(reports/"parallax_guard_signals.csv")
  table = {int(r["seq"]): r for r in rows}
  if len(table) != len(rows):
    raise ValueError("Repeated recording")
  runs = {}
  for case in cases():
    signals = guard.schedules(table[case.seq], case.start, case.delay, length=N)
    runs[case] = (signals["hold"], signals["stamp"])
  return runs


def park(held, result):
  # First three consecutive 10 Hz low-speed reports with an active advisory after engagement.
  speed = result.cols["vEgo"][::10]
  if speed.shape != held.shape or not np.isfinite(speed).all():
    raise ValueError("Invalid speed trace")
  slow = held & (result.cols["enabled"][::10] > 0) & (np.abs(speed) <= .10)
  trigger = np.flatnonzero(slow[2:] & slow[1:-1] & slow[:-2])+2
  return None if not trigger.size else int(trigger[0])


def extend(held, start):
  gate = held.copy()
  if start is not None:
    gate[start:] = True
  return gate


def confirmed(held, raw, clear=None, *, stamps=None, required=3):
  """Count raw arrivals, never held repeats. Clearing requires consecutive new exposures."""
  n = len(raw)
  if clear is None:
    clear = np.zeros(n, bool)
  if stamps is None:
    stamps = np.arange(n)
  if (any(x.shape != (n,) or x.dtype != bool for x in (held, raw, clear)) or (raw & ~held).any()
      or stamps.shape != (n,) or not np.issubdtype(stamps.dtype, np.integer) or type(required) is not int or required < 1):
    raise ValueError("Invalid inputs")
  gate, events = held.copy(), []
  previous = -1
  since = 0
  latched = False
  streak = 0
  for i in range(n):
    if not latched and raw[i] and raw[max(since, i-9):i+1].sum() >= 3:
      latched = True
      events.append(i)
    origin = stamps[i]
    if latched and not held[i] and clear[i] and 0 <= i-origin <= 6 and origin >= 0 and origin > previous:
      streak = streak+1 if origin == previous+1 else 1
      previous = origin
      if streak == required:
        latched = False
        since = i+1
        events.append(i)
        streak = 0
    else:
      streak = 0
    gate[i] |= latched
  return gate, events


def recipes(held, raw, base):
  trigger = park(held, base)
  early = np.flatnonzero(raw)
  triple, events = confirmed(held, raw)
  yield "hold", held, []
  yield "park", extend(held, trigger), [] if trigger is None else [trigger]
  yield "three", triple, events
  yield "one", extend(held, int(early[0]) if early.size else None), early[:1].tolist()


def baseline_keys(runs):
  return dict.fromkeys(case.key(held) for case, (held, _) in runs.items())


def collect(pool, cache, keys):
  fresh = dict.fromkeys(key for key in keys if key not in cache)
  for key, output in zip(fresh, pool.map(simulate, fresh), strict=True):
    cache[key] = output
    print("SIL", len(cache), key[:2], output[0]["contact_s"], flush=True)


def proposals(runs, cache):
  for case, (held, raw) in runs.items():
    _, base = cache[case.key(held)]
    for name, flags, events in recipes(held, raw, base):
      yield case, name, flags, events


def check_prefix(base, after, held, gate):
  """A schedule change cannot change an earlier reading, command or vehicle state."""
  if (held & ~gate).any():
    raise ValueError("A warning was removed")
  ix = np.flatnonzero(held != gate)
  stop = 10*int(ix[0]) if ix.size else len(base.t)
  for k in ("enabled", "vEgo", "a_target", "pcm_cmd", "v_true", "x"):
    np.testing.assert_array_equal(base.cols[k][:stop], after.cols[k][:stop])
  return None if not ix.size else stop/100


def compare_prior(reports, runs, cache):
  """Verify the original eight-second trials plus both 13-second stop-then-hit replays."""
  for table, kph, count, frames in (("sil", 30, 8, guard.N), ("sensitivity", 20, 4, guard.N), ("extension", 20, 2, N)):
    old = bound_report.read(reports/f"parallax_guard_{table}.csv")
    refs = {}
    for r in old:
      if r["rule"] == "hold":
        case = Case(int(r["seq"]), int(r["start"]), int(r["delay"]), "nominal", kph)
        refs[case] = r
    if len(refs) != count or sum(r["rule"] == "hold" for r in old) != count:
      raise ValueError("Incomplete or repeated reference")
    for case, ref in refs.items():
      held, _ = runs[case]
      _, result = cache[case.key(held)]
      k = (frames-1)*10+1
      piece = replace(result, t=result.t[:k], cols={name: col[:k] for name, col in result.cols.items()})
      s = moving_replay.score(scenario(kph).gt[:frames], piece, -moving_replay.BUMPER)
      keys = ("stop_s", "restart_s", "contact_s", "impact_kph", "terminal_stop", "peak_decel")
      moving_trace.verify({**{k: s[k] for k in keys}, **recheck_response.deceleration(piece, s["end_s"]),
                           "active": int(held[:frames].sum()), "remain_m": LINE-s["advanced_m"],
                           "clear_end_kph": float(piece.cols["v_true"][-1]*3.6)}, ref)


def step_aside(end_s):
  """Synthetic truth only. Step laterally at 1.2 m/s from rest until clear. Edge counts as contact."""
  gt = scenario(20).gt
  gt[:, 6] = 1.2*np.clip(gt[:, 0]/10. - end_s + 1., 0., 2.)
  return gt


def metrics(scores, result):
  c = result.cols
  v = c["v_true"]
  match = scores["stop_s"]
  k = len(v) if match is None else round(match*100)
  launch = (np.arange(len(v)) >= k) & (c["acc_sent"] > 0.) & (c["pcm_cmd"] > 0.) & (result.t <= scores["end_s"]+1e-10)
  clear = moving_replay.score(step_aside(6.), result, -moving_replay.BUMPER)
  late = moving_replay.score(step_aside(10.), result, -moving_replay.BUMPER)
  for other, t in ((clear, 6.), (late, 10.)):
    if other["contact"] != (scores["contact"] and scores["contact_s"] <= t+1e-10):
      raise ValueError("Inconsistent lateral crossing")
  keys = ("wait_s", "stop_s", "restart_s", "contact_s", "impact_kph", "terminal_stop")
  return {**{k: scores[k] for k in keys}, **recheck_response.deceleration(result, scores["end_s"]),
          "remain_m": LINE-scores["advanced_m"],
          "after_stop_pcm_s": moving_trace.first(launch, 100),
          "out6_hit": clear["contact"], "out10_hit": late["contact"],
          "empty_stop_s": moving_trace.first(v == 0., 100), "empty_still_s": float((v[1:] == 0.).sum()/100),
          "empty_x_m": float(c["x"][-1]), "empty_decel": float((-c["a_true"]).max(initial=0.)),
          "empty_held": bool((v[-51:] == 0.).all())}


def evaluate(runs, cache, experiments):
  ids = {k: i+1 for i, k in enumerate(cache)}
  saved, rows = {}, []
  for case, name, gate, events in experiments:
    held, _ = runs[case]
    _, base = cache[case.key(held)]
    code = case.key(gate)
    scores, result = cache[code]
    change = check_prefix(base, result, held, gate)
    if name == "park" and park(held, result) != (events[0] if events else None):
      raise ValueError("Causal replay mismatch")
    if code not in saved:
      saved[code] = metrics(scores, result)
    rows.append({**vars(case), "rule": name, "run": ids[code], "events": "|".join(map(str, events)), "changed_s": change, **saved[code]})
  return rows


def visible(reports):
  old = {int(r["seq"]): r["stamp"] for r in bound_report.read(reports/"parallax_guard_signals.csv")}
  data = {}
  for r in bound_report.read(reports/"parallax_clear_signals.csv"):
    key = int(r["seq"])
    if key in data or key not in old or any(len(r[c]) != len(old[key]) or set(r[c])-set("01") for c in ("patch", "deep")):
      raise ValueError("Inconsistent camera signal")
    right = guard.images.offsets(len(old[key]), "blocks")
    left, _ = guard.stream.plan(right, np.zeros(len(right)), "stamp")
    patch, deep = (np.array(list(r[c])) == "1" for c in ("patch", "deep"))
    if ((deep & ~patch).any() or (patch & ((left < 0) | (np.array(list(old[key])) != "0"))).any() or patch[0]):
      raise ValueError("Contradictory clearance observations")
    data[key] = (left, patch, deep)
  if data.keys() != old.keys():
    raise ValueError("Missing recording")
  return data


def visual_rules(case, held, raw, data):
  left, patch, deep = data[case.seq]
  delay = case.delay
  window = slice(case.start, case.start+len(held)-delay)
  orig = left[window]-case.start
  stamp = np.r_[np.full(delay, -1, int), orig]
  for name, stream in (("patch", patch), ("deep", deep)):
    available = np.r_[np.zeros(delay, bool), stream[window] & (orig >= 0)]
    yield case, name, *confirmed(held, raw, available, stamps=stamp)


def inject(case, held, raw):
  # Independent hypothetical clearance reports at 10 Hz. Same reports in all truth alternatives.
  for name, onset, length in (("single", 60, 1), ("twice", 60, 2), ("burst", 60, 3), ("repeat", 60, 8),
                              ("stale", 60, 8), ("late", 80, 3), ("six", 60, 6), ("six_strict", 60, 6), ("burst_strict", 60, 3)):
    d = case.delay if name != "stale" else 7
    stamps = np.arange(N)-d
    evidence = (stamps >= onset) & (stamps < onset+length)
    if name == "repeat":
      stamps[evidence] = onset
    required = 6 if name.endswith("_strict") else 3
    yield case, name, *confirmed(held, raw, evidence, stamps=stamps, required=required)


def extensions(reports, runs):
  data = visible(reports)
  for case, (held, raw) in runs.items():
    if case.kph == 20:
      yield from visual_rules(case, held, raw, data)
      if (case.seq, case.start) == TARGET:
        yield from inject(case, held, raw)


def output(out, runs, cache, recipes, extras):
  from openpilot.tools.corolla_sil.crossing_restart_plot import chart

  out.mkdir(exist_ok=True, parents=True)
  core = evaluate(runs, cache, recipes)
  extra = evaluate(runs, cache, extras)
  moving_trace.write(out/"crossing_restart.csv", core)
  moving_trace.write(out/"crossing_restart_evidence.csv", extra)
  detail = {name: (flags, cache[case.key(flags)][1]) for case, name, flags, _ in recipes+extras if case == Case(*TARGET, 2, "nominal", 20)}
  (out/"crossing_restart.svg").write_text(chart(detail))


def main():
  from openpilot.tools.corolla_sil.crossing_restart_tail import follow

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  runs = baseline(args.reports)
  cache = {}
  extras = list(extensions(args.reports, runs))
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    collect(pool, cache, baseline_keys(runs))
    compare_prior(args.reports, runs, cache)
    core = list(proposals(runs, cache))
    for tests in (core, extras):
      collect(pool, cache, [c.key(gate) for c, _, gate, _ in tests])
    tail = list(follow(pool, args.reports, core+extras, cache))
  output(args.out, runs, cache, core, extras)
  moving_trace.write(args.out/"crossing_restart_tail.csv", tail)


if __name__ == "__main__":
  main()
