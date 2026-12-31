"""Re-run every unresolved 13 s crossing through 20 s, retaining the last actual receipt time."""
import numpy as np

from openpilot.tools.corolla_sil import crossing_restart as study

LONG = 201


def plans(reports, experiments, cache):
  sources = {int(r["seq"]): r for r in study.bound_report.read(reports/"parallax_guard_signals.csv")}
  data = study.visible(reports)
  for case, name, gate, _ in experiments:
    s, _ = cache[case.key(gate)]
    if s["contact"] or s["terminal_stop"]:
      continue
    source = sources[case.seq]
    n = min(LONG, len(source["stamp"])-case.start+case.delay)
    signals = study.guard.schedules(source, case.start, case.delay, length=n)
    held, raw = signals["hold"], signals["stamp"]
    choices = {"hold": held}
    for _, rule, schedule, _ in study.visual_rules(case, held, raw, data):
      choices[rule] = schedule
    if name not in choices:
      raise ValueError("Missing continuation policy")
    full = np.pad(choices[name], (0, LONG-n))
    np.testing.assert_array_equal(full[:study.N], gate)
    yield case, name, case.key(gate), (case.plant, case.kph, full.tobytes()), (n-1)/10


def follow(pool, reports, experiments, cache):
  trials = list(plans(reports, experiments, cache))
  extra = {}
  study.collect(pool, extra, [trial[3] for trial in trials])
  old_ids = {k: i+1 for i, k in enumerate(cache)}
  ids = {k: i+1 for i, k in enumerate(extra)}
  for case, name, old, new, last in trials:
    s0, base = cache[old]
    s, result = extra[new]
    for key in ("x", "v_true", "vEgo", "a_true", "a_target", "pcm_cmd", "acc_sent", "enabled"):
      np.testing.assert_array_equal(base.cols[key], result.cols[key][:len(base.t)])
    yield {**vars(case), "rule": name, "run": old_ids[old], "tail": ids[new], "last_input_s": last,
           "gap13_m": study.LINE-s0["advanced_m"], "speed13_kph": float(base.cols["v_true"][-1]*3.6),
           "contact_s": s["contact_s"], "impact_kph": s["impact_kph"], "terminal_stop": s["terminal_stop"],
           "gap20_m": study.LINE-s["advanced_m"] if not s["contact"] else None}
