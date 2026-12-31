"""Paired timing, first-contact and vision checks for the desktop whole-body experiment."""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_body as body, crossing_body_scene as scenes
from openpilot.tools.corolla_sil import crossing_rays as rays, crossing_rays_score as old, crossing_side_score as prior
from openpilot.tools.corolla_sil import moving_replay, moving_trace, recovery_single


def references(reports):
  return {(r["plant"], int(r["delay"]), r["scene"], r["rule"]): r for r in bound_report.read(reports/"crossing_side.csv")
          if r["scene"] in scenes.PARTS and r["rule"] in ("watch", "buffer")}


def verify15(world, delay, frames, result, flags, saved):
  truncated = replace(result, t=result.t[:1501], cols={k: v[:1501] for k, v in result.cols.items()})
  scene = world.scene
  short = replace(world, scene=replace(scene, gt=scene.gt[scene.gt[:, 0] <= 150]))
  legacy = old.measure(short, delay, [f.camera for f in frames[:151]], truncated, flags[:151])
  moving_trace.verify(legacy, saved)


def outcome(s):
  if s["contact_s"] is not None:
    return {"front": "F", "side": "L", "corner": "C", "rear": "B"}[s["contact_type"]]
  if s["passed_s"] is not None:
    return "P"
  return "S" if s["terminal_stop"] else "U"


def score(world, delay, frames, flags, result):
  end = moving_replay.score(world.scene.gt, result, -moving_replay.BUMPER)["end_s"]
  stats = old.measure(world, delay, [f.camera for f in frames], result, flags)
  front = prior.cross(result.t, result.cols["x"], rays.LINE, end)
  tail = prior.cross(result.t, result.cols["x"], rays.LINE+5.23, end)
  return {"result": outcome(stats), **{k: stats[k] for k in ("stop_s", "release_s", "restart_s", "rearm_s")},
          "front_s": front, "tail_s": tail, **{k: stats[k] for k in ("contact_s", "impact_kph", "min_m")}}


def compare(result, flags, base, control):
  diff = moving_trace.first(flags != control, 10)
  recovery_single.check_prefix(result, base, diff)
  if diff is not None and not flags[round(diff*10)]:
    raise ValueError("Earlier release than paired baseline")
  return diff


def sight(frames, flags, delay, s, rule):
  opened = s["release_s"]
  time = body.CHECKS[rule][1] if rule in body.CHECKS else None
  elapsed = s["tail_s"]-opened if opened is not None and s["tail_s"] is not None else None
  idx = None if opened is None else round(opened*10)-delay
  field = body.CHECKS[rule][0] if rule in body.CHECKS else None
  need = body.required(rule, delay) if time else None
  seen = None if idx is None or field is None else getattr(frames[idx], field)
  if seen is not None and not seen > need:
    raise ValueError("Released without enough support")
  if time and s["front_s"] is not None and not np.any(~flags):
    raise ValueError("Unexpected crossing")
  return {"need_m": need, "seen_m": seen, "travel_s": elapsed}


def tables(batches, reports):
  saved = references(reports)
  rows, detail = [], []
  number = 0
  for plant, delay, archive, tests in batches:
    models = {(name, rule): (archive[idx][0], flags) for name, rule, idx, _, flags in tests}
    originals = {name: frames for name, rule, _, frames, _ in tests if rule == "watch"}
    worlds = {name: scenes.Sensor(name).world for name in scenes.cases()}
    for name, rule, idx, frames, flags in tests:
      result = archive[idx][0]
      source = "watch" if rule in ("image", "watch", "buffer") else "buffer"
      diff = compare(result, flags, *models[name, source])
      if name.startswith("x"):
        endpoint, _ = map(int, name[1:].split("_"))
        k = 10*(51+endpoint//15+delay)
        control, prior_flags = models[f"x{endpoint}_0", rule]
        np.testing.assert_array_equal(flags[:k//10], prior_flags[:k//10])
        recovery_single.check_prefix(result, control, k*.01)
      world = worlds[name]
      if name in scenes.PARTS and rule in ("watch", "buffer"):
        verify15(world, delay, frames, result, flags, saved.pop((plant, delay, name, rule)))
      s = score(world, delay, frames, flags, result)
      diag = sight(frames, flags, delay, s, rule)
      cols = {"plant": plant, "delay": delay, "scene": name, "rule": rule, "run": idx+number+1}
      rows.append({**cols, **s})
      if not name.startswith("x") or name.endswith("_0"):
        # Compare scope at the first original release sample on the unmodified camera trajectory.
        _, original = models[name, "watch"]
        sample = np.flatnonzero(original[:-1] & ~original[1:])
        obs = None if not len(sample) else originals[name][sample[0]+1-delay]
        detail.append({**cols, "diff_s": diff, **diag,
                       **{k: getattr(obs, k) if obs else None for k in ("image", "low", "short", "long")}})
    number += len(archive)
  if saved:
    raise ValueError("Reference omitted")
  return {"crossing_body": rows, "crossing_body_sight": detail}
