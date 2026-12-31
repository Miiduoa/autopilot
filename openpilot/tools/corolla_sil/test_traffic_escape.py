"""Offline reserve hold experiments, causal prefixes and evidence checks."""
from collections import Counter
from dataclasses import replace
import unittest

import numpy as np

from openpilot.tools.corolla_sil import traffic_escape as model
from openpilot.tools.corolla_sil import traffic_escape_stress as stress
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_follow as follow
from openpilot.tools.corolla_sil import traffic_response as response
from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


class TestEscape(unittest.TestCase):
  def test_goals(self):
    g = gap.Neighbors(35., -4., 14., 1.)
    for mode in model.MODES:
      for invalid in (gap.Neighbors(), replace(g, front=10.), replace(g, closing=1.)):
        self.assertEqual(model.cruise(mode, invalid, 12., 12., 0.), 12.)
    self.assertEqual(model.cruise("pressure", g, 12., 12., 0.), 15.)
    self.assertEqual(model.cruise("pressure", replace(g, catching=.3), 12., 12., 0.), 12.)
    self.assertEqual(model.cruise("pressure", replace(g, rear=20.), 12., 12., 0.), 12.)
    self.assertEqual(model.cruise("follow", replace(g, rear=20., closing=-1.), 12., 12., 0.), 13.)
    self.assertAlmostEqual(model.reserve_m(g, 12., 0.)-model.reserve_m(g, 12., .3), .3*16.)
    self.assertEqual(model.cruise("brake", g, 12., 12., 0.), 15.)
    self.assertEqual(model.cruise("brake", g, 12., 12., .3), 12.)
    with self.assertRaises(ValueError):
      model.cruise("oracle", g, 12., 12., 0.)

  def test_denied_prefix_and_queue(self):
    args, _ = stress.convoy(34, 8, "delay")
    fixed = model.drive(args, "fixed")
    for mode in model.MODES[1:]:
      trial = model.drive(args, mode)
      response.verify_prefix(trial, fixed, 10, 3)
      np.testing.assert_array_equal(trial.lateral.x, fixed.lateral.x)
      self.assertLessEqual(np.max(trial.demand), 1.2)
      self.assertLessEqual(np.max(np.abs(np.diff(trial.acceleration[:-1]))), .25+1e-12)
    self.assertNotEqual(model.drive(args, "follow").acceleration[13], fixed.acceleration[13])
    broken = list(args[0])
    broken[55] = replace(broken[55], capture=56)
    with self.assertRaises(ValueError):
      model.drive((broken, *args[1:]), "pressure")

  def test_future_brake_not_known(self):
    coast, _ = stress.convoy(34, 0, "delay")
    brake, _ = stress.convoy(34, 8, "delay")
    # Brake at 25, first altered position at 26, received at 29.
    for mode in model.MODES:
      baseline, changed = model.drive(coast, mode), model.drive(brake, mode)
      response.verify_prefix(changed, baseline, 29, 3)
      self.assertFalse(np.array_equal(baseline.speed, changed.speed))

  def test_second_window_uses_correct_history(self):
    args, tracks = stress.convoy(34, 0, "delay")
    for trigger in (50, 54, 63):
      moved, _ = follow.shift(tracks, {2: trigger}, 3)
      obs, first = model.update(args[0], tracks, moved)
      self.assertEqual(first, trigger+7)
      delta = (tracks.y-moved.y)[tracks.ids == 2]
      for j, snap in enumerate(obs):
        i, = np.flatnonzero(snap.ids == 2)
        loss = delta[snap.capture] if snap.capture >= 0 else 0.
        old = delta[snap.old] if snap.old >= 0 else 0.
        self.assertAlmostEqual(args[0][j].y[i]-snap.y[i], loss)
        self.assertAlmostEqual(args[0][j].vy[i]-snap.vy[i], (loss-old)/.5)

  def test_no_rear_pressure_control(self):
    args, _ = stress.convoy(34, 0, "fresh", catching=0.)
    fixed = model.drive(args, "fixed")
    np.testing.assert_array_equal(model.drive(args, "pressure").y, fixed.y)
    self.assertGreater(model.drive(args, "follow").y[40], fixed.y[40])

  def test_stop_check_is_not_a_guarantee(self):
    args, world = stress.convoy(34, 6, "delay")
    for mode in ("fixed", "brake"):
      reference, exchange = model.solve(args, world, mode)
      short = model.score(world, args[-2], reference, exchange, model.END)
      self.assertFalse(short.contact)
      late = stress.continue_stop(args[0], reference)
      self.assertEqual(late, "O" if mode == "fixed" else "2@9.51103n")

  def test_braking_counterexample(self):
    args, world = stress.convoy(34, 8, "delay")
    for mode in model.MODES:
      reference, exchange = model.solve(args, world, mode)
      early = model.score(world, args[-2], reference, exchange, gap.COUNT)
      final = model.score(world, args[-2], reference, exchange, model.END)
      self.assertFalse(early.contact)
      self.assertFalse(exchange.actions)
      self.assertEqual(final.contact, mode != "fixed")


def count(r, code):
  ego, ref, pair = r[code], r[code+"_ref"], r[code+"_pair"]
  return Counter(requests=1, orig=int("@" in ref), contact=int("@" in ego), added_pair=int(bool(pair)),
                 union=int("@" in ego or bool(pair)), edge=int(r[code+"_edge"]), origin=int(ego == "O" and not pair))


class TestEscapeEvidence(unittest.TestCase):
  def test_grid_and_holds(self):
    rows = read("traffic_escape_cases")
    previous = {(r["case"], r["timing"]): r for r in read("traffic_reserve_cases")}
    selected = {k for k, r in previous.items() if (r["protected"] == "1" and r["wait_retry"] == "0")
                or (r["broad"] == "1" and r["wide_retry"] == "0")}
    self.assertEqual(len(rows), len(selected))
    self.assertEqual({(r["case"], r["clock"]) for r in rows}, selected)
    for row in rows:
      old = previous[row["case"], row["clock"]]
      for policy, plan in (("protected", "wait"), ("broad", "wide")):
        if old[policy] == "1" and old[plan+"_retry"] == "0":
          self.assertEqual(row[policy], "1")
          for suffix in ("", "_edge", "_ref", "_pair"):
            self.assertEqual(row["fi6"+suffix], old[plan+suffix])
        else:
          self.assertEqual(row[policy], "0")
      for mode in model.MODES:
        for s in ("", "_ref"):
          if "@" in row[mode[:2]+"6"+s]:
            self.assertEqual(row[mode[:2]+"6"+s], row[mode[:2]+"9"+s])

  def test_summary(self):
    rows = read("traffic_escape_cases")
    previous = {(r["kind"], r["mode"]): r for r in read("traffic_reserve") if r["timing"] == "all"}
    table = read("traffic_escape")
    self.assertEqual(len(table), 64)
    for line in table:
      prior = previous[line["kind"], line["policy"]]
      if line["scope"] == "all6":
        self.assertEqual(line["target"], prior["target"])
        self.assertEqual(int(line["union"]), int(prior["union"])+int(line["added"])-int(line["removed"]))
      else:
        total = Counter()
        for row in rows:
          if row["kind"] != line["kind"][0] or row[line["policy"]] != "1":
            continue
          if line["scope"] == "inner9" and any(int(row[m[:2]+"9_edge"]) for m in model.MODES):
            continue
          total.update(count(row, line["mode"][:2]+line["scope"][-1]))
        for col, n in total.items():
          self.assertEqual(int(line[col]), n)
      self.assertEqual(int(line["requests"]), sum(int(line[f]) for f in ("target", "origin", "open", "union")))
      self.assertEqual(int(line["contact"]), sum(int(line[f]) for f in ("nose", "side", "tail")))

  def test_late_failures(self):
    rows = {(r["case"], r["clock"]): r for r in read("traffic_escape_cases")}
    self.assertEqual(rows["470", "f"]["pr6"], "O")
    self.assertEqual(rows["470", "f"]["pr9"], "2953@9.27326t")
    self.assertEqual(rows["316", "f"]["fi9"], rows["316", "f"]["fo9"])
    self.assertEqual(rows["26", "f"]["fi9_pair"], "144-145@9.49652")
    self.assertEqual(rows["23", "f"]["fo9_ref"], "134@6.15115t")
    for mode in model.MODES[1:]:
      self.assertTrue(all(r["fi9_pair"] == r[mode[:2]+"9_pair"] for r in rows.values()))
    affected = [r for r in rows.values() if r["kind"] == "c" and r["protected"] == "1"]
    self.assertEqual(len(affected), 74)
    self.assertEqual(sum(r["fi6"] != "O" and r["fo6"] == "O" and r["fo9"] != "O" for r in affected), 3)
    self.assertEqual(sum(r["fi9"] != "O" and r["fo9"] == "O" and r["fo9_ref"] != "O" for r in affected), 10)
    for r in read("traffic_escape_examples"):
      if r["action_s"]:
        self.assertGreaterEqual(float(r["action_s"])-float(r["request_s"]), .3-1e-9)
      self.assertGreaterEqual(float(r["sample_s"]), 1.5)

  def test_stress(self):
    rows = read("traffic_escape_stress")
    self.assertEqual(len(rows), 88)
    self.assertEqual(len({(r["timing"], r["lead_brake"], r["gap_m"]) for r in rows}), 88)
    for r in rows:
      for name in model.MODES:
        if "@" in r[name]:
          self.assertEqual(r[name], r[name+"_late"])
        if r["lead_brake"] == "0":
          self.assertEqual(r[name], "O")
    for m, n, final in zip(model.MODES, (42, 53, 53, 43), (44, 55, 56, 46), strict=True):
      self.assertEqual(sum("@" in r[m] for r in rows), n)
      self.assertEqual(sum("@" in r[m+"_late"] for r in rows), final)
