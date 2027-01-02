"""Cross-check published R45 tables with R44 without reading controller internals or simulation caches."""
from collections import Counter
import unittest

from openpilot.tools.corolla_sil.test_moving_replay_evidence import read


def key(row):
  cm = int(row["cm"])
  return row["plant"], int(row["delay"]), (240 if cm == 540 else cm)


def comparison(row):
  return key(row), row["kind"], row["lost_frames"]


class TestPacketEvidence(unittest.TestCase):
  def test_histories_and_all_windows(self):
    summary = read("restore_pcm")
    response = read("crossing_restore_response")
    counts = Counter(key(row) for row in response)
    positives = {(key(row), row["positive"]) for row in response}
    self.assertEqual((len(summary), len(response), len(counts)), (8, 252, 8))
    self.assertEqual({key(r): int(r["cases"]) for r in summary}, dict(counts))
    self.assertEqual({(key(r), r["positive"]) for r in summary}, positives)
    self.assertEqual(sum(int(r["positive"]) for r in response), 441)
    self.assertEqual(sum(int(r["positive"]) > 0 for r in response), 84)
    self.assertEqual(sum(int(r["positive"]) for r in summary), 19)
    self.assertEqual(sum(int(r["positive"]) > 0 for r in summary), 3)
    self.assertEqual(sum(int(r["limited_positive"])*counts[key(r)] for r in summary), 399)
    self.assertEqual(sum(int(r["integral_flip"])*counts[key(r)] for r in summary), 42)

  def test_increasing_speed_without_positive_packets(self):
    rows = read("crossing_restore_response")
    counts = Counter((int(r["positive"]) > 0, float(r["peak_gain_kph"]) > 0.) for r in rows)
    self.assertEqual(counts, {(True, True): 84, (False, True): 147, (False, False): 21})
    self.assertEqual(max(float(r["peak_gain_kph"]) for r in rows if r["positive"] == "0"), .15382)
    # Positive counts transfer across all matched prefixes. Peak speed is sensitive to the end of the observation window.
    summaries = {key(r): r for r in read("restore_pcm")}
    different = [r for r in rows if summaries[key(r)]["gain_kph"] != r["peak_gain_kph"]]
    self.assertEqual(len(different), 3)
    self.assertEqual({(key(r), r["lost_frames"], r["peak_gain_kph"]) for r in different}, {(("slow", 5, 900), "5", "3.24534")})

  def test_packet_stages(self):
    steps = read("restore_pcm_stages")
    summary = read("restore_pcm")
    self.assertEqual({key(r) for r in steps}, {key(r) for r in summary})
    for history in summary:
      fault = round(float(history["at_s"])*100)
      packets = [r for r in steps if key(r) == key(history) and float(r["acc_sent"]) == 1.
                 and fault <= round(float(r["t"])*100) < fault+50]
      self.assertEqual([round(float(r["t"])*100)-fault for r in packets], list(range(1, 50, 3)))
      self.assertEqual(sum(float(r["pcm_cmd"]) > 0. for r in packets), int(history["positive"]))
      self.assertEqual(sum(float(r["pcm_cmd"]) > 0. >= float(r["limited"]) for r in packets), int(history["integral_flip"]))
      self.assertEqual(sum(float(r["pcm_cmd"]) <= 0. < float(r["limited"]) for r in packets), int(history["nonpositive_from_positive"]))
      self.assertEqual(next(r["t"] for r in packets if float(r["pcm_cmd"]) < 0.), history["negative_s"])
      self.assertEqual(round((float(history["speed_diff_s"])-float(history["first_diff_s"]))*100),
                       6 if history["plant"] == "nominal" else 16)
      last = float(history["prior_limit"])
      for r in packets:
        self.assertEqual((r["source"], r["long_state"], r["should_stop"], r["hold"], r["permit_braking"]),
                         ("4", "1.0", "0.0", "0.0", "1.0"))
        self.assertAlmostEqual(float(r["model"])+float(r["bias"]), float(r["a_target"]), delta=2e-5)
        self.assertLess(float(r["a_target"]), 0.)
        self.assertAlmostEqual(float(r["a_target"]), float(r["accel_cmd"]), delta=2e-5)
        self.assertEqual(tuple(float(r[name]) for name in ("long_i", "long_pd", "toyota_pd")), (0., 0., 0.))
        limited = min(last+.12, max(last-.12, float(r["accel_cmd"])))
        self.assertAlmostEqual(float(r["limited"]), limited, delta=2e-5)
        self.assertAlmostEqual(float(r["limited"])+float(r["toyota_i"]), float(r["before_pack"]), delta=2e-5)
        self.assertAlmostEqual(float(r["before_pack"]), float(r["pcm_cmd"]), delta=.00051)
        last = float(r["limited"])

  def test_pairing(self):
    rows = read("restore_pcm_trials")
    guard = {comparison(r): r for r in read("crossing_restore_guard") if r["cm"] != "540"}
    response = {comparison(r): r for r in read("crossing_restore_response") if r["cm"] != "540"}
    self.assertEqual(len({(comparison(r), r["mode"]) for r in rows}), len(rows))
    self.assertEqual(Counter(r["mode"] for r in rows), {"guard": 8, "creep": 8, "deep": 5})
    for r in rows:
      if r["lost_frames"] == "0":
        self.assertEqual((r["positive"], r["decel_s"], r["gain_kph"]), ("", "", ""))
      if r["mode"] != "guard":
        continue
      ref = guard[comparison(r)]
      for name in ("start", "result", "contact_s", "impact_kph", "gap_m", "decel", "stop2_s", "go2_s", "front_s", "tail_s", "end_m", "end_kph"):
        self.assertEqual(r[name], ref[name])
      if r["lost_frames"] != "0":
        stats = response[comparison(r)]
        for name, refname in (("at_kph", "start_kph"), ("gain_kph", "peak_gain_kph"), ("positive", "positive"), ("negative_s", "negative_s")):
          self.assertEqual(r[name], stats[refname])

  def test_counterexample(self):
    rows = read("restore_pcm_trials")
    for delay, cm in ((2, 900), (5, 240), (5, 900)):
      modes = {r["mode"]: r for r in rows if comparison(r) == (("slow", delay, cm), "still", "10")}
      base, deep, creep = (modes[name] for name in ("guard", "deep", "creep"))
      self.assertEqual(base["positive"], deep["positive"])
      self.assertEqual(base["gain_kph"], deep["gain_kph"])
      self.assertEqual(base["negative_s"], deep["negative_s"])
      self.assertEqual(base["decel_s"], deep["decel_s"])
      self.assertGreater(int(base["positive"]), 0)
      self.assertEqual(creep["positive"], "0")
      self.assertLess(float(creep["at_kph"]), float(base["at_kph"]))
      self.assertEqual(base["stop2_s"], "")
      for variant in (deep, creep):
        self.assertLess(float(variant["stop2_s"]), float(variant["go2_s"]))
        self.assertGreater(float(variant["tail_s"]), float(base["tail_s"]))
      self.assertLess(float(creep["speed_diff_s"]), float(base["probe_s"]))
      self.assertGreater(float(deep["speed_diff_s"]), float(base["probe_s"]))
      if (delay, cm) == (5, 900):
        self.assertEqual((base["negative_s"], base["decel_s"], base["gain_kph"]), ("15.96", "16.38", "3.73847"))
        self.assertGreater(float(deep["speed_diff_s"]), float(base["decel_s"]))
        self.assertGreater(float(creep["tail_s"])-float(base["tail_s"]), 5.75)
        self.assertAlmostEqual(float(creep["go2_s"])-float(creep["stop2_s"]), 1.22)

  def test_stationary_controls(self):
    rows = read("restore_pcm_trials")
    self.assertEqual(Counter(r["result"] for r in rows), {"P": 15, "S": 6})
    for r in rows:
      self.assertEqual((r["impact_kph"], r["contact_s"]), ("", ""))
      self.assertGreater(float(r["gap_m"]), 0.)
    for delay, cm, cost in ((2, 900, 3.71103), (5, 240, .79437), (5, 900, 5.55069)):
      modes = {r["mode"]: r for r in rows if comparison(r) == (("slow", delay, cm), "still", "0")}
      self.assertEqual(set(modes), {"creep", "guard"})
      for r in modes.values():
        self.assertEqual((r["result"], r["stop2_s"], r["go2_s"]), ("P", "", ""))
      self.assertAlmostEqual(float(modes["creep"]["tail_s"])-float(modes["guard"]["tail_s"]), cost, places=5)

  def test_crossings_stop_and_hold(self):
    rows = read("restore_pcm_trials")
    for kind, time in (("walk", "16.1"), ("run", "17.3")):
      modes = {r["mode"]: r for r in rows if comparison(r) == (("slow", 5, 900), kind, "10")}
      self.assertEqual(set(modes), {"guard", "deep", "creep"})
      for m, r in modes.items():
        self.assertEqual((r["start"], r["result"], r["end_kph"], r["go2_s"], r["front_s"]), (time, "S", "0.0", "", ""))
        self.assertEqual(r["positive"], "0" if m == "creep" else "15")
        self.assertAlmostEqual(27.-float(r["end_m"]), float(r["gap_m"]), places=5)
      self.assertLess(float(modes["guard"]["gap_m"]), float(modes["deep"]["gap_m"]))
      self.assertLess(float(modes["deep"]["gap_m"]), float(modes["creep"]["gap_m"]))
      if kind == "run":
        self.assertLess(float(modes["creep"]["stop2_s"]), float(time))
