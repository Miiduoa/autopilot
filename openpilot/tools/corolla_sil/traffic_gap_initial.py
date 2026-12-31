"""History length sensitivity for the initial synthetic speed, retaining the original quiet launch and packet index."""
import argparse
from collections import Counter
from pathlib import Path

from openpilot.tools.corolla_sil import ngsim, traffic, traffic_delay, traffic_probe_launch
from openpilot.tools.corolla_sil import traffic_gap as gap
from openpilot.tools.corolla_sil import traffic_gap_replay as replay
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_probe_replay import read


def run(data, reports, source):
  index = traffic_probe_launch.index(data)
  requests = read(reports/"traffic_probe_launch.csv")
  old = {(int(r["case"]), r["timing"]): r for r in read(source/"traffic_gap_cases.csv") if r["policy"] == "q"}
  totals, cases = {}, []
  for number, (event, row) in enumerate(zip(traffic.events(data), requests, strict=True), 1):
    for timing in traffic_delay.TIMING:
      if row[timing] != "True":
        continue
      args, _, world = replay.scenario(data, *index, event, timing)
      ref = old.get((number, timing[0]))
      prior = ref is not None and "@" in ref["g"]
      for n in (3, 5, 10):
        item = {"case": number, "timing": timing, "history_s": n/10.}
        for name in ("coast", "guard"):
          s = replay.score(gap.simulate(*args, "quiet", name, speed_history=n), world, args[-2], args[-1])
          if n == 5 and ((not ref and s.hit) or (ref and ref[replay.SHORT[name]] != s.text())):
            raise ValueError("Changed launch-speed control")
          item[name] = s.text()
          if name == "coast":
            coast = s
          else:
            item["initial_mps"] = float(s.trial.speed[0])
            summary = replay.paired(s, coast)
            summary.update(nose=int(s.side == "nose"), tail=int(s.side == "tail"), side=int(s.side == "side"),
                           vs_half_added=int(not prior and bool(s.hit)), vs_half_removed=int(prior and not s.hit))
            totals.setdefault((event.kind, n), Counter()).update(summary)
        if number in (26, 39, 128, 212, 474):
          cases.append(item)
    if number % 100 == 0:
      print(number, flush=True)
  return [{"kind": k, "history_s": n/10., **counts} for (k, n), counts in sorted(totals.items())], cases


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, cases = run(ngsim.load(args.path), args.reports, args.out)
  write(args.out/"traffic_gap_initial.csv", summary)
  write(args.out/"traffic_gap_initial_cases.csv", cases)


if __name__ == "__main__":
  main()
