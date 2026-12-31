"""Cross-tabulate previous near-stop evidence with current side labels at receipt time. No controllers."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report, kitti_labels, moving_trace


def follow(w, t, steps=20):
  """Did the recorded participant directly enter the middle before leaving this near-side window?"""
  dt = int(w["end"])+1-t
  if dt <= 0 or t < int(w["start"]):
    raise ValueError("Receipt outside this episode")
  return w["after"] if dt <= steps else "side"


def run(directory, data, reports):
  people = kitti_labels.load(directory)
  sizes = {int(r["seq"]): (int(r["paired"]), int(r["patch"])) for r in bound_report.read(reports/"parallax_near_summary.csv")
           if r["group"] == "all"}
  patch = {(int(r["seq"]), t) for r in bound_report.read(reports/"parallax_near_runs.csv") if r["rule"] == "patch"
           for t in range(int(r["start"]), int(r["end"])+1)}
  windows = defaultdict(list)
  for w in bound_report.read(data/"parallax_side_windows.csv"):
    for t in range(int(w["start"]), int(w["end"])+1):
      windows[int(w["seq"]), t].append(w)
  counts, rows = defaultdict(Counter), []
  receipts = set()
  for r in bound_report.read(reports/"parallax_near_views.csv"):
    seq, t, capture = (int(r[k]) for k in ("seq", "t", "source"))
    if (seq, t) in receipts or t-capture not in (0, 1):
      raise ValueError("Invalid receipt")
    receipts.add((seq, t))
    selected = (seq, t) in patch
    group = windows[seq, t]
    outcomes = [follow(w, t) for w in group]
    events = Counter(receipts=1, aged=int(t > capture), side=int(bool(group)), people=len(group),
                     any_mid=int("mid" in outcomes), any_end=int("end" in outcomes))
    points = people[seq].people
    for w, result in zip(group, outcomes, strict=True):
      pid = int(w["id"])
      (point,) = points[(points[:, 0] == t) & (points[:, 1] == pid)]
      j = t-int(w["start"])
      blind = "V" not in (w["stage"][j], w["dense"][j])
      close = abs(point[6]) <= 2.4
      events.update(blind=int(blind), close=int(close), mid=int(result == "mid"), end=int(result == "end"),
                    far=int(result == "far"), stay=int(result == "side"))
      if selected:
        rows.append({"seq": seq, "t": t, "source": capture, "id": pid, "x": point[6], "z": point[8],
                     "stage": w["stage"][j], "dense": w["dense"][j], "occ": w["occlusion"][j], "within20": result,
                     "remaining": int(w["end"])-t})
    counts[seq, "all"].update(events)
    if selected:
      counts[seq, "patch"].update(events)
  columns = "receipts aged side people blind close any_mid any_end mid end far stay".split()
  summary = []
  for seq, expected in sizes.items():
    for rule, n in zip(("all", "patch"), expected, strict=True):
      c = counts[seq, rule]
      if c["receipts"] != n or c["people"] != c["mid"]+c["end"]+c["far"]+c["stay"]:
        raise ValueError("Missing near-stop receipts or outcomes")
      summary.append({"seq": seq, "group": rule, **{k: c[k] for k in columns}})
  return {"slow": summary, "patch": rows}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  for name in ("data", "reports", "out"):
    parser.add_argument("--"+name, type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for name, rows in run(args.directory, args.data, args.reports).items():
    moving_trace.write(args.out/f"parallax_side_{name}.csv", rows)


if __name__ == "__main__":
  main()
