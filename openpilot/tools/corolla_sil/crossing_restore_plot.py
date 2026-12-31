"""Paired first-contact and stationary-control summary from the R44 CSVs."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

from openpilot.tools.corolla_sil.crossing_passage_plot import Sheet

LENGTHS = ("0", "5", "10", "15", "20", "25", "30", "")
TITLES = ("完整", "0.5 秒", "1 秒", "1.5 秒", "2 秒", "2.5 秒", "3 秒", "未恢復")
LABELS = ("行人接觸", "車頭", "車側", "停於近緣前", "路邊對照再停", "停到期末")
RED = "#ad352e"
BLUE = "#145577"
ORANGE = "#975500"


def data(rows):
  groups = defaultdict(dict)
  for row in rows:
    group = groups[row["lost_frames"]]
    k = row["plant"], row["delay"], row["cm"], row["kind"]
    if k in group:
      raise ValueError("Duplicate scenario")
    group[k] = row
  if set(groups) != set(LENGTHS):
    raise ValueError("Unexpected durations")
  values = []
  for n in LENGTHS:
    moving = Counter(r["result"] for r in groups[n].values() if r["kind"] in ("walk", "run"))
    still = [r for r in groups[n].values() if r["kind"] == "still"]
    if moving.total() != 24 or len(still) != 12 or set(moving)-set("FLPSU"):
      raise ValueError("Incomplete or unexpected outcome")
    stopped = sum(r["kind"] in ("walk", "run") and r["result"] == "S" and not r["front_s"] for r in groups[n].values())
    values.append((moving["F"]+moving["L"], moving["F"], moving["L"], stopped,
                   sum(bool(r["stop2_s"]) for r in still), sum(r["result"] == "S" for r in still)))
  return values


def plot(base, guard):
  s = Sheet(995, "第 15 秒起測距中斷，恢復得及嗎？")
  s.label(40, 104, "每欄固定 24 組橫穿與 12 組路邊靜止對照。紅色為與行人接觸的組數，橘色為靜止對照中再次煞停的組數。", 21)
  for j, title in enumerate(TITLES):
    s.label(276+140*j, 165, title, 22, BLUE, "middle", True)
  s.label(40, 165, "中斷時間", 21, BLUE, bold=True)
  for i, (title, values) in enumerate((("原預測", data(base)), ("收到缺測後減速，連續兩筆有效才解除", data(guard)))):
    y = 213+350*i
    s.label(40, y, title, 23, BLUE, bold=True)
    s.line(40, y+14, 1360, y+14, BLUE, 2)
    for k, name in enumerate(LABELS):
      row = y+46+43*k
      color = RED if k == 0 else ORANGE if k == 4 else BLUE
      s.label(40 if k in (0, 4) else 68, row, name, 19, color, bold=k in (0, 4))
      for j, group in enumerate(values):
        n = group[k]
        x = 276+140*j
        if k in (0, 4):
          s.line(x-58, row-7, x+58, row-7, "#f0f4f7", 33)
          if n:
            w = 116*n/(24 if k == 0 else 12)
            s.line(x-58, row-7, x-58+w, row-7, "#f9c9bf" if k == 0 else "#f7dfb0", 33)
        s.label(x, row, str(n), 20, color, "middle", k in (0, 4))
      s.line(40, row+13, 1360, row+13)
  s.label(40, 915, "車頭與車側是首次接觸位置。「停到期末」指靜止對照在第 35 秒仍停住且未通過。", 19)
  s.label(40, 955, "假設有車角測距與獨立的有效狀態，起步時間按上輪失訊行程選取。測試只在電腦執行，無法推估道路事故率。", 19)
  return s.render()


def main(root):
  with (root/"crossing_restore.csv").open() as base, (root/"crossing_restore_guard.csv").open() as guard:
    image = plot(csv.DictReader(base), csv.DictReader(guard))
  (root/"crossing_restore.svg").write_text(image)


if __name__ == "__main__":
  main(Path(sys.argv[1]))
