"""Render the measured 35-second results without loading the simulator."""
import csv
from collections import defaultdict
from itertools import pairwise, product
from pathlib import Path
import sys

HUE = {"base": "#164d75", "keep": "#b55320", "twice": "#10816a"}
LABEL = {"base": "原判斷", "keep": "過線後保留", "twice": "兩次靠近才保留"}
INK = "#19374d"


class Sheet:
  def __init__(self, height, title):
    self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="{height}" viewBox="0 0 1400 {height}">',
                  f"<title>{title}</title>", f'<rect width="1400" height="{height}" fill="white"/>',
                  '<g font-family="Noto Sans CJK TC, Microsoft JhengHei, sans-serif">']
    self.label(40, 57, title, 34, bold=True)

  def label(self, x, y, msg, scale=18, color=INK, align="start", bold=False):
    weight = 700 if bold else 400
    self.parts.append(f'<text x="{x}" y="{y}" font-size="{scale}" text-anchor="{align}" font-weight="{weight}" fill="{color}">{msg}</text>')

  def line(self, x, y, x2, y2, color="#cee0ed", width=1, dash="none"):
    self.parts.append(f'<path d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

  def render(self):
    return "\n".join([*self.parts, "</g>", "</svg>", ""])


def traces(samples, outcomes):
  groups = defaultdict(list)
  for r in samples:
    groups[r["kind"], r["mode"]].append((float(r["t"]), float(r["kph"])))
  labels = {(r["kind"], r["mode"]): r for r in outcomes if r["cm"] == "240"}
  if set(groups) != set(product(("walk", "run", "one", "two"), HUE)) or set(groups) != set(labels):
    raise ValueError("Missing velocity history")
  s = Sheet(1060, "車頭越過行人位置後，繼續停讓會怎樣？")
  s.label(40, 100, "一般動力模型、傳送延遲 0.2 秒。第二人從第 18 秒開始移動，誤報組在第 18.1 秒首次出錯。每 0.05 秒取樣。", 20)
  s.label(40, 139, "橫軸是模擬秒數，縱軸是車速 km/h。灰色虛線是採用位置的時刻，藍色虛線是車頭到達近緣的時刻，紅點表示接觸。", 18)
  panels = (("walk", "步行 1.5 m/s"), ("run", "跑步 3.0 m/s"), ("one", "單幀誤報"), ("two", "連續兩幀誤報"))
  for i, (kind, label) in enumerate(panels):
    x, y = 95+(i % 2)*680, 226+(i//2)*410
    times = [groups[kind, m] for m in HUE]
    max_v = max(v for sequence in times for _, v in sequence)
    top = max(6, 3*(int(max_v/3.)+1))
    end = max(a[-1][0] for a in times)
    if end <= 18.:
      raise ValueError("Empty history")

    def x_at(t, x=x, end=end):
      return x+555*(t-18.)/(end-18.)

    def y_at(v, y=y, top=top):
      return y+200*(1.-v/top)

    s.label(x-45, y-36, label, 23, bold=True)
    for k in range(4):
      value = top*k//3
      pos = y_at(value)
      s.line(x, pos, x+555, pos)
      s.label(x-15, round(pos)+5, str(value), 16, align="end")
    for j in range(5):
      stamp = 18.+j*(end-18.)/4
      s.label(round(x_at(stamp)), y+227, f"{stamp:.1f}", 16, align="middle")
    original = labels[kind, "base"]
    for field, color in (("receipt_s", "#657682"), ("front_s", "#5795bf")):
      xx = x_at(float(original[field]))
      s.line(xx, y-8, xx, y+200, color, 2, "6 5")
    combined = defaultdict(list)
    for mode in HUE:
      values = groups[kind, mode]
      if values[0][0] != 18. or values[-1][0] != end or any(round(b[0]-a[0], 6) != .05 for a, b in pairwise(values)):
        raise ValueError("Inconsistent velocity grid")
      combined[tuple(values)].append(mode)
    for j, (sequence, modes) in enumerate(combined.items()):
      color = HUE[modes[0]]
      points = " ".join(f"{x_at(a):.1f},{y_at(b):.1f}" for a, b in sequence)
      s.parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3.5" stroke-linejoin="round" fill="none"/>')
      row = labels[kind, modes[0]]
      if row["contact_s"]:
        if float(row["contact_s"]) != end or float(row["impact_kph"]) != sequence[-1][1]:
          raise ValueError("Unexpected impact speed")
        s.parts.append(f'<circle cx="{x+555}" cy="{y_at(sequence[-1][1]):.2f}" r="6" fill="#c62b40"/>')
        summary = f"接觸時 {sequence[-1][1]:.2f} km/h"
      elif row["tail_s"]:
        summary = f'車尾於 {float(row["tail_s"]):.2f} 秒通過'
      else:
        summary = "第 35 秒仍未通過"
      y0 = y+265+29*j
      s.line(x-35, y0-6, x-5, y0-6, color, 4)
      s.label(x+6, y0, "、".join(LABEL[m] for m in modes), 17, color, bold=True)
      s.label(x+566, y0, summary, 17, align="end")
  s.label(40, 991, "圖中把取樣車速完全相同的方法合併。誤報組的行人始終站在路邊，只改變一至兩次觀測。", 18)
  s.label(40, 1024, "這是直路合成試驗。車身已越過近緣時，即使速度降至零，仍可能與行人接觸。", 18, bold=True)
  return s.render()


def grid(spans, results):
  table = {(r["plant"], r["delay"], r["cm"], r["mps"], r["mode"]): r for r in spans}
  if len(table) != 48 or len(spans) != 48 or len(results) != 192:
    raise ValueError("Incomplete timing matrix")
  s = Sheet(1110, "提早放慢速度，風險時段也會移動")
  s.label(40, 100, "橫軸是第二名行人開始走動的秒數。色帶為模型推算，車輛既無法停在近緣前，也來不及在行人進入前讓車尾通過。", 19)
  s.label(40, 134, "圓點為實際閉迴路橫穿。紅色實心表示接觸，白色空心表示沒有接觸。每列測原時刻、晚一秒及按提前降速對照重新選的時刻。", 17)
  colors = ("#5192c0", "#da944a")
  for x, color, title in ((40, colors[0], "原緩行"), (240, colors[1], "提前降速")):
    s.line(x, 179, x+60, 179, color, 11)
    s.label(x+75, 185, title, bold=True)
  for j, speed in enumerate(("1.5", "3.0")):
    origin = 212+596*j
    s.label(origin+265, 226, f"{'步行' if j == 0 else '跑步'} {speed} m/s", 22, align="middle", bold=True)
    for tick in range(17, 28):
      xx = origin+52*(tick-17)
      s.line(xx, 267, xx, 981)
      s.label(xx, 255, str(tick), 16, align="middle")
    for i, (p, d, z) in enumerate(product(("nominal", "slow"), ("2", "5"), ("240", "540", "900"))):
      h = 289+i*59
      if j == 0:
        s.label(22, h+12, f'{"一般" if p == "nominal" else "慢反應"} 0.{d} s', 16)
        s.label(184, h+12, f"{18.+int(z)/100.:.1f} m", 16, align="end")
      if i % 3 == 0:
        s.line(origin-10, h-21, origin+532, h-21, "#a7bfd3", 2)
      for k, mode in enumerate(("roll", "margin")):
        r = table[p, d, z, speed, mode]
        y = h+18*k
        for span in r["spans"].split("|") if r["spans"] else ():
          a, b = map(float, span.split("-"))
          if not 17. <= a <= b <= 27.:
            raise ValueError("Clipped exclusion bar")
          s.line(origin+52*(a-17.05), y, origin+52*(b-16.95), y, colors[k], 10)
        subset = [u for u in results if (u["plant"], u["delay"], u["cm"], u["mode"], u["kind"]) ==
                  (p, d, z, mode, "walk" if j == 0 else "run")]
        if len(subset) != 3:
          raise ValueError("Incomplete overlays")
        for sample in subset:
          when = float(sample["start"])
          if not 17. <= when <= 27.:
            raise ValueError("Clipped test point")
          fill, stroke = ("#bf2545", "#871029") if sample["contact_s"] else ("white", "#21435b")
          s.parts.append(f'<circle cx="{origin+52*(when-17.):.1f}" cy="{y}" r="5.5" fill="{fill}" stroke="{stroke}" stroke-width="1.7"/>')
  s.label(40, 1022, "左欄依序列出動力模型、傳送延遲與行人近緣距離。色帶每 0.1 秒計一次，只畫出含這些時段的部分時間軸。", 17)
  s.label(40, 1064, "計入煞車建立時間及整段車身。落在色帶外不保證能避開行人。這是合成直路情境，不代表實車風險分布。", 18, bold=True)
  return s.render()


def draw(root):
  def read(name):
    with (root/f"crossing_passage_{name}.csv").open(newline="") as f:
      return list(csv.DictReader(f))

  (root/"crossing_passage.svg").write_text(traces(read("speed"), read("response")))
  (root/"crossing_passage_margin.svg").write_text(grid(read("spans"), read("margin")))


if __name__ == "__main__":
  draw(Path(sys.argv[1]))
