"""Reproducible position/time chart and complete paired outcome matrix for the desktop station study."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

COLORS = {"P": "#167463", "S": "#cbdcef", "F": "#bc3041", "L": "#ed9118", "U": "#7158bb"}
RULES = ("fixed", "optical", "retain", "spread", "memory")
NAMES = ("原位置", "相機本幀", "相機累積", "雙源本幀", "雙源累積")


def graphic(rows, samples):
  data = {}
  for r in rows:
    key = r["scene"], r["plant"], r["delay"], r["mode"]
    if key in data:
      raise ValueError("Repeated trial")
    data[key] = r
  marks = defaultdict(list)
  parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1390" height="1160" viewBox="0 0 1390 1160">',
           '<title>第二人進入時，模擬車會再起步嗎？</title>',
           '<desc>一般車延遲半秒的停車位置曲線，及五種方法於 140 個相同情境的配對結果。</desc>',
           '<rect width="1390" height="1160" fill="#ffffff"/>',
           '<g font-family="Noto Sans CJK TC, Microsoft JhengHei, sans-serif" fill="#1c344d">']

  def text(x, y, value, size=16, anchor="start", weight=400, color="#1c344d"):
    parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{value}</text>')

  def rect(x, y, w, h, color):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

  text(40, 52, "車頭過了原停讓線，前方還有人", 34, weight=700)
  text(40, 89, "第二人於 11.5 秒開始橫穿，14.7 秒到達車道中央後停留。下圖為一般車、延遲 0.5 秒的車頭位移。", 19)

  def project(t, x):
    return round(100.+75.*(t-14.), 2), round(360.-24.*(x-15.), 2)

  for k in (15., 18., 21., 23.4):
    _, y = project(14., k)
    rect(100, y, 825, 1.5, "#dae3ec" if k != 23.4 else "#e4a5ae")
    text(84, y+5, f"{k:g} m", 15, "end")
  for t in range(14, 26):
    x, _ = project(t, 0.)
    text(x, 385, f"{t}", 15, "middle")
    rect(x, 360, 1, 5, "#8096ab")
  text(944, 385, "秒", 15)
  text(100, 139, "第二人近緣", 16, weight=700, color=COLORS["F"])
  text(100, 276, "原停讓線", 16)
  for j, (mode, legend, color) in enumerate((("fixed", "原位置", COLORS["F"]), ("optical", "相機本幀", "#1466a4"))):
    group = [r for r in samples if r["mode"] == mode]
    event = data["z540_115", "nominal", "5", mode]
    points = [project(float(r["t_s"]), float(r["front_m"])) for r in group]
    end = group[-1]
    if (end["front_m"], end["t_s"]) != (event["end_m"], event["contact_s"] or "25.0"):
      raise ValueError("Trajectory endpoint mismatch")
    path = " ".join(f"{x},{y}" for x, y in points)
    dash = ' stroke-dasharray="8 6"' if j else ""
    parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="4"{dash}/>')
    x, y = points[-1]
    parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')
    text(997, 144+j*126, legend, 20, weight=700, color=color)
    text(997, 177+j*126, f'{event["stop2_s"]} 秒停在 {float(event["stop2_m"]):.2f} m', 17)
    caption = (f'{event["go2_s"]} 秒再起步，{float(event["contact_s"]):.3f} 秒碰撞' if not j
               else f'{event["next_s"]} 秒起選用 {event["next_m"]} m，停至結束')
    text(997, 206+j*126, caption, 17)
  text(378, 189, "重新起步後接觸第二人", 16, "middle", 700, COLORS["F"])
  text(660, 259, "保留新的前方位置", 16, "middle", 700, "#1466a4")

  rect(40, 414, 1310, 2, "#dae3ec")
  text(40, 460, "五種方法的逐組結果", 26, weight=700)
  for i, (code, caption) in enumerate(zip(COLORS, ("車尾通過", "最後停住", "車頭接觸", "車側接觸", "尚在行進"), strict=True)):
    rect(360+147*i, 441, 20, 18, COLORS[code])
    text(390+147*i, 457, caption, 17)
  text(40, 500, "每格上排為一般車，下排為慢反應車。左欄延遲 0.2 秒，右欄 0.5 秒。上表每組由左至右為留在路邊、11.5、12.5、13.5、14.5 秒開始橫穿。", 17)

  def panel(y, x, width, title, labels, scenes):
    rect(x, y, width, 37, "#eef4f9")
    text(x+width/2, y+25, title, 18, "middle", 700)
    for col, (caption, scene) in enumerate(zip(labels, scenes, strict=True)):
      cx = round(x+width*(col+.5)/len(labels))
      text(cx, y+62, caption, 15, "middle")
      for i, rule in enumerate(RULES):
        for u, plant in enumerate(("nominal", "slow")):
          for v, delay in enumerate(("2", "5")):
            code = data.pop((scene, plant, delay, rule))["result"]
            marks[code].append(f"M{cx-20+20*v} {y+75+37*i+15*u}h18v13h-18Z")

  for y in (526, 818):
    for i, label in enumerate(NAMES):
      text(40, y+95+37*i, label, 17)
  for j, z in enumerate((240, 300, 540, 720, 900)):
    panel(526, 148+242*j, 235, f"往前 {z/100:.1f} m", ("路邊", "11.5", "12.5", "13.5", "14.5"),
          [f"z{z}_{n}" for n in (0, 115, 125, 135, 145)])
  panel(818, 148, 465, "不進入車道或誤報", ("靠近停留", "靠近離開", "誤報一幀", "誤報七幀"), ("edge", "return", "flash", "echo"))
  panel(818, 629, 722, "第二人真的進入，觀測異常", ("低矮", "提早失訊", "假淨空", "稍晚失訊", "多估 1 m", "少估 1 m"),
        ("low", "lost", "blank", "late", "plus", "minus"))
  if data or not marks.keys() <= COLORS.keys():
    raise ValueError("Unknown scene or result")
  for code, seq in marks.items():
    parts.append(f'<path d="{"".join(seq)}" fill="{COLORS[code]}"/>')
  text(40, 1104, "相機與車角測距均為理想幾何。所有方法都保留原本的雙源停讓條件，列名僅說明新增位置的依據。", 17, weight=700)
  text(40, 1136, "每組計至首次接觸或 25 秒。停住包含誤停，尚在行進也可能稍後接觸。未測實車、comma 3X 或加裝的全速域 ACC。", 16)
  return "\n".join([*parts, "</g>", "</svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()

  def load(name):
    with (args.directory/(name+".csv")).open(encoding="utf-8", newline="") as stream:
      return list(csv.DictReader(stream))
  args.out.write_text(graphic(load("crossing_station"), load("crossing_station_path")), encoding="utf-8")


if __name__ == "__main__":
  main()
