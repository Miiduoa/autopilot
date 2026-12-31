"""Plot each paired endpoint, pedestrian speed and response condition. No interpolated outcomes."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

RULES = ("watch", "buffer", "image", "nose", "eight", "tail", "margin")
TITLES = ("原相機", "加寬測距", "相機範圍", "預留 3.1 秒", "8 m 測距", "預留 4.5 秒", "預留 5.5 秒")
ENDS = (240, 360, 510, 630, 720, 840, 900, 960, 1050, 1140)
COLORS = {"P": "#137969", "S": "#d3dfeb", "F": "#ba3946", "L": "#ef9820", "U": "#7262bc"}


def graphic(rows):
  data = {}
  for r in rows:
    if not r["scene"].startswith("x"):
      continue
    key = r["scene"], r["plant"], r["delay"], r["rule"]
    if key in data:
      raise ValueError("Duplicate key")
    data[key] = r["result"]
  parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1340" height="1040" viewBox="0 0 1340 1040">',
           '<title>行人開始折返的位置與速度如何影響模擬結果</title>',
           '<desc>四個速度、七種方法、十個側向位置，每格保留四種車輛反應與感測延遲的首碰結果。</desc>',
           '<rect width="1340" height="1040" fill="white"/>',
           '<g font-family="Noto Sans CJK TC, PingFang TC, Microsoft JhengHei, sans-serif" fill="#192f47">']

  def label(x, y, content, size=16, anchor="start", weight=400):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{content}</text>')

  def box(x, y, w, h, color):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

  label(34, 52, "行人走到哪裡，車子才放行？", 34, weight=700)
  label(34, 90, "橫軸為行人走到的側向距離（公尺），自車道中心量起。到達後立即折返，或停在原處。", 19)
  for i, (key, text) in enumerate(zip(COLORS, ("車尾通過", "最後停住", "車頭接觸", "車側接觸", "尚在行進"), strict=True)):
    box(34+128*i, 118, 22, 17, COLORS[key])
    label(66+128*i, 133, text)
  label(720, 132, "每格上排為一般車，下排為慢反應車。左欄延遲 0.2 秒，右欄 0.5 秒。", 16)
  marks = defaultdict(list)
  for panel, speed in enumerate((0, 15, 25, 35)):
    x, y = 34+654*(panel % 2), 166+375*(panel//2)
    box(x, y, 620, 42, "#edf3f8")
    caption = "留在路邊不折返" if speed == 0 else f"以每秒 {speed/10:.1f} 公尺折返"
    label(x+13, y+29, caption, 21, weight=700)
    for j, end in enumerate(ENDS):
      label(x+157+j*46, y+70, f"{end/100:.1f}", 16, "middle")
    for i, rule in enumerate(RULES):
      top = y+82+i*39
      label(x+6, top+21, TITLES[i], 17)
      for j, end in enumerate(ENDS):
        for u, model in enumerate(("nominal", "slow")):
          for v, delay in enumerate(("2", "5")):
            code = data.pop((f"x{end}_{speed}", model, delay, rule))
            marks[code].append(f"M{x+138+j*46+20*v} {top+16*u}h18v14h-18Z")
  if data:
    raise ValueError("Extra outcomes")
  for code, paths in marks.items():
    parts.append(f'<path d="{"".join(paths)}" fill="{COLORS[code]}"/>')
  box(34, 926, 1273, 2, "#cad8e6")
  label(34, 960, "同一欄往下看，可找出原本已通過，延後放行反而碰撞的案例。每格都是配對試驗，不能換算成道路機率。", 18, weight=700)
  label(34, 991, "相機與車角測距都是理想幾何模擬，額外檢查假設折返每秒不超過 1.5 公尺。每次從 20 km/h 開始，計至首碰或第 20 秒。", 16)
  label(34, 1018, "8 m 測距一列預留 4.5 秒。標示 3.1、4.5 與 5.5 秒的三列假設 12 m 測距。尚未驗證實車或外加 ACC 模組。", 16)
  return "\n".join([*parts, "</g>", "</svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("table", type=Path)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  with args.table.open(encoding="utf-8", newline="") as stream:
    args.out.write_text(graphic(csv.DictReader(stream)), encoding="utf-8")


if __name__ == "__main__":
  main()
