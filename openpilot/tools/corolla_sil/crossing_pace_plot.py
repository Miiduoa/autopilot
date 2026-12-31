"""Draw paired crossing outcomes from the published tables. No SIL or image dependencies."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

NAMES = {"guard": "原停讓", "pause": "多等一秒", "roll": "放慢起步"}
COLORS = {"S": "#bad0e8", "F": "#c43746", "L": "#ea9215", "P": "#107866", "U": "#8963af"}
KEYS = (("nominal", "2"), ("nominal", "5"), ("slow", "2"), ("slow", "5"))
OFFSETS = (240, 300, 540, 720, 900)
RIGHT = 1380
LATE = ((240, 15), (540, 18), (900, 21))


def index(rows, fields, count):
  result = {}
  for r in rows:
    key = tuple(r[f] for f in fields)
    if key in result or r["result"] not in COLORS or bool(r["contact_s"]) != (r["result"] in ("F", "L")):
      raise ValueError("Invalid or duplicate comparison")
    result[key] = r
  if len(result) != count:
    raise ValueError("Incomplete chart data")
  return result


def summary(table, name):
  def rows(cases):
    return [table[p, d, case, name]["result"] for case in cases for p, d in KEYS]

  group = [rows([f"z{z}_{s}" for z in OFFSETS for s in starts]) for starts in ((115, 125, 135, 145), (155, 165))]
  group.append(rows(("run24", "run54", "right54", "run90")))
  group.append(rows(("low", "lost", "blank", "late", "plus", "minus", "silence", "substitute")))
  clear = rows([f"z{z}_0" for z in OFFSETS]+["edge", "return", "flash", "echo", "freeze", "reverse", "twitch", "jump"])
  return [sum(code in ("F", "L") for code in g) for g in group]+[clear.count("S"), clear.count("U")]


def graphic(main, follow):
  a = index(main, ("plant", "delay", "scene", "mode"), 660)
  b = index(follow, ("cm", "start", "mps", "mode"), 135)
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="1130" viewBox="0 0 1420 1130">',
         '<title>三種起步的行人接觸與停車比較</title>',
         '<desc>上表為 25 秒桌面模擬，下方為另一組 35 秒起步與較晚橫穿的單一車輛模型。兩組分開計數。</desc>',
         '<rect width="1420" height="1130" fill="#fff"/>',
         '<g font-family="Noto Sans CJK TC, Microsoft JhengHei, sans-serif" fill="#20364b">']
  paths = defaultdict(list)

  def text(x, y, content, size=17, align="start", weight=400, color="#20364b"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" font-weight="{weight}" fill="{color}">{content}</text>')

  def rect(x, y, w, h, color):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

  def box(key, x, y, w, h):
    paths[key].append(f"M{x} {y}h{w}v{h}h-{w}Z")

  text(40, 54, "行人還沒踏出時，放慢起步能少撞幾次？", 34, weight=700)
  text(40, 95, "同一條直路。初速 20 km/h，前方第一名行人已離開。保留原停讓，再比較多等一秒與放慢起步。", 19)
  text(40, 151, "25 秒模擬", 24, weight=700)
  text(189, 151, "每種方法 220 組。左四欄計算首次接觸，右兩欄統計未橫穿時車尾還沒通過的結果。", 18)
  rect(40, 172, 1340, 47, "#213f58")
  columns = (298, 489, 673, 856, 1073, 1276)
  titles = ("原步行 80 組", "晚步行 40 組", "跑步 16 組", "異常 32 組", "仍停住／52", "未結束／52")
  for x, title in zip((60, *columns), ("起步方式", *titles), strict=True):
    text(x, 203, title, 17, "start" if x == 60 else "middle", 700, "white")
  for j, (mode, name) in enumerate(NAMES.items()):
    y = 219+45*j
    rect(40, y, 1340, 45, ("#f6f9fc", "#eaf1f7")[j % 2])
    text(60, y+30, name, 18, weight=700)
    for x, n in zip(columns, summary(a, mode), strict=True):
      text(x, y+30, n, 20, "middle", 700)
  rect(960, 172, 2, 182, "#b3c6d4")
  for j, (key, label) in enumerate(zip(COLORS, ("停住", "車頭接觸", "車側接觸", "車尾通過", "未結束"), strict=True)):
    rect(40+j*140, 384, 21, 18, COLORS[key])
    text(71+j*140, 400, label)
  text(RIGHT, 400, "每格上排一般車、下排慢反應車。左欄延遲 0.2 秒，右欄 0.5 秒。", align="end")
  for j, name in enumerate(NAMES.values()):
    text(40, 527+42*j, name, 18, weight=700)
  for i, cm in enumerate(OFFSETS):
    l = 140+249*i
    rect(l, 425, 242, 37, "#e6eff6")
    text(l+121, 450, f"原線前方 {cm/100:.1f} m", 18, "middle", 700)
    for k, start in enumerate((115, 125, 135, 145, 155, 165)):
      x = l+21+40*k
      text(x, 488, f"{start/10:.1f}", 15, "middle")
      for j, mode in enumerate(NAMES):
        for m, (plant, delay) in enumerate(KEYS):
          r = a[plant, delay, f"z{cm}_{start}", mode]
          box(r["result"], x-17+18*(m % 2), 504+42*j+17*(m//2), 16, 15)
  text(40, 659, "數字是第二人開始移動的秒數。上圖只畫步行的 120 組，原組從 11.5 至 14.5 秒起步，晚組從 15.5 或 16.5 秒起步。")
  rect(40, 687, 1340, 2, "#c8d6df")
  text(40, 740, "35 秒延長試驗", 24, weight=700)
  text(238, 740, "一般車、延遲 0.2 秒。各時刻左格步行 1.5 m/s，右格跑步 3 m/s。路邊對照無橫穿。", 18)
  for j, name in enumerate(NAMES.values()):
    text(40, 864+47*j, name, 18, weight=700)
  for i, (cm, first) in enumerate(LATE):
    l = 140+416*i
    rect(l, 767, 407, 38, "#e6eff6")
    text(l+203, 793, f"原線前方 {cm/100:.1f} m", 18, "middle", 700)
    for k, start in enumerate((0, *range(first, first+7))):
      x = l+27+50*k
      text(x, 830, str(start) if start else "路邊", 16, "middle")
      for j, mode in enumerate(NAMES):
        y = 843+47*j
        if not start:
          box(b.pop((str(cm), "", "", mode))["result"], x-20, y, 40, 31)
        else:
          for m, speed in enumerate(("1.5", "3.0")):
            r = b.pop((str(cm), f"{start:.1f}", speed, mode))
            box(r["result"], x-21+22*m, y, 20, 31)
  if b:
    raise ValueError("Missing late case")
  for code, data in paths.items():
    svg.append(f'<path d="{"".join(data)}" fill="{COLORS[code]}"/>')
  text(40, 1016, "下圖每種方法有 42 個較晚橫穿的腳本和 3 個對照。起步時刻按不同距離分組，勿合併計算實際事故率。")
  text(40, 1060, "接觸包含人走到已經停住的車側。未結束表示觀察到期時尚未通過，最後半秒也沒有持續停住。")
  text(40, 1094, "模擬假設車角有 12 m 理想測距，未驗證本車、comma 3X 或加裝的全速域 ACC。", 17, weight=700)
  return "\n".join([*svg, "</g>", "</svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  args = parser.parse_args()
  with (args.directory/"crossing_pace.csv").open(newline="") as a, (args.directory/"crossing_pace_late.csv").open(newline="") as b:
    content = graphic(csv.DictReader(a), csv.DictReader(b))
  (args.directory/"crossing_pace.svg").write_text(content, encoding="utf-8")


if __name__ == "__main__":
  main()
