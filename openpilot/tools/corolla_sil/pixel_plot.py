"""Plot the same unreported loss on run 107 with three standstill policies."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report

MODES = ("base", "one", "three")


def render(data, samples):
  ink, sub, line, red = "#132F43", "#485F70", "#CAD7DA", "#B83829"
  out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 920" role="img" aria-labelledby="title desc">',
         '<title id="title">第 107 組沒有失效訊號的起步時間與車速</title>',
         '<desc id="desc">同一個漏偵測。基準和保留三秒在車前有人時起步，保留一秒後有行人接觸。</desc>',
         '<rect width="1140" height="920" fill="#F7FAFB"/><g font-family="Noto Sans CJK TC, Noto Sans CJK SC, sans-serif">']

  def text(x, y, label, size=19, color=ink, bold=400, anchor="start"):
    out.append(f'<text x="{x:.2f}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" font-weight="{bold}">{label}</text>')

  def segment(x1, y1, x2, y2, color=line, width=1):
    out.append(f'<path d="M{x1:.2f} {y1:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"/>')

  def at(t):
    return 213.+(t-3.)*68.

  text(52, 52, "第 107 組    /    影像無失效告警    /    直線模擬車", 19, sub, 600)
  text(52, 114, "視差警示保留一秒，反而新增行人接觸", 40, ink, 700)
  text(52, 157, "從第 3 秒起，主要流程不再回報行人。曲線為模擬車速，三列使用相同刻度。", 21, sub)
  for t in (3, 5, 7, 9, 11, 13, 15.8):
    x = at(t)
    segment(x, 219, x, 782)
    text(x, 208, f"{t} 秒", 17, sub, 500, "middle")
  rows = {r["mode"]: r for r in data if r["run"] == "107" and r["fault"] == "unmarked"}
  names = ("基準", "保留 1 秒", "保留 3 秒")
  notes = ("起步時第 85 號仍在車前", "起步時走廊內沒有人", "起步時第 83 號仍在車前")
  for j, mode in enumerate(MODES):
    row = rows[mode]
    trace = [r for r in samples if r["run"] == "107" and r["fault"] == "unmarked" and r["mode"] == mode]
    y = 350+j*199
    color = ("#32618D", red, "#006E65")[j]
    launch = float(row["launch_s"])
    end = float(row["until_s"])
    speed = [(float(r["t"]), float(r["speed"])) for r in trace]
    if row["contact_s"]:
      speed.append((float(row["contact_s"]), float(row["impact_kph"])))
    segment(at(3), y, at(15.8), y, sub)
    text(50, y-81, names[j], 23, color, 700)
    text(50, y-44, f"{launch:.2f} 秒起步", 18, ink, 600)
    text(50, y-11, f'{float(row["travel_m"]):.2f} m', 18, sub)
    text(at(3)+8, y-70, notes[j], 19, ink, 600)
    path = " ".join(f"{at(t):.2f},{y-v*3.4:.2f}" for t, v in speed)
    out.append(f'<polyline points="{path}" stroke="{color}" fill="none" stroke-width="4" stroke-linejoin="round"/>')
    out.append(f'<circle cx="{at(launch):.2f}" cy="{y}" r="7" fill="{color}"/>')
    text(at(launch), y+28, "起步", 16, color, 700, "middle")
    if row["contact_s"]:
      v = float(row["impact_kph"])
      out.append(f'<circle cx="{at(end):.2f}" cy="{y-v*3.4:.2f}" r="7" fill="{red}"/>')
      text(at(end)-13, y-89, f'{end:.2f} 秒接觸第 83 號', 20, red, 700, "end")
      text(at(end)-13, y-58, f"{v:.2f} km/h", 18, red, 600, "end")
    else:
      text(at(end)-15, y-(27 if j == 0 else 36), f"片尾車速 {speed[-1][1]:.2f} km/h", 17, color, 500, "end")
      text(at(end)-15, y-(56 if j == 0 else 64), f"起步後觀察 {end-launch:.2f} 秒，未接觸", 18, sub, 600, "end")
  segment(52, 810, 1088, 810)
  text(52, 851, "位置採速度積分重建，GPS 重建三列均無接觸。左欄為首次停車後至接觸或片尾的位移。", 18, sub)
  text(52, 885, "只檢查已錄製的時間範圍。影像無法隨虛擬車重新拍攝，結果不代表實車表現。", 18, sub)
  return "\n".join([*out, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  result = render(*(bound_report.read(args.out/f"pixel_{name}.csv") for name in ("replay", "event")))
  (args.out/"pixel_launch.svg").write_text(result, encoding="utf-8")


if __name__ == "__main__":
  main()
