"""A common-clock view of case 78, from simulated speeds and contact geometry only."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, moving_trace, view_replay, view_stream
from openpilot.tools.corolla_sil.moving_gate import BUMPER

ARMS = ("live64", "live40")
PEOPLE = (5, 7, 8)


def table(trials):
  """Truncate both trajectories at the first touch under either reconstruction."""
  end = min(view_replay.horizon(trials[name][1][0]) for name in ARMS)
  metrics = trials["live40"][1][0]
  if metrics["contact_id"] != 8 or metrics["contact_s"] != end or trials["live64"][1][0]["contact_s"] is not None:
    raise ValueError("Not the case 78 side contact")
  gt = trials["live40"][0].world.scene.gt
  people = {}
  for person in PEOPLE:
    rows = gt[gt[:, 1] == person]
    if not len(rows) or not rows[0, 0]/10 <= end <= rows[-1, 0]/10 or np.any(np.diff(rows[:, 0]) != 1):
      raise ValueError("Missing labels at event")
    for field, col in (("x", 6), ("z", 8)):
      people[f"p{person}_{field}"] = float(np.interp(end, rows[:, 0]/10., rows[:, col]))
  rows = []
  for t in np.append(np.arange(0., end, .1), end):
    row = {"time_s": float(t)}
    for name in ARMS:
      m, result, _ = trials[name][1]
      row[name+"_front_m"] = float(np.interp(t, result.t, result.cols["x"]))+BUMPER
      row[name+"_speed"] = float(np.interp(t, result.t, result.cols["v_true"]))*3.6
      row[name+"_wait"] = m["wait_s"] if t == end else None
    rows.append({**row, **(people if t == end else dict.fromkeys(people))})
  return rows


def render(rows):
  final = {k: float(v) for k, v in rows[-1].items()}
  end = final["time_s"]
  dark, light, muted, grid = "#142735", "#ffffff", "#506678", "#cddbe2"
  colors = {"live64": "#12638b", "live40": "#b54a12"}
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 950" role="img" aria-labelledby="title desc">',
         '<title id="title">第 78 組，改變可見框高度條件的交會結果</title>',
         '<desc id="desc">兩條獨立的虛擬車軌跡。40 像素設定較早減速，卻在第 8 號行人靠近時仍停留在交會位置。</desc>',
         '<rect width="1080" height="950" fill="#f7fafb"/>',
         '<g font-family="Noto Sans CJK TC, Noto Sans CJK SC, sans-serif">']

  def text(x, y, label, size=18, color=dark, weight=400, align="start"):
    svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{weight}" ' +
               f'text-anchor="{align}">{label}</text>')

  def line(x, y, x2, y2, color=grid, width=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    svg.append(f'<path d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"{d}/>')

  text(56, 48, "第 78 組    /    位置回饋模擬", 19, muted, 600)
  text(56, 101, "提早減速後，車身仍在行人橫越的位置", 37, dark, 700)
  text(56, 140, "同一段街景，兩次獨立模擬。兩次都依模擬車位置重算視野，只有可見框高度門檻不同。", 20, muted)
  text(56, 198, "車速   km/h", 20, dark, 600)
  for i, name in enumerate(ARMS):
    x = 363+335*i
    line(x, 191, x+36, 191, colors[name], 5)
    text(x+49, 198, f'{name[-2:]} px   首次選中 {final[name+"_wait"]:.1f} 秒', 19, colors[name], 600)

  def time(t):
    return 103.+853.*t/end

  def speed(v):
    return 463.-5.5*v

  for v in range(0, 41, 10):
    line(103, speed(v), time(end), speed(v))
    text(85, speed(v)+6, str(v), 17, muted, align="end")
  for t in [0, 1, 2, 3, 4, end]:
    line(time(t), speed(40), time(t), speed(0), grid, 1, "5 6")
    text(time(t), 491, f"{t:.2f}" if t == end else str(t), 17, muted, align="middle")
  text(997, 491, "秒", 17, muted)
  for name in ARMS:
    c = colors[name]
    coords = " ".join(f'{time(float(r["time_s"])):.2f},{speed(float(r[name+"_speed"])):.2f}' for r in rows)
    svg.append(f'<polyline points="{coords}" stroke="{c}" stroke-width="4" fill="none"/>')
    vx = final[name+"_speed"]
    text(968, speed(vx)+5, f"{vx:.2f}", 19, c, 600)
    t = final[name+"_wait"]
    r = next(r for r in rows if abs(float(r["time_s"])-t) < 1e-6)
    y = speed(float(r[name+"_speed"]))
    svg.append(f'<circle cx="{time(t):.2f}" cy="{y:.2f}" r="6" fill="{c}" stroke="white" stroke-width="2"/>')
    line(time(t), y+8, time(t), speed(0), c, 2, "4 6")
  text(56, 552, f"{end:.3f} 秒的俯視位置", 24, dark, 700)
  text(1024, 552, "車輛向右行駛    →", 19, muted, 500, "end")
  scale, mid = 52., 709.

  def position(z):
    return 84.+scale*(z-26.)

  for z in range(26, 45, 2):
    line(position(z), 583, position(z), 901, grid, 1, "3 4")
    text(position(z), 606, str(z), 16, muted, align="middle")
  text(1025, 575, "前進距離  m", 15, muted, align="end")
  line(position(26), mid, position(44), mid, "#879aaa", 2, "10 7")
  for name in ARMS:
    front = final[name+"_front_m"]
    x, y = position(front-4.63), mid-.9*scale
    c = colors[name]
    svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{4.63*scale:.2f}" height="{1.8*scale:.2f}" fill="{c}"/>')
    line(position(front)-20, y+6, position(front)-20, y+1.8*scale-6, light, 3)
    text(x+18, mid-6, name[-2:]+" px", 23, light, 700)
    text(x+18, mid+25, f"車頭 {front:.2f} m", 18, light)
  for person in PEOPLE:
    x, y = position(final[f"p{person}_z"]), mid+scale*final[f"p{person}_x"]
    c = "#a41842" if person == 8 else "#4d5c68"
    side = .60*scale
    svg.append(f'<rect x="{x-side/2:.2f}" y="{y-side/2:.2f}" width="{side:.2f}" height="{side:.2f}" fill="{c}"/>')
    if person == 8:
      line(x-19, y, x-58, y-17, c, 2)
      text(x-65, y-12, "8 號接觸車身", 18, c, 700, "end")
    else:
      text(x+24, y+6, f"{person} 號", 17, c, 600)
  text(56, 936, "圖中不含後車。採速度積分重建，方框表示三名行人的評分範圍。模擬結果無法推論實車安全。", 17, muted)
  return "\n".join([*svg, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  case, = [c for c in view_replay.study(args.directory, args.reports) if c.name == "78"]
  trials = {name: view_stream.run(case.world, view_replay.PROFILES[name], case.plant, case.delay) for name in ARMS}
  csv = args.out/"view_event.csv"
  moving_trace.write(csv, table(trials))
  (args.out/"view_event.svg").write_text(render(bound_report.read(csv)), encoding="utf-8")


if __name__ == "__main__":
  main()
