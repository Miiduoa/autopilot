"""Two alternate worlds and two position reconstructions. Only derived measurements are exported."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, continuity, continuity_replay, continuity_score, moving_trace, view_replay
from openpilot.tools.corolla_sil.moving_gate import BUMPER


def relative(gt, t, front):
  rows = gt[gt[:, 1] == 83]
  if not len(rows) or np.any(np.diff(rows[:, 0]) != 1) or not rows[0, 0]/10. <= t <= rows[-1, 0]/10.:
    raise ValueError("Missing person in plotted interval")
  return (float(np.interp(t, rows[:, 0]/10., rows[:, 6])),
          float(np.interp(t, rows[:, 0]/10., rows[:, 8]))-front)


def table(case, start, masked, clear):
  pair = continuity_replay.twins(case, "monitor", start, masked, clear)
  (stream, (m, result, _)), _ = masked
  scene = stream.world.scene
  end = pair["common_s"]
  if not (m["contact_s"] is None and end == m["gps_contact_s"] and 12.1 < end < 12.2):
    raise ValueError("Unexpected scoring horizon")
  # Use the same interpolation as the first-contact oracle, never extrapolate labels.
  rows = []
  for t in [*np.arange(75, 122)/10., end]:
    front = float(np.interp(t, result.t, result.cols["x"]))+BUMPER
    row = {"time_s": float(t), "speed_kph": float(np.interp(t, result.t, result.cols["v_true"]))*3.6}
    for name, gt in (("gps", scene.gps_gt), ("integrated", scene.gt)):
      x, z = relative(gt, t, front) if t >= 11. else (None, None)
      row.update({name+"_x_m": x, name+"_ahead_m": z})
    rows.append(row)
  return rows


def render(rows, report):
  last = rows[-1]
  ink, blue, red, gray, grid = "#152f42", "#15618b", "#b34319", "#4b6171", "#ccdce5"
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 1080" role="img" aria-labelledby="title desc">',
         '<title id="title">第 107 組，兩條相同的車速曲線與第 83 號的相對位置</title>',
         '<desc id="desc">兩次模擬都收到空框。保留原行人的場景，GPS 重建的方框在車身右側相切，速度積分重建沒有接觸。</desc>',
         '<rect width="1080" height="1080" fill="#f8fbfc"/><g font-family="Noto Sans CJK TC, Noto Sans CJK SC, sans-serif">']

  def label(x, y, value, size=18, color=ink, weight=400, anchor="start"):
    svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{weight}" '+
               f'text-anchor="{anchor}">{value}</text>')

  def line(x, y, right, bottom, color=grid, width=1, dash=""):
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    svg.append(f'<path d="M{x:.2f} {y:.2f}L{right:.2f} {bottom:.2f}" fill="none" stroke="{color}" stroke-width="{width}"{pattern}/>')

  def path(points, color):
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    svg.append(f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="4" stroke-linejoin="round"/>')

  label(52, 44, "第 107 組    /    停車後兩條偵測流程同時漏看    /    持續核對", 18, gray, 600)
  label(52, 100, "路已淨空和漏看行人，模擬車收到相同的資料", 36, ink, 700)
  label(52, 142, "兩次模擬的停讓選擇和車速完全重合，曲線畫到任一位置重建首次接觸為止。", 20, gray)
  label(52, 200, "車速   km/h", 19, ink, 600)
  label(1017, 200, "自片段起點的時間（秒）", 17, gray, 400, "end")

  def x(t):
    return 107.+191.*(t-7.5)

  def y(v):
    return 423.-10.7*v

  for v in (0, 5, 10, 15):
    label(87, y(v)+5, str(v), 16, gray, 400, "end")
    line(x(7.5), y(v), 1001, y(v))
  for t in (7.5, 8., 9., 10., 11., 12.):
    label(x(t), 451, str(t), 16, gray, 400, "middle")
  for i, (key, note) in enumerate((("return_s", "狀態正常"), ("release_s", "解除額外保留"), ("launch_s", "車速轉正"))):
    t = float(report[key])
    top = 240+i*46
    line(x(t), top, x(t), y(0.), gray, 1.4, "4 5")
    label(x(t)+12, top+6, f"{t:.2f} 秒  {note}", 18, ink, 600)
  path([(x(float(r["time_s"])), y(float(r["speed_kph"]))) for r in rows], blue)
  t, v = float(last["time_s"]), float(last["speed_kph"])
  svg.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="6" fill="{red}"/>')
  label(985, 232, f"{t:.3f} 秒   {v:.2f} km/h", 20, red, 700, "end")
  line(52, 490, 1028, 490)
  label(52, 538, "保留原行人的場景，第 83 號在車身哪一側？", 27, ink, 700)
  label(52, 574, "俯視圖固定在車頭中心。兩條線是同一名行人從第 11 秒起的兩種位置估計。", 18, gray)
  scale, cx, nose = 42., 161., 805.
  svg.append(f'<rect x="{cx-.9*scale:.2f}" y="{nose:.2f}" width="{1.8*scale:.2f}" height="{4.63*scale:.2f}" fill="{ink}"/>')
  line(cx, nose-38, cx, nose-189, grid, 2, "5 4")
  label(cx, nose-21, "車頭", 17, ink, 600, "middle")
  label(cx, 905, "本車", 17, "#fff", 600, "middle")
  for name, color in (("integrated", blue), ("gps", red)):
    pts = [(cx+float(r[name+"_x_m"])*scale, nose-float(r[name+"_ahead_m"])*scale) for r in rows if r[name+"_x_m"] != ""]
    path(pts, color)
    u, w = pts[-1]
    svg.append(f'<rect x="{u-.3*scale:.2f}" y="{w-.3*scale:.2f}" width="{.6*scale}" height="{.6*scale}" fill="{color}"/>')
  line(510, 623, 510, 998)
  label(556, 660, "GPS 重建   /   右側接觸", 22, red, 700)
  label(556, 699, f'中心橫向差 {float(last["gps_x_m"]):.2f} m，距車頭前方 {float(last["gps_ahead_m"]):.2f} m', 18)
  label(556, 777, "速度積分重建   /   沒有接觸", 22, blue, 700)
  label(556, 816, f'中心橫向差 {float(last["integrated_x_m"]):.2f} m，距車頭前方 {float(last["integrated_ahead_m"]):.2f} m', 18)
  label(556, 894, "淨空對照   /   自恢復取像起移除行人", 21, ink, 600)
  label(556, 932, "模擬車走了相同距離，沒有行人可接觸。", 18, gray)
  label(52, 1046, "車寬 1.80 m，行人用邊長 0.60 m 的方框評分。兩種位置估計來自同一組量測。", 17, gray)
  return "\n".join([*svg, "</g></svg>", ""])


def write(out, rows):
  target = out/"continuity_geometry.csv"
  moving_trace.write(target, rows)
  report, = [r for r in bound_report.read(out/"continuity_replay.csv")
             if (r["run"], r["fault"], r["policy"]) == ("107", "common", "monitor")]
  path = out/"continuity_geometry.svg"
  path.write_text(render(bound_report.read(target), report), encoding="utf-8")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  if args.out.resolve() == args.reports.resolve() or not (args.out/"continuity_replay.csv").exists():
    parser.error("Run continuity_replay in a separate output directory first")
  case, = [c for c in view_replay.study(args.directory, args.reports) if c.name == "107"]
  start = continuity_score.starts([case], args.reports)["107"]
  paired = [continuity.run(case, start, f, "monitor") for f in ("common", "clear")]
  write(args.out, table(case, start, *paired))


if __name__ == "__main__":
  main()
