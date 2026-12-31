"""Illustrate the slow response with and without an additional 100 ms of simulated delay."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report


def render(rows, summary):
  navy, muted, light = "#172F46", "#496377", "#DBE5EB"
  blue, red, green = "#27559D", "#B74123", "#007671"
  tracks = [("base", "receipt", blue, "原方法"), ("delay", "receipt", red, "原方法，延遲加 0.1 秒"),
            ("delay", "pace", green, "限制起步加速，延遲加 0.1 秒")]
  parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 850" role="img" aria-labelledby="title desc">',
           '<title id="title">跟停起步後再失去前車</title>',
           '<desc id="desc">慢反應模型原本剩九公分，增加十分之一秒煞車延遲就發生接觸。限制起步時正向目標後，該例餘距超過一公尺。</desc>',
           '<rect width="1100" height="850" fill="#FBFCFD"/><g font-family="Noto Sans CJK TC,Noto Sans CJK SC,sans-serif">']

  def text(x, y, label, size=18, color=navy, weight=400, anchor="start"):
    parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

  def path(d, color=light, width=1.5, dash="none"):
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}" stroke-linejoin="round"/>')

  def x(t):
    return round(100+194*(t-12.), 2)

  text(54, 47, "跟停後重新起步    /    慢反應模型    /    前車停在原地，兩路觀測一致誤報前移", 19, muted, 600)
  text(54, 97, "煞車延遲參數增加 0.1 秒，原有 9 公分餘距就消失", 36, navy, 700)
  for left, (_, _, color, name) in zip((57, 284, 655), tracks, strict=True):
    path(f"M{left} 146h50", color, 4)
    text(left+64, 153, name, 20, color, 700)
  for top, key, title, ceiling, marks in ((235, "speed", "本車速度（km/h）", 7, (0, 2, 4, 6)),
                                           (516, "gap", "離靜止前車的距離（m）", 3.5, (0, 1, 2, 3))):
    text(54, top-28, title, 21, navy, 700)

    def y(value, baseline=top, maximum=ceiling):
      if not 0. <= value <= maximum:
        raise ValueError("Observation outside plot range")
      return round(baseline+190*(1.-value/maximum), 2)

    for level in marks:
      path(f"M100 {y(level)}H{x(15.9)}", light if level else "#8FA6B6")
      text(82, y(level)+6, str(level), 17, muted, 400, "end")
    for t in (12., 13., 14., 15., 15.9):
      path(f"M{x(t)} {top}v190", muted if t == 14. else light, 1.5, "5 5")
      text(x(t), top+217, f"{t:.1f} s", 17, muted, 600, "middle")
    text(x(14.), top-11, "兩路消失", 17, muted, 600, "middle")
    for profile, mode, color, _ in tracks:
      r, = [s for s in summary if s["plant"] == "slow" and s["world"] == "ghost" and s["cut_s"] == "14.0"
            and (s["profile"], s["mode"]) == (profile, mode)]
      stream = [s for s in rows if (s["profile"], s["mode"]) == (profile, mode) and float(s["time_s"]) >= 12.]
      hit = bool(r["contact_s"])
      if hit != (color == red) or (not hit and (r["terminal_stop"] != "True" or stream[-1]["gap"] != r["final_gap_m"])):
        raise ValueError("Review the post-stop annotations")
      end = float(r["contact_s"]) if hit else 15.9
      if [round(100*float(s["time_s"])) for s in stream] != list(range(1200, int(end*100)+1, 5)):
        raise ValueError("Incomplete time series")
      points = [(float(s["time_s"]), float(s[key])*(3.6 if key == "speed" else 1.)) for s in stream]
      if hit:
        points.append((end, float(r["impact_kph"]) if key == "speed" else 0.))
      path("M"+" L".join(f"{x(t)} {y(u)}" for t, u in points), color, 3.5)
      if hit or key == "gap":
        yy = y(points[-1][1])
        parts.append(f'<circle cx="{x(end)}" cy="{yy}" r="5" fill="{color}"/>')
        label = f"接觸 {points[-1][1]:.2f} km/h" if key == "speed" else ("接觸" if hit else f"餘 {points[-1][1]:.2f} m")
        if hit and key == "gap":
          path(f"M{x(end)} {yy+6}v41h167", red, 2)
          text(x(end)+175, yy+47, f'{end:.2f} 秒{label}', 17, red, 700)
        else:
          text(875, yy+5, label, 18, color, 700)
  text(54, 786, "第 10 秒切換參數。綠線在訊號消失前已限制加速。每 0.05 秒取樣，接觸點由最後 0.01 秒內插。", 18, muted)
  text(54, 818, "這三次皆為平路電腦模擬。錯誤訊號若持續不中斷，限制加速仍可能撞上前車。", 18, muted)
  return "\n".join([*parts, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  folder = parser.parse_args().directory
  svg = render(bound_report.read(folder/"restart_detail.csv"), bound_report.read(folder/"restart_reserve.csv"))
  (folder/"restart_delay.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
  main()
