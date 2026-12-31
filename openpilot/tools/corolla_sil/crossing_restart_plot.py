"""Generate a compact, contact-censored replay of the fixed #730 experiment."""
import numpy as np

from openpilot.tools.corolla_sil.parallax_guard_sil import LINE


def chart(detail):
  parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="555" viewBox="0 0 1000 555" role="img">',
           '<title>第 4 至 13 秒，固定假人仍在原位時的警示和剩餘距離</title>',
           '<rect width="1000" height="555" fill="#f7f9fc"/>',
           '<g font-family="Noto Sans CJK TC, Microsoft JhengHei, sans-serif" fill="#162d44">']

  def label(x, y, value, size=15, *, anchor="start", color="#162d44", weight=400):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{value}</text>')

  def time(t):
    return 188+77*(t-4.)

  def gap(m):
    return 445-53*m

  label(28, 39, "停下後，三筆錯誤的淨空訊息仍會讓車再起步", 25, weight=700)
  label(28, 69, "桌面測試　0019 第 730 幀起　初速 20 km/h　初距 18 m　標準車輛模型　警示晚 0.2 秒", 16)
  label(28, 104, "停讓訊號", weight=700)
  label(188, 104, "色帶表示仍提供固定位置，圓點表示首次接觸，接觸後停止繪製", 14, color="#425c73")
  for y in range(4):
    h = gap(y)
    parts.append(f'<path d="M188 {h}h693" stroke="#ccd6e0"/>')
    label(171, h+5, y, anchor="end")
  label(28, 282, "車頭剩餘", weight=700)
  label(28, 304, "距離（m）")
  for t in range(4, 14):
    x = time(t)
    parts.append(f'<path d="M{x} 121V445" stroke="#dce4eb"/>')
    label(x, 472, t, anchor="middle")
  label(918, 472, "秒")
  runs = (("hold", "保留一秒", "#b63839"), ("park", "低速延長", "#2666b0"),
          ("three", "三次警示後延長", "#007769"), ("burst", "再加三筆誤報", "#a24b00"))
  for i, (name, title, color) in enumerate(runs):
    flags, result = detail[name]
    distance = LINE-result.cols["x"]
    end = float(np.interp(0., -distance, result.t)) if distance[-1] <= 0 else 13.
    y = 130+i*29
    label(28, y+5, title, color=color, weight=700)
    parts.append(f'<path d="M188 {y}h693" stroke="#e4eaf0" stroke-width="9"/>')
    changes = np.diff(np.r_[0, flags, 0])
    for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True):
      start, finish = time(max(4., a/10)), time(min(end, b/10))
      if finish > start:
        parts.append(f'<path d="M{start:.1f} {y}H{finish:.1f}" stroke="{color}" stroke-width="9"/>')
    mask = (result.t >= 4.) & (result.t < end) & (np.arange(len(distance)) % 4 == 0)
    times = np.r_[result.t[mask], end]
    points = " ".join(f"{time(t):.2f},{gap(d):.2f}" for t, d in zip(times, np.interp(times, result.t, distance), strict=True))
    dash = ' stroke-dasharray="6 4"' if i in (0, 3) else ''
    parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{6 if i == 1 else 3.2}"{dash}/>')
    if distance[-1] <= 0:
      x = time(end)
      parts.append(f'<circle cx="{x:.2f}" cy="445" r="5" fill="{color}"/>')
      label(x+11 if i else x-15, 436, f"{end:.2f} s", 14, anchor="start" if i else "end", color=color, weight=700)
    else:
      label(892, gap(distance[-1])+(19 if i == 1 else -3), f"{distance[-1]:.2f} m", color=color, weight=700)
  label(28, 515, "實線和虛線各有重疊。三筆誤報指第 6.0、6.1、6.2 秒的模擬淨空訊息，並非影像辨識結果。", 15)
  label(28, 539, "影像只提供警示時序。假人位置與車輛運動為合成情境，圖中僅呈現第 4 秒以後。", 14, color="#425c73")
  return "\n".join([*parts, "</g></svg>"])+"\n"
