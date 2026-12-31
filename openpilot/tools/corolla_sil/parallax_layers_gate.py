"""Desktop-only candidate comparison at receipt time. Inputs are anonymous depth codes and poses."""
import numpy as np

from openpilot.tools.corolla_sil import parallax_layers as pl, parallax_station as ps, parallax_station_broad as prior

METHODS = ("face", "linked", "upper", "lower", "adjacent", "checked", "flank", "gated", "steady")


def minimum(*values):
  return min((v for v in values if v is not None), default=None)


def candidates(signal, poses, stamps, delay):
  n = len(poses)
  if (type(delay) is not int or delay not in ps.DELAYS or len(stamps) != n or poses.shape != (n, 4, 4)
      or any(len(signal[k]) != n for k in pl.LABELS) or not np.isfinite(poses).all()):
    raise ValueError("Invalid paired timeline")
  last = -1
  latest_face = -ps.KEEP-1
  previous = None
  for delivery in range(1, n-delay):
    i = int(stamps[delivery])
    if i < 0:
      previous = None
      continue
    if not (0 < i <= delivery and i > last and delivery-i <= 1):
      raise ValueError("Bad or repeated image pair")
    t = delivery+delay
    inverse = np.linalg.inv(poses[t])
    relative = inverse @ poses[i]
    raw = {k: pl.decode(signal[k][i]) for k in pl.LABELS}
    values = {k: prior.transfer(v, relative) for k, v in raw.items()}
    face = values["face"]
    if face is not None:
      latest_face = i
    recent = i-latest_face <= ps.KEEP
    up, low = values["upper"], values["lower"]
    pair = minimum(values["upper_lr"], values["lower_lr"])
    side = values["flank_lr"]
    flank = minimum(face, pair, side)
    # Require two adjacent exposures AND two adjacent deliveries. Compare stationary 1 m depth intervals in the new receipt frame.
    steady = face
    if previous is not None and last == i-1 and side is not None:
      mapped = prior.transfer(previous, inverse @ poses[last])
      if mapped is not None and abs(mapped-side) < 1.:
        steady = minimum(face, side)
    previous = raw["flank_lr"] if side is not None else None
    last = i
    yield t, i, {"face": face, "linked": minimum(face, values["broad"]) if recent else None,
                 "upper": minimum(face, up), "lower": minimum(face, low), "adjacent": minimum(face, up, low),
                 "checked": minimum(face, pair), "flank": flank, "gated": flank if recent else None, "steady": steady}
