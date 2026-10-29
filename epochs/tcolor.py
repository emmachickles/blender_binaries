"""Temperature -> colour used to tint the J1138 per-night disc and spot (blackbody-like ramp, violet above 1e5 K).
Pure python (imported by Blender and by matplotlib code)."""
import math

# (log10 T, (r, g, b)) anchors, linear in log T between them, clamped outside
ANCHORS = [(3.3, (0.55, 0.12, 0.05)), (3.6, (0.95, 0.45, 0.15)), (3.9, (1.00, 0.82, 0.55)),
           (4.1, (0.96, 0.95, 0.92)), (4.5, (0.62, 0.76, 1.00)), (5.0, (0.36, 0.46, 1.00)), (6.0, (0.72, 0.30, 1.00))]
LOGT_MIN, LOGT_MAX = ANCHORS[0][0], ANCHORS[-1][0]


def tcolor(T):
    lt = math.log10(max(T, 1.0))
    if lt <= ANCHORS[0][0]:
        return ANCHORS[0][1]
    for (a, ca), (b, cb) in zip(ANCHORS[:-1], ANCHORS[1:]):
        if lt <= b:
            f = (lt - a) / (b - a)
            return tuple(x + f * (y - x) for x, y in zip(ca, cb))
    return ANCHORS[-1][1]
