"""Header illustration, drawn with matplotlib (no AI).

A small robot (the draft model) stands on a crate and helps a big robot (the target
model) by suggesting the next tokens of a tool call in a speech bubble. The big robot
checks the suggestions: four ticks and one cross. That is speculative decoding: the small
model guesses ahead, the big one verifies and keeps what it agrees with.

    python article/make_header.py   ->  article/figures/header.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

BG = "#f1eee8"
INK = "#23303f"
PAPER = "#fbfaf7"
LINE = "#cfc7ba"
NAVY = "#2d4a63"
AMBER = "#e9a23b"
TEAL = "#2a9d8f"
CORAL = "#e0613f"


def pick(*names):
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((n for n in names if n in have), "DejaVu Sans Mono")


MONO = pick("Menlo", "SF Mono", "DejaVu Sans Mono")
rng = np.random.default_rng(3)

W, H = 16, 9
fig = plt.figure(figsize=(W, H), dpi=120)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor(BG)
ax.scatter(rng.uniform(0, W, 4000), rng.uniform(0, H, 4000), s=0.8, color="#b8ae9c", alpha=0.18, linewidths=0)


def rbox(x, y, w, h, face, edge=INK, lw=2.4, r=0.12, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=face,
                                edgecolor=edge, linewidth=lw, zorder=z))


def robot(cx, base_y, s, color, look=(0.0, 0.0), z=5):
    """Flat robot icon. cx = centre x, base_y = bottom of body, s = scale. Returns top of head."""
    bw, bh = 1.7 * s, 1.35 * s
    hw, hh = 1.9 * s, 1.45 * s
    rbox(cx - bw / 2, base_y, bw, bh, color, r=0.25 * s, z=z)
    rbox(cx - 0.35 * s, base_y + 0.45 * s, 0.7 * s, 0.45 * s, "#ffffff", lw=1.6, r=0.08 * s, z=z + 0.1)
    for side in (-1, 1):
        ax.plot([cx + side * bw / 2, cx + side * (bw / 2 + 0.45 * s)], [base_y + 0.95 * s, base_y + 0.5 * s],
                color=INK, lw=6 * s ** 0.5, solid_capstyle="round", zorder=z - 0.1)
    ax.plot([cx, cx], [base_y + bh, base_y + bh + 0.2 * s], color=INK, lw=5 * s ** 0.5, zorder=z - 0.1)
    hy = base_y + bh + 0.2 * s
    rbox(cx - hw / 2, hy, hw, hh, color, r=0.35 * s, z=z)
    rbox(cx - hw / 2 + 0.22 * s, hy + 0.25 * s, hw - 0.44 * s, hh - 0.55 * s, "#ffffff", lw=1.8, r=0.25 * s,
         z=z + 0.1)
    for ex in (-0.42 * s, 0.42 * s):
        ax.add_patch(Circle((cx + ex + look[0] * 0.06 * s, hy + 0.72 * s + look[1] * 0.06 * s), 0.2 * s,
                            facecolor=INK, edgecolor="none", zorder=z + 0.2))
        ax.add_patch(Circle((cx + ex + look[0] * 0.06 * s + 0.06 * s, hy + 0.78 * s + look[1] * 0.06 * s),
                            0.06 * s, facecolor="#ffffff", edgecolor="none", zorder=z + 0.3))
    ax.plot([cx, cx], [hy + hh, hy + hh + 0.35 * s], color=INK, lw=3 * s ** 0.5, zorder=z - 0.1)
    ax.add_patch(Circle((cx, hy + hh + 0.42 * s), 0.12 * s, facecolor=color, edgecolor=INK, lw=1.8, zorder=z))
    return hy + hh


# floor
ax.plot([0.5, W - 0.5], [0.9, 0.9], color=INK, lw=2.2, alpha=0.8, solid_capstyle="round")

# big robot (target) on the left, looking up at the suggestion
big_top = robot(4.2, 0.92, 1.45, NAVY, look=(1, 1))

# small robot (draft) on a crate on the right, holding up its guess
rbox(10.75, 0.92, 1.5, 0.75, "#c9a77c", lw=2.2, r=0.06, z=3)
ax.plot([10.75, 12.25], [1.29, 1.29], color=INK, lw=1.4, alpha=0.5, zorder=3.1)
small_top = robot(11.5, 1.67, 0.72, AMBER, look=(-1, 1))

tokens = ['{"name":', '"get_weather",', '"city":', '"Paris",', '"days":']
marks = ["ok", "ok", "ok", "ok", "no"]
cw, ch = 0.112, 0.58
widths = [len(t) * cw + 0.3 for t in tokens]
gap = 0.13
row_w = sum(widths) + gap * (len(tokens) - 1)
bw_, bh_ = row_w + 0.6, 1.9
bx, by = 6.6, 5.6
rbox(bx, by, bw_, bh_, "#ffffff", lw=2.4, r=0.3, z=6)
tail = [(11.0, by + 0.03), (11.6, by + 0.03), (11.55, small_top + 0.65)]
ax.add_patch(Polygon(tail, closed=True, facecolor="#ffffff", edgecolor="none", zorder=6.1))
ax.plot([p[0] for p in (tail[0], tail[2], tail[1])], [p[1] for p in (tail[0], tail[2], tail[1])], color=INK,
        lw=2.4, zorder=6.2, solid_joinstyle="round")

x = bx + 0.3
cy = by + bh_ - 0.35 - ch
for tok, w, m in zip(tokens, widths, marks):
    ok = m == "ok"
    rbox(x, cy, w, ch, AMBER if ok else "#ffffff", edge=INK if ok else CORAL, lw=1.8 if ok else 2.2, r=0.1, z=7)
    ax.text(x + w / 2, cy + ch / 2, tok, fontfamily=MONO, fontsize=12.5, color=INK if ok else CORAL,
            ha="center", va="center", fontweight="bold" if ok else "normal", zorder=8)
    ax.text(x + w / 2, cy - 0.45, "✓" if ok else "✗", fontsize=26, color=TEAL if ok else CORAL,
            ha="center", va="center", fontweight="bold", zorder=8)
    x += w + gap

# the big robot checks the guesses: dotted line from its face to the ticks
ax.add_patch(FancyArrowPatch((5.6, big_top - 0.45), (bx - 0.08, by + 0.55), connectionstyle="arc3,rad=-0.3",
                             arrowstyle="-|>,head_length=6,head_width=3.5", color=TEAL, lw=2.2,
                             linestyle=(0, (2, 2.5)), zorder=5))

out = Path(__file__).parent / "figures" / "header.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor=BG, dpi=120)
print(f"wrote {out}")
