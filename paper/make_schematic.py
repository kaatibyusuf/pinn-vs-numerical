"""Draws Figure 1 (PINN training loop) as a PNG. Run from the paper folder: python make_schematic.py"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#1b1f24", "#5b6470"

fig, ax = plt.subplots(figsize=(7.4, 3.5), dpi=300)
ax.set_xlim(-3, 104)
ax.set_ylim(0, 50)
ax.axis("off")


def box(x, y, w, h, text, edge, bold=False, size=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", linewidth=1.5,
                                edgecolor=edge, facecolor="white"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.4)


def arrow(p, q, color=MUTED):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, linewidth=1.5, color=color,
                                 shrinkA=0, shrinkB=0))


def line(xs, ys, color=MUTED):
    ax.plot(xs, ys, color=color, linewidth=1.5, solid_capstyle="butt")


# Row 1: pipeline from coordinates to optimiser
Y1, H1 = 28, 12
box(0, Y1, 16, H1, "Coordinates\n$t$ or $(x,\\,t)$", BLUE)
box(21, Y1, 16, H1, "Neural\nnetwork $u_\\theta$", BLUE, bold=True)
box(42, Y1, 16, H1, "Prediction\n$u_\\theta(z)$", BLUE)
box(63, Y1, 16, H1, "Weighted loss\n$\\mathcal{L}(\\theta)$", YELLOW, bold=True, size=8)
box(84, Y1, 16, H1, "Optimiser\nAdam, L-BFGS", YELLOW)
for x0 in (16, 37, 58, 79):
    arrow((x0 + 0.5, Y1 + H1 / 2), (x0 + 4.5, Y1 + H1 / 2))

# Row 2: residual path and conditions/data path feeding the loss
Y2, H2 = 5, 12
box(21, Y2, 34, H2, "Automatic differentiation\nresidual  $r_\\theta=\\mathcal{N}[u_\\theta]$  gives  $\\mathcal{L}_r$", ORANGE)
box(67.5, Y2, 33, H2, "Initial/boundary conditions  $\\mathcal{L}_b$\nSensor data (if any)  $\\mathcal{L}_d$", AQUA, size=8.2)
arrow((50, Y1 - 0.4), (50, Y2 + H2 + 0.6), ORANGE)  # prediction -> autodiff
line([55.6, 65], [Y2 + H2 / 2, Y2 + H2 / 2], ORANGE)
arrow((65, Y2 + H2 / 2), (65, Y1 - 0.4), ORANGE)  # residual -> loss
arrow((74, Y2 + H2 + 0.6), (74, Y1 - 0.4), AQUA)  # conditions -> loss

# Parameter update loop above the pipeline
line([92, 92], [Y1 + H1 + 0.4, 46], YELLOW)
line([92, 29], [46, 46], YELLOW)
arrow((29, 46), (29, Y1 + H1 + 0.6), YELLOW)
ax.text(60.5, 47.6, "update parameters $\\theta$", fontsize=8.6, color=MUTED, ha="center", va="center")

fig.savefig("figures/fig_pinn_schematic.png", bbox_inches="tight", facecolor="white")
print("saved figures/fig_pinn_schematic.png")
