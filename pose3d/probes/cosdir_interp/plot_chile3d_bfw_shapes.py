"""Bottom-first + tilt widening on other SYMSOL-CHILE shapes (cosine GATr, 14x14 map, start s_h 120; pyr13: 28x28, 200).

(a) stage A, exact bottom views: validation median per epoch for every run (seed 0 of pyr10 / prism10 / pyr13 stopped
    after its first session; seed 1 of pyr10 and prism10 ran 240 epochs). Dashed: guessing levels 90/n.
(b) tilt limit against epochs since widening began: pyr10 seed 1 (this run) and pyr7 (bottom-first run, then the
    widening run that continued it).
(c) pyr10 seed 1: validation median per 4-deg tilt bin and epoch (bin 0 = tilt <= 5 deg); black contour = 3-deg gate.
Inputs results/chile3d_bfw_session1.json, results/chile3d_pyr10_bfw_seed1.json, results/chile3d_prism10_bfw_seed1.json,
results/chile3d_pyr7_widen.json; writes ../../reports/figures/cosdir_chile3d_bfw_shapes.png."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.colors as mc, matplotlib.ticker as mt
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e3df"
S0 = json.load(open(os.path.join(R, "chile3d_bfw_session1.json")))["runs"]
P10 = json.load(open(os.path.join(R, "chile3d_pyr10_bfw_seed1.json")))
PR10 = json.load(open(os.path.join(R, "chile3d_prism10_bfw_seed1.json")))
W7 = json.load(open(os.path.join(R, "chile3d_pyr7_widen.json")))

fig = plt.figure(figsize=(13, 8.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.38, wspace=0.22)

# (a) stage A
ax = fig.add_subplot(gs[0, 0])
def curve(d):
    e = sorted(int(k) for k, v in d["epochs"].items() if v.get("stage") == "A")
    return e, [d["epochs"][str(k)]["median"] for k in e]
runs = [("pyr10 seed 0", list(range(1, len(S0["pyr10"]["mre"]) + 1)), S0["pyr10"]["mre"], "#9cc3f0", 1.2),
        ("prism10 seed 0", list(range(1, len(S0["prism10"]["mre"]) + 1)), S0["prism10"]["mre"], "#f6b48f", 1.2),
        ("pyr13 seed 0 (28x28)", list(range(1, len(S0["pyr13"]["mre"]) + 1)), S0["pyr13"]["mre"], "#b9b0f0", 1.2),
        ("prism10 seed 1", *curve(PR10), "#f47230", 1.8),
        ("pyr10 seed 1", *curve(P10), "#257de0", 2.2)]
for lab, x, y, c, lw in runs:
    ax.plot(x, y, color=c, lw=lw, label=lab)
for g, t, yy in ((9.0, "guessing level n = 10: 9.0°", 11.2), (90 / 13, "n = 13: 6.9°", 5.9)):
    ax.axhline(g, color=INK2, ls="--", lw=0.9); ax.text(120, yy, t, ha="center", fontsize=8, color=INK2)
ax.axhline(3.0, color=INK2, ls=":", lw=0.9); ax.text(239, 3.1, "gate 3°", ha="right", fontsize=8, color=INK2)
ax.set_yscale("log"); ax.set_ylim(1.5, 70); ax.set_yticks([2, 3, 6, 9, 20, 40]); ax.set_yticklabels(["2°", "3°", "6°", "9°", "20°", "40°"]); ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xlim(0, 240); ax.set_xlabel("epoch (6,750 bottom views each)"); ax.set_ylabel("bottom-view median")
ax.grid(color=GRID, lw=0.8); [ax.spines[s].set_visible(False) for s in ("top", "right")]
ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.92))
ax.set_title("(a) stage A, exact bottom views: only pyr10 seed 1 breaks through (epoch 35)", loc="left", fontsize=10, color=INK)

# (b) tilt limit vs epochs since widening
ax = fig.add_subplot(gs[0, 1])
e10 = sorted(int(k) for k, v in P10["epochs"].items() if "tilt_limit" in v)
ax.step([e - e10[0] for e in e10], [P10["epochs"][str(e)]["tilt_limit"] for e in e10], where="post", color="#257de0", lw=2, label="pyr10 seed 1")
e7 = sorted(int(k) for k in W7["tilt_limit"]); ax.step([e - e7[0] for e in e7], [W7["tilt_limit"][str(e)] for e in e7], where="post", color="#00b894", lw=2, label="pyr7 (widening run)")
ax.text(e10[-1] - e10[0], P10["epochs"][str(e10[-1])]["tilt_limit"] + 3, f"{P10['epochs'][str(e10[-1])]['tilt_limit']:g}°", ha="right", fontsize=9, color=INK)
ax.text(e7[-1] - e7[0], W7["tilt_limit"][str(e7[-1])] + 3, f"{W7['tilt_limit'][str(e7[-1])]:g}°", ha="right", fontsize=9, color=INK)
ax.axhline(90, color=INK2, ls=":", lw=0.9); ax.text(2, 92, "side view (90°)", fontsize=8, color=INK2)
ax.set_xlabel("epochs since widening began"); ax.set_ylabel("tilt limit (deg)"); ax.set_ylim(0, 115)
ax.grid(color=GRID, lw=0.8); [ax.spines[s].set_visible(False) for s in ("top", "right")]
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("(b) tilt limit: pyr10 widens past the side view", loc="left", fontsize=10, color=INK)

# (c) per-bin heatmap pyr10
ax = fig.add_subplot(gs[1, :])
eb = sorted(int(k) for k, v in P10["epochs"].items() if "bins" in v)
nb = max(max(int(b) for b in P10["epochs"][str(e)]["bins"]) for e in eb) + 1
M = np.full((nb, len(eb)), np.nan)
for j, e in enumerate(eb):
    for k, v in P10["epochs"][str(e)]["bins"].items(): M[int(k), j] = v
cmap = mc.LinearSegmentedColormap.from_list("blue_seq", ["#e8f1fc", "#9cc3f0", "#257de0", "#0b3d7a"]); cmap.set_bad("white")
ex = np.r_[np.array(eb) - 0.5, eb[-1] + 0.5]; ey = np.r_[0, 5 + 4 * np.arange(nb)]
im = ax.pcolormesh(ex, ey, np.ma.masked_invalid(M), cmap=cmap, norm=mc.LogNorm(vmin=0.5, vmax=9.0), shading="flat")
ax.contour(np.array(eb), (ey[:-1] + ey[1:]) / 2, np.nan_to_num(M, nan=0), levels=[3.0], colors=[INK], linewidths=0.9)
ax.axvline(135.5, color=INK2, ls="--", lw=0.8); ax.text(136.5, 3, "session 2", fontsize=8, color=INK2)
ax.set_xlim(eb[0] - 0.5, eb[-1] + 0.5); ax.set_ylim(0, ey[-1]); ax.set_yticks([0, 30, 60, 90])
ax.set_xlabel("epoch"); ax.set_ylabel("tilt bin (deg)")
cb = fig.colorbar(im, ax=ax, pad=0.01, shrink=0.9); cb.set_ticks([0.5, 1, 2, 3, 6, 9]); cb.set_ticklabels(["0.5°", "1°", "2°", "3° gate", "6°", "9° guess"]); cb.ax.yaxis.set_minor_formatter(mt.NullFormatter())
f = P10["final_32sample"]
ax.set_title(f"(c) pyr10 seed 1, median per tilt bin; final 32-sample evaluation over tilts 0-101°: median {f['median']:.2f}°, acc@15 {f['acc15']:.3f}",
             loc="left", fontsize=10, color=INK)
fig.savefig(os.path.join(HERE, "../../reports/figures/cosdir_chile3d_bfw_shapes.png"), dpi=200, facecolor="white", bbox_inches="tight")
print("ok")
