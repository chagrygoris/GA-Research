"""Tilt-widening run on the 3D 7-gonal pyramid (cosine GATr; continues the bottom-first run from epoch 66).

The tilt limit T (largest angle between the pyramid's axis and the camera axis that is drawn) starts at 9 deg and
grows by 4 deg whenever the validation median of the newest 4-deg tilt bin and the overall median are both below
3 deg. Bins: 0 = tilt <= 5 deg, k = (5 + 4(k-1), 5 + 4k] deg; scored every epoch on held-out views.
  top:    tilt limit against epoch (step line);
  bottom: validation median per tilt bin and epoch (heatmap, log colour scale; blank = bin not yet drawn).
Input results/chile3d_pyr7_widen.json; writes ../../reports/figures/cosdir_chile3d_widen.png."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.colors as mc
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "chile3d_pyr7_widen.json")))
INK, INK2, GRID, BLUE = "#1f1f1f", "#6b6b6b", "#e4e3df", "#257de0"
ep = sorted(int(e) for e in D["tilt_bins"]); T = [D["tilt_limit"][str(e)] for e in ep]
nb = max(max(int(k) for k in D["tilt_bins"][str(e)]) for e in ep) + 1
M = np.full((nb, len(ep)), np.nan)
for j, e in enumerate(ep):
    for k, v in D["tilt_bins"][str(e)].items(): M[int(k), j] = v
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.6], hspace=0.08))
a1.step(ep, T, where="post", color=BLUE, lw=2)
a1.set_ylabel("tilt limit (deg)"); a1.set_ylim(0, 90); a1.set_yticks([0, 20, 40, 60, 80]); a1.grid(color=GRID, lw=0.8)
for sp in ("top", "right"): a1.spines[sp].set_visible(False)
a1.text(ep[-1], T[-1] + 3, f"{T[-1]:g}°", ha="right", color=INK, fontsize=10)
a1.set_title("3D 7-gonal pyramid, bottom-first then tilt widening: the turn is resolved up to 81° of tilt (final median 0.7-2.8° per bin)",
             loc="left", fontsize=11, color=INK)
cmap = mc.LinearSegmentedColormap.from_list("blue_seq", ["#e8f1fc", "#9cc3f0", "#257de0", "#0b3d7a"])
cmap.set_bad("white")
edges_x = np.r_[np.array(ep) - 0.5, ep[-1] + 0.5]
edges_y = np.r_[0, 5 + 4 * np.arange(nb)]
im = a2.pcolormesh(edges_x, edges_y, np.ma.masked_invalid(M), cmap=cmap, norm=mc.LogNorm(vmin=0.5, vmax=12.9), shading="flat")
cs = a2.contour(np.array(ep), (edges_y[:-1] + edges_y[1:]) / 2, np.nan_to_num(M, nan=0), levels=[3.0], colors=[INK], linewidths=1)
a2.set_ylabel("tilt bin (deg)"); a2.set_xlabel("epoch (67 = first epoch after the bottom-first run)")
a2.set_ylim(0, edges_y[-1]); a2.set_yticks([0, 20, 40, 60, 80])
cb = fig.colorbar(im, ax=[a1, a2], location="right", shrink=0.55, anchor=(0, 0.0), pad=0.02)
cb.set_ticks([0.5, 1, 2, 3, 6, 12.9]); cb.set_ticklabels(["0.5°", "1°", "2°", "3° gate", "6°", "12.9° guess"])
cb.set_label("validation median per bin")
fig.savefig(os.path.join(HERE, "../../reports/figures/cosdir_chile3d_widen.png"), dpi=200, facecolor="white", bbox_inches="tight")
print("ok", len(ep), "epochs, final limit", T[-1])
