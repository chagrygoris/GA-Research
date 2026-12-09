"""Why identical cosine-GATr runs break through the bottom-view plateau at very different times, or never.

(a) Validation median / guessing level (90/n) per epoch for runs that differ only in the seed: the 13-gon at 28x28
    (seeds 0, 1, 2) and the 10-gonal pyramid in the bottom-first runs (seeds 0, 1). Losses give no warning (not drawn:
    train and val loss stay within 0.05 of each other on every plateau, so there is no overfitting either).
(b) The same breakthroughs aligned at the epoch where the ratio first drops below 0.5: the fall itself always takes
    3-8 epochs, wherever it starts, so the seed spread is all in the waiting time.
(c) The hidden variable u, the turn-coherent n-lobe amplitude on the sphere tokens, from the saved snapshots:
    u = mean over the resolved rings of coherence * sqrt(share), where share is the fraction of a ring's token-feature
    variance at azimuthal frequency n and coherence is how well the phase of that component follows n * theta (diag2.py).
    Marker x = breakthrough epoch. Grey band: u at which the breakthrough starts in both runs that had one.
Input results/seed_spread.json; writes ../../reports/figures/cosdir_seed_spread.png."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as mt
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "seed_spread.json")))
INK2, GRID = "#6b6b6b", "#e4e3df"
def ratio(k):
    r = D["runs"][k]; return np.array(r["median"]) / r["guess"]
def style(ax):
    ax.grid(color=GRID, lw=0.8); [ax.spines[s].set_visible(False) for s in ("top", "right")]

fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(wspace=0.25))
SER = [("13gon_g28_seed1", "13-gon 28x28, seed 1", "#257de0"), ("13gon_g28_seed0", "13-gon 28x28, seed 0", "#7fb2ec"),
       ("13gon_g28_seed2", "13-gon 28x28, seed 2 (never)", "#b9cfe9"),
       ("pyr10_bfw_seed1", "pyr10 bottom-first, seed 1", "#f47230"), ("pyr10_bfw_seed0", "pyr10 bottom-first, seed 0 (never)", "#f6b48f")]
ax = axs[0]
for k, lab, c in SER:
    r = ratio(k); ax.plot(np.arange(1, len(r) + 1), r, color=c, lw=1.4, label=lab)
ax.axhline(1, color=INK2, ls="--", lw=0.9); ax.set_ylim(0, 1.6); ax.set_xlim(0, 240)
ax.set_xlabel("epoch"); ax.set_ylabel("median / guessing level 90/n"); ax.set_title("(a) same settings, different seeds", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="upper right"); style(ax)

ax = axs[1]
BR = [("13gon_g28_seed1", "13-gon s1, onset epoch 84", "#257de0"), ("13gon_g28_seed0", "13-gon s0, epoch 185", "#7fb2ec"),
      ("pyr10_bfw_seed1", "pyr10 s1, epoch 34", "#f47230"), ("10gon_g14_s120_seed0", "10-gon 14x14, epoch 180", "#3f9e5a"),
      ("7gon_g14_s100", "7-gon s_h 100, epoch 71", "#8a63d2")]
for k, lab, c in BR:
    r = ratio(k); b = int(np.where(r < 0.5)[0][0]) if (r < 0.5).any() else len(r) - 1
    if k == "10gon_g14_s120_seed0": b = len(r) - 1  # reaches 0.52 at its last epoch
    x = np.arange(len(r)) - b; m = (x >= -25) & (x <= 15)
    ax.plot(x[m], r[m], color=c, lw=1.6, label=lab)
ax.axhline(1, color=INK2, ls="--", lw=0.9); ax.axvline(0, color=INK2, ls=":", lw=0.9)
ax.set_ylim(0, 1.3); ax.set_xlabel("epochs from the drop below 0.5 x guessing level"); ax.set_title("(b) the fall itself is fast and uniform", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="lower left"); style(ax)

ax = axs[2]
U = [("10gon_g14_s120_seed0", "10-gon 14x14 s_h 120 (breaks ~178)", "#3f9e5a", 178), ("13gon_g28_seed1", "13-gon 28x28 seed 1 (breaks ~80)", "#257de0", 80),
     ("7gon_g14_s60_frozen", "7-gon s_h 60 frozen (stopped at 120)", "#8a63d2", None), ("7gon_g14_s60_trace", "7-gon s_h 60 learned (stopped at 120)", "#c4b1ec", None),
     ("7gon_g14_s30_free", "7-gon s_h 30 free (stopped at 60)", "#999999", None),
     ("13gon_g14_s200_seed0", "13-gon 14x14 s_h 200 at 180 (never)", "#e0457b", None), ("10gon_g14_spread", "10-gon spread s_h at 180 (never)", "#f6b48f", None)]
ax.axhspan(0.17, 0.29, color="#eeeeee", zorder=0); ax.text(3, 0.21, "breakthrough starts", fontsize=7.5, color=INK2)
for k, lab, c, be in U:
    p = D["u"][k]; e = [q["epoch"] for q in p]; u = [q["u"] for q in p]
    ax.plot(e, u, "-o", color=c, lw=1.4, ms=4, label=lab)
    if be: ax.plot([be], [np.interp(be, e, u)], "x", color="k", ms=7)
ax.set_yscale("log"); ax.set_ylim(1.5e-3, 1.2); ax.set_xlim(0, 190)
ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xlabel("epoch (snapshot)"); ax.set_ylabel("turn-coherent amplitude u"); ax.set_title("(c) what grows during the plateau", fontsize=10, loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5)); style(ax)
out = os.path.join(HERE, "..", "..", "reports", "figures", "cosdir_seed_spread.png")
fig.savefig(out, dpi=150, bbox_inches="tight"); print(out)
