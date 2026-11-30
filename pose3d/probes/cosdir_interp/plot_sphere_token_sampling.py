"""How finely the 368 sphere tokens sample an n-fold pattern around the optical axis (bottom view).

The tokens are the HEALPix nside 8 pixel centres with z > 0 (models/so3fourier_head.py, hemisphere_grid): 15 rings
around the optical axis e3, holding 4, 8, ..., 28 tokens and then 32 tokens each. On the bottom view the n-fold
pattern of the pyramid lies on such rings, as cos(n phi + c), where phi is the azimuth about e3. A ring of N equally
spaced tokens resolves frequency n only if N > 2n (sampling limit); otherwise cos(n phi) is aliased to the frequency
min(n mod N, N - n mod N) and looks like a pattern with fewer lobes.
  (a) the tokens seen along the optical axis, each ring coloured by the n-fold patterns it can resolve;
  (b) tokens per ring against the limits 2 x 7 = 14 and 2 x 13 = 26;
  (c) the 20-token ring at colatitude 29.6 deg: the token samples of a 13-fold pattern lie exactly on a 7-fold curve.
Writes ../../reports/figures/cosdir_sphere_token_sampling.png."""
import os, numpy as np, healpy as hp, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e4e3df"
C_BOTH, C_SEVEN, C_NONE = "#257de0", "#00b894", "#f47230"     # validated (scripts/validate_palette.js, light)

x, y, z = hp.pix2vec(8, np.arange(hp.nside2npix(8)))
keep = z > 1e-9; x, y, z = x[keep], y[keep], z[keep]
theta = np.degrees(np.arccos(z)); phi = np.arctan2(y, x) % (2 * np.pi)
rings = sorted(set(np.round(theta, 3)))
count = {r: int((np.round(theta, 3) == r).sum()) for r in rings}
assert len(x) == 368 and len(rings) == 15

def cls(n_tok):
    return C_BOTH if n_tok > 26 else C_SEVEN if n_tok > 14 else C_NONE

fig = plt.figure(figsize=(13.5, 4.7))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.45], wspace=0.32)

# (a) top-down view
ax = fig.add_subplot(gs[0])
for r in rings:
    t = np.linspace(0, 2 * np.pi, 200); s = np.sin(np.radians(r))
    ax.plot(s * np.cos(t), s * np.sin(t), color=GRID, lw=0.8, zorder=1)
for r in rings:
    m = np.round(theta, 3) == r
    ax.scatter(x[m], y[m], s=14, color=cls(count[r]), edgecolor="white", linewidth=0.6, zorder=3)
ax.scatter([0], [0], marker="+", s=80, color=INK, zorder=4)
ax.set_aspect("equal"); ax.set_xlim(-1.08, 1.08); ax.set_ylim(-1.08, 1.08); ax.axis("off")
ax.set_title("(a) the 368 sphere tokens, seen along the\noptical axis (+; radius = sin colatitude)", fontsize=10, loc="left", color=INK)

# (b) tokens per ring
ax = fig.add_subplot(gs[1])
for r in rings:
    ax.bar(r, count[r], width=4.2, color=cls(count[r]), edgecolor="white", linewidth=2)
for lim, n in ((14, 7), (26, 13)):
    ax.axhline(lim, color=INK2, ls="--", lw=1)
    ax.text(1.5, lim + 0.7, f"{n} lobes:\n> {lim}", fontsize=8, color=INK2, ha="left", va="bottom", linespacing=1.1)
ax.set_xlim(0, 90); ax.set_ylim(0, 36); ax.set_xlabel("ring colatitude (degrees from the optical axis)")
ax.set_ylabel("tokens on the ring"); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_title("(b) tokens per ring against the sampling limit", fontsize=10, loc="left", color=INK)

# (c) aliasing on the 20-token ring
ax = fig.add_subplot(gs[2])
r20 = [r for r in rings if count[r] == 20][0]
m = np.round(theta, 3) == r20; pk = np.sort(phi[m]); phi0 = pk[0]
f = np.linspace(0, 2 * np.pi, 1000)
ax.plot(np.degrees(f), np.cos(13 * f), color=C_NONE, lw=1.6, label="13-fold pattern  cos 13φ")
ax.plot(np.degrees(f), np.cos(7 * f - 20 * phi0), color=INK2, lw=1.4, ls="--", label="7-fold curve through the same samples")
ax.scatter(np.degrees(pk), np.cos(13 * pk), s=46, color=INK, edgecolor="white", linewidth=1.5, zorder=4, label="the 20 tokens of this ring")
assert np.allclose(np.cos(13 * pk), np.cos(7 * pk - 20 * phi0))
ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 60)); ax.set_ylim(-1.2, 1.2); ax.set_yticks([-1, 0, 1])
ax.set_xlabel("azimuth φ about the optical axis (degrees)"); ax.set_ylabel("pattern value")
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
ax.set_title(f"(c) ring at {r20:.1f}°, 20 tokens: 13 lobes are sampled\nexactly like 7 lobes (aliasing)", fontsize=10, loc="left", color=INK)

fig.legend(handles=[Line2D([], [], marker="o", ls="none", color=c, markersize=7, label=l) for c, l in
                    ((C_BOTH, "ring resolves 7 and 13 lobes (≥ 28 tokens)"), (C_SEVEN, "ring resolves 7 lobes only (16–24 tokens)"),
                     (C_NONE, "ring resolves neither (≤ 12 tokens)"))],
           loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.1))
fig.suptitle("368 sphere tokens (HEALPix nside 8): 7 lobes are resolved on 12 of 15 rings, 13 lobes only on the 9 outermost",
             x=0.01, ha="left", fontsize=11.5, color=INK, y=1.02)
fig.subplots_adjust(bottom=0.26)
out = os.path.join(HERE, "../../reports/figures/cosdir_sphere_token_sampling.png")
fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight"); print(out)
print({round(r, 1): count[r] for r in rings})
