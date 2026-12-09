"""n-lobed turn patterns and attention-window placement, for checkpoints that broke through and checkpoints that did not.

Input: the .npz files of window_coverage.py in WC (env, default the scratchpad folder wc/) and results/seed_spread.json.
Writes results/window_coverage.json and two figures in ../../reports/figures/:

cosdir_nlobe_patterns.png  one disc per checkpoint, the hemisphere in azimuthal projection (distance from the centre =
  polar angle from the optical axis, 90 degrees at the rim), in the body frame at turn 0. Colour = the n-lobed turn
  pattern (`pattern` of window_coverage.py, scaled to its own maximum; red / blue = above / below the channel mean).
  The pattern is drawn for the channel whose coherent part winds n times around the rings most strongly
  (window_coverage.py, pattern-only run, files <name>_pat.npz).
  Black circles = the centres of the 32 attention windows (4 blocks x 8 heads) of the pose token, median over 40
  images, also in the body frame. They all lie on one arc (the body's y-z half-plane): the pose token gives the GATr
  only the vectors R e2 and R e3, and an equivariant layer can form a query direction only as their combination. Dashed circle = the innermost ring with more than 2n tokens (rings inside it cannot
  hold n lobes).
cosdir_window_placement.png  (a) per checkpoint, shading = where the n lobes live: per ring of constant polar angle,
  the winding amplitude A_r = sqrt(sum over channels c of |mean over the ring of c_pc exp(-i n psi_p)|^2), scaled to its
  maximum over rings (rings with at most 2n tokens cannot hold n lobes and get 0); dots = polar angle of every head's
  window centre; (b) the share of heads whose centre is on a ring with A_r above half its maximum; (c) the window concentration: the learned inverse temperature s_h of every head (the
  angular kernel exp(s_h cos(angle)) is a von Mises-Fisher window with concentration exactly s_h) and the degree-n
  pass a_n = i_n(s_h) / i_0(s_h) (i_n: modified spherical Bessel function), the fraction of an n-lobed signal of unit
  amplitude that survives the window."""
import json, os, glob, numpy as np, matplotlib
from scipy.special import ive
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
WC = os.environ.get("WC", "/tmp/claude-0/-home-user-GA-Research/47fc9bb1-1306-56b6-a408-21242df5b300/scratchpad/wc")
INK2, GRID = "#6b6b6b", "#e4e3df"
U = json.load(open(os.path.join(R, "seed_spread.json")))["u"]
# (file, label, state, u-series key, epoch) state: "broken" = after breakthrough, "pre" = same run before it, "never"
CK = [("b10_e010", "10-gon e10", "pre", "10gon_g14_s120_seed0", 10), ("b10_e030", "10-gon e30", "pre", "10gon_g14_s120_seed0", 30),
      ("b10_e090", "10-gon e90", "pre", "10gon_g14_s120_seed0", 90), ("b10_e120", "10-gon e120", "pre", "10gon_g14_s120_seed0", 120),
      ("b10_e150", "10-gon e150", "pre", "10gon_g14_s120_seed0", 150), ("b10_e180", "10-gon e180", "broken", "10gon_g14_s120_seed0", 180),
      ("b10_e240", "10-gon e240", "broken", None, 240),
      ("g13s1_e060", "13-gon 28x28 e60", "pre", "13gon_g28_seed1", 60), ("g13s1_e075", "13-gon 28x28 e75", "pre", "13gon_g28_seed1", 75),
      ("g13s1_e090", "13-gon 28x28 e90", "broken", "13gon_g28_seed1", 90), ("g13s1_e145", "13-gon 28x28 e145", "broken", "13gon_g28_seed1", 145),
      ("b13_g14_e180", "13-gon 14x14 e180", "never", "13gon_g14_s200_seed0", 180), ("b10spr_e180", "10-gon spread s_h e180", "never", "10gon_g14_spread", 180),
      ("g7_trace_e120", "7-gon s_h 60 e120", "never", "7gon_g14_s60_trace", 120), ("g7_frozen_e120", "7-gon s_h 60 frozen e120", "never", "7gon_g14_s60_frozen", 120),
      ("g7_s30", "7-gon s_h 30 e120", "never", None, 120), ("g7_s60", "7-gon s_h 60 e120 (broke)", "broken", None, 120)]
CK = [c for c in CK if os.path.exists(os.path.join(WC, c[0] + ".npz"))]
COL = {"broken": "#257de0", "pre": "#9aa0a6", "never": "#e0457b"}

def load(f):
    d = np.load(os.path.join(WC, f + ".npz")); n = int(d["n"]); pts = d["pts"]; c = d["centre"]; th = d["theta"]
    psi = np.arctan2(c[..., 1], c[..., 0]) - th[None, None]                # body-frame azimuth
    pol = np.arccos(np.clip(c[..., 2], -1, 1))
    pol_m = np.median(pol, -1); psi_m = np.angle(np.exp(1j * psi).mean(-1))
    lock = np.abs(np.exp(1j * psi).mean(-1))
    z = np.round(pts[:, 2], 4); zs = np.unique(z)[::-1]; cnt = np.array([(z == v).sum() for v in zs])
    inner = np.degrees(np.arccos(zs[np.argmax(cnt > 2 * n)]))
    cen = np.stack([np.sin(pol_m) * np.cos(psi_m), np.sin(pol_m) * np.sin(psi_m), np.cos(pol_m)], -1)  # (B, H, 3)
    near = np.argmax(cen.reshape(-1, 3) @ pts.T, -1)
    dp = np.load(os.path.join(WC, f + "_pat.npz")) if os.path.exists(os.path.join(WC, f + "_pat.npz")) else d
    pat = dp["pattern"] / np.abs(dp["pattern"]).max(); coh = dp["coh"] if "coh" in dp else None
    az = np.arctan2(pts[:, 1], pts[:, 0]); A = np.zeros(len(zs)); rp = np.degrees(np.arccos(np.clip(zs, -1, 1)))
    if coh is not None:
        for k, v in enumerate(zs):
            idx = np.where(z == v)[0]
            if len(idx) > 2 * n: A[k] = np.linalg.norm((coh[idx] * np.exp(-1j * n * az[idx])[:, None]).mean(0))
    A = A / max(A.max(), 1e-12)
    rid = np.argmin(np.abs(rp[None] - np.degrees(pol_m).ravel()[:, None]), 1)
    seen = (A[rid] > 0.5).reshape(pol_m.shape).astype(float)
    s = d["s_h"]; a_n = ive(n + 0.5, s) / ive(0.5, s)   # i_n / i_0 = I_{n+1/2} / I_{1/2}, scaled to avoid overflow
    return dict(A=A, ring_polar=rp, n=n, pts=pts, pat=pat, pol=np.degrees(pol_m), psi=psi_m, lock=lock, inner=inner, seen=seen, s_h=s, a_n=a_n,
                r2max=float(d["pattern_r2"].max()))

D = {c[0]: load(c[0]) for c in CK}
def xy(pol_deg, psi):
    r = pol_deg / 90; return r * np.cos(psi), r * np.sin(psi)

# figure 1: patterns
cols = 6; rows = int(np.ceil(len(CK) / cols))
fig, axs = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.85 * rows))
for ax in axs.flat: ax.axis("off")
for ax, (f, lab, st, uk, ep) in zip(axs.flat, CK):
    d = D[f]; p = d["pts"]; pol = np.degrees(np.arccos(np.clip(p[:, 2], -1, 1))); x, y = xy(pol, np.arctan2(p[:, 1], p[:, 0]))
    ax.scatter(x, y, c=d["pat"], cmap="RdBu_r", vmin=-1, vmax=1, s=14, linewidths=0)
    t = np.linspace(0, 2 * np.pi, 200); ax.plot(np.cos(t), np.sin(t), color=INK2, lw=0.6)
    ri = d["inner"] / 90; ax.plot(ri * np.cos(t), ri * np.sin(t), color=INK2, lw=0.6, ls="--")
    cx, cy = xy(d["pol"].ravel(), d["psi"].ravel()); ax.scatter(cx, cy, facecolors="none", edgecolors="k", s=26, linewidths=0.9)
    u = None
    if uk: u = next((q["u"] for q in U[uk] if q["epoch"] == ep), None)
    ax.set_title(lab + ("\nu = %.3f" % u if u is not None else "\n ") , fontsize=8, color=COL[st])
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_aspect("equal")
fig.suptitle("n-lobed turn pattern on the sphere tokens (colour) and the 32 attention-window centres (circles), body frame at turn 0;"
             " title colour: blue = after breakthrough, grey = same run before it, red = never broke through", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(os.path.join(HERE, "..", "..", "reports", "figures", "cosdir_nlobe_patterns.png"), dpi=150); plt.close(fig)

# figure 2: placement statistics
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw=dict(wspace=0.35))
yl = [c[1] for c in CK]; yy = np.arange(len(CK))[::-1]
ax = axs[0]
for y0, (f, lab, st, *_) in zip(yy, CK):
    d = D[f]
    for k, (pp, a) in enumerate(zip(d["ring_polar"], d["A"])):
        ax.add_patch(plt.Rectangle((pp - 2.7, y0 - 0.45), 5.4, 0.9, color="#3f9e5a", alpha=float(a) * 0.55, lw=0))
    ax.scatter(d["pol"].ravel(), np.full(d["pol"].size, y0) + np.random.default_rng(0).uniform(-0.25, 0.25, d["pol"].size),
                         s=9, color=COL[st], alpha=0.8)
    ax.plot([d["inner"]] * 2, [y0 - 0.4, y0 + 0.4], color="k", lw=1)
ax.set_yticks(yy); ax.set_yticklabels(yl, fontsize=7.5); ax.set_xlim(0, 90); ax.set_xlabel("polar angle of window centre (deg)")
ax.set_title("(a) green = where the n lobes live (per ring), dots = the 32 window\ncentres, black tick = innermost ring that can hold n lobes", fontsize=9, loc="left")
ax.grid(color=GRID, lw=0.8, axis="x")
ax = axs[1]
frac = [float((D[f]["seen"] > 0.3).mean()) for f, *_ in CK]
ax.barh(yy, frac, color=[COL[c[2]] for c in CK]); ax.set_yticks(yy); ax.set_yticklabels(yl, fontsize=7.5)
ax.set_xlim(0, 1); ax.set_xlabel("share of heads centred on a ring with A_r > 0.5 x max")
ax.set_title("(b) do the windows sit on the lobes?", fontsize=9, loc="left"); ax.grid(color=GRID, lw=0.8, axis="x")
ax = axs[2]
for y0, (f, lab, st, *_) in zip(yy, CK):
    d = D[f]; ax.scatter(d["a_n"].ravel(), np.full(d["a_n"].size, y0), s=9, color=COL[st], alpha=0.7)
ax.set_yticks(yy); ax.set_yticklabels(yl, fontsize=7.5); ax.set_xlim(0, 1); ax.set_xlabel("degree-n pass a_n = i_n(s_h) / i_0(s_h), per head")
ax.set_title("(c) how much of an n-lobed signal each window passes", fontsize=9, loc="left"); ax.grid(color=GRID, lw=0.8, axis="x")
fig.savefig(os.path.join(HERE, "..", "..", "reports", "figures", "cosdir_window_placement.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

out = {f: dict(label=lab, state=st, n=D[f]["n"], inner_ring_deg=float(D[f]["inner"]), pattern_r2_max=D[f]["r2max"],
               centre_polar_deg=np.round(D[f]["pol"], 1).tolist(), body_lock=np.round(D[f]["lock"], 3).tolist(),
               on_lobes=D[f]["seen"].astype(int).tolist(), lobe_ring_amplitude=np.round(D[f]["A"], 3).tolist(), ring_polar_deg=np.round(D[f]["ring_polar"], 1).tolist(), s_h=np.round(D[f]["s_h"], 1).tolist(), a_n=np.round(D[f]["a_n"], 3).tolist())
       for f, lab, st, *_ in CK}
json.dump(out, open(os.path.join(R, "window_coverage.json"), "w"), indent=0)
for f, lab, st, *_ in CK:
    d = D[f]; outer = d["pol"] >= d["inner"]
    print(f"{lab:26s} {st:6s} heads on resolvable rings {outer.sum():2d}/32  polar med {np.median(d['pol']):5.1f}  on lobes {d['seen'].mean():.2f}  lobe ring {d['ring_polar'][d['A'].argmax()]:.0f}deg"
          f"  a_n med {np.median(d['a_n']):.2f}  s_h med {np.median(d['s_h']):6.1f}  lock med {np.median(d['lock']):.2f}  patR2max {d['r2max']:.2f}")
