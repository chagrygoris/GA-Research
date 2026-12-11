"""Bottom-first curriculum on the 3D 7-gonal pyramid: validation median against training images seen. Stage A trains on
exact bottom views (tilt 0) until the median on bottom views falls below 3 deg, then stage B on views with tilt uniform
on [0, 5] deg (validated on such views). Compared with the gated curriculum (trained from scratch on tilt <= 10 deg,
never learned) and the earlier exact-bottom-view run of the same model (s_h 100). Dashed: guessing level 90/7 = 12.9 deg.
Inputs results/chile3d_pyr7_bottomfirst.json, results/chile3d_pyr7_gated.json; writes
../../reports/figures/cosdir_chile3d_bottomfirst.png."""
import json, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as mt
HERE = os.path.dirname(os.path.abspath(__file__))
B = json.load(open(os.path.join(HERE, "results", "chile3d_pyr7_bottomfirst.json")))
G = json.load(open(os.path.join(HERE, "results", "chile3d_pyr7_gated.json")))
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.axhline(90 / 7, color="#52514e", ls="--", lw=1); ax.text(1.5e4, 90 / 7 * 1.08, "guessing level 12.9°", fontsize=8.5, color="#52514e")
x = [(i + 1) * G["bottom_view_reference"]["images_per_epoch"] for i in range(len(G["bottom_view_reference"]["mre"]))]
ax.plot(x, G["bottom_view_reference"]["mre"], color="#eda100", lw=1.2, label=f"exact bottom view only, earlier run (final {G['bottom_view_reference']['final']:.2f}°)")
x = [(i + 1) * 10000 for i in range(len(G["mre"]))]
ax.plot(x, G["mre"], color="#e34948", lw=1.2, label=f"gated curriculum from scratch, tilt ≤ 10° (final {G['final']:.2f}°)")
n, k = B["images_per_epoch"], B["switch_epoch"]
x = [(i + 1) * n for i in range(len(B["mre"]))]
ax.plot(x[:k], B["mre"][:k], color="#2a78d6", lw=2, label="bottom-first, stage A: exact bottom views")
ax.plot(x[k - 1:], B["mre"][k - 1:], color="#1baf7a", lw=2, label=f"bottom-first, training on tilt 0–5°, scored on bottom views (final {B['final_32sample_median']:.2f}°)")
ax.axvline(x[k - 1], color="#9a9890", ls=":", lw=1.2); ax.text(x[k - 1] * 1.05, 40, "gate passed:\ntraining on tilts 0–5°", fontsize=8.5, color="#52514e")
xt = len(B["mre"]) * n + 6750; T = B["tilted_heldout_epoch67"]
ax.plot([xt], [T["overall"]], marker="*", ms=13, color="#6250d6", ls="none", label=f"held-out tilted views ≤ 9°, 1 epoch later ({T['overall']:.2f}°)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.3, 90); ax.set_yticks([0.5, 1, 3, 10, 30])
ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}°")); ax.yaxis.set_minor_formatter(mt.NullFormatter())
ax.set_xlabel("training images seen (log scale)"); ax.set_ylabel("validation median error (log scale)"); ax.grid(color="#e4e3df", lw=0.8)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
ax.set_title("3D 7-gonal pyramid: the turn learned on bottom views carries over to small tilts", loc="left", fontsize=11)
fig.tight_layout(); out = os.path.join(HERE, "../../reports/figures/cosdir_chile3d_bottomfirst.png"); fig.savefig(out, dpi=200, facecolor="white"); print(out)
