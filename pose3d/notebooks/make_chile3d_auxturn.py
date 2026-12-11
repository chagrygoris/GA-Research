"""Bottom-first (exact tilt 0) runner with the ring-Fourier auxiliary turn-harmonic loss (pose3d/models/aux_turn_loss.py,
reports/cosdir_bottom_view.md "Why identical runs break through at different times"), for shapes whose bottom-view
breakthrough has never been reliable without it: pyr10 and pyr13 at 14x14.

Built from make_bottom_grid14_variant.make (the plain 14x14 bottom-view recipe, 368 sphere points, --dircloud_nside 8),
adding --aux_turn_loss_weight and --aux_turn_lmax to ARGS. L runs 1..Lmax regardless of n (the loss does not name the
shape's symmetry order; see aux_turn_loss.py's docstring for why).

usage: python make_chile3d_auxturn.py N S WEIGHT LMAX EPOCHS WATCHDOG_MIN OUT.ipynb [SEED] [--harmonics H] [--norm NORM]
  N: 10 or 13 (pyr10 / pyr13 bottom views, set 8 / 9). S: start s_h (120 for pyr10, 200 for pyr13 in the earlier bfw
  session). WEIGHT: aux_turn_loss_weight (try 1.0). LMAX: aux_turn_lmax (16: covers every shape in this project).
  --harmonics: comma-separated L values (e.g. 10); default all of 1..LMAX. --norm: cells (default) or per_l.

The code is the 2026-11-15 snapshot of the Kaggle dataset ga-research-offline-deps-natcos (attach it), patched by the
runner's own cell 2 and then by aux_turn_snapshot_patch.py, inserted as cell 3 together with models/aux_turn_loss.py.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_bottom_grid14_variant import make

def build(n, s, weight, lmax, epochs, watchdog, seed=0, harmonics="", norm="cells"):
    nb, name = make(n, s, likelihood=False)
    cells = nb["cells"]
    def sub(i, old, new):
        t = "".join(cells[i]["source"]); assert t.count(old) == 1, (i, old); cells[i]["source"] = t.replace(old, new)
    tag = (f"aux_w{weight}_" + (f"L{harmonics.replace(',', '-')}" if harmonics else f"lmax{lmax}")
           + ("_perl" if norm == "per_l" else "") + (f"_seed{seed}" if seed else ""))
    name2 = f"bottom{n}_gatr_cosdir_grid14_nside8_s{s}_{tag}_e{epochs}"
    sub(0, f"RUN_NAME = 'bottom{n}_gatr_spherecloud_cosdir_h8_grid14_nside8_s{s}_constlr'", f"RUN_NAME = '{name2}'")
    sub(0, "'--n_epochs', '120', '--no-symsol_likelihood',",
        f"'--n_epochs', '{epochs}', '--no-symsol_likelihood', "
        f"'--aux_turn_loss_weight', '{weight}', '--aux_turn_lmax', '{lmax}', '--aux_turn_norm', '{norm}', "
        + (f"'--aux_turn_harmonics', '{harmonics}', " if harmonics else ""))
    sub(0, "WATCHDOG_MINUTES = (240, 680)", f"WATCHDOG_MINUTES = (240, {watchdog})")
    if seed != 0:
        sub(0, "'--sync_bn', '--seed', '0']", f"'--sync_bn', '--seed', '{seed}']")
    here = os.path.dirname(os.path.abspath(__file__))
    patch_src = open(os.path.join(here, "aux_turn_snapshot_patch.py")).read()
    module_src = open(os.path.join(here, "..", "pose3d", "models", "aux_turn_loss.py")).read()
    patch_cell = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (
        "# Add the auxiliary turn-harmonic loss to the snapshot (aux_turn_snapshot_patch.py, embedded).\n"
        f"AUX_TURN_LOSS_SRC = {module_src!r}\n"
        + patch_src + "\n\napply('/kaggle/working/GA-Research/pose3d', AUX_TURN_LOSS_SRC)\n"
        "print('patched: auxiliary turn-harmonic loss')\n")}
    cells.insert(3, patch_cell)
    Ls = harmonics or f"1..{lmax}"
    cells[0]["source"] = (
        f"# AUXILIARY TURN-HARMONIC LOSS (make_chile3d_auxturn.py): {n}-gon bottom view, start s_h {s}, ring-Fourier "
        f"loss weight {weight} for L = {Ls}, averaged {'per L' if norm == 'per_l' else 'over (ring, L) cells'} "
        f"(models/aux_turn_loss.py). ETA ~3.5-4.5 h on 2xT4 ({epochs} epochs at 210-270 s). Requested by a human (2026-12-10): does "
        f"forcing the sphere-token features to carry a turn-coherent n-lobed pattern directly fix the stalls reported "
        f"in reports/cosdir_bottom_view.md's seed-spread section, instead of waiting for one to grow by chance?\n"
        + "".join(cells[0]["source"]))
    return nb, name2

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    for k in ("n", "s", "weight", "lmax", "epochs", "watchdog", "out"):
        ap.add_argument(k)
    ap.add_argument("seed", nargs="?", default="0")
    ap.add_argument("--harmonics", default="")
    ap.add_argument("--norm", default="cells", choices=("cells", "per_l"))
    a = ap.parse_args()
    nb, name = build(int(a.n), int(a.s), float(a.weight), int(a.lmax), int(a.epochs), int(a.watchdog),
                     seed=int(a.seed), harmonics=a.harmonics, norm=a.norm)
    a = [None] * 6 + [a.out]
    json.dump(nb, open(a[6], "w")); print(name)
