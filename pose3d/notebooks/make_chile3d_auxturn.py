"""Bottom-first (exact tilt 0) runner with the ring-Fourier auxiliary turn-harmonic loss (pose3d/models/aux_turn_loss.py,
reports/cosdir_bottom_view.md "Why identical runs break through at different times"), for shapes whose bottom-view
breakthrough has never been reliable without it: pyr10 and pyr13 at 14x14.

Built from make_bottom_grid14_variant.make (the plain 14x14 bottom-view recipe, 368 sphere points, --dircloud_nside 8),
adding --aux_turn_loss_weight and --aux_turn_lmax to ARGS. L runs 1..Lmax regardless of n (the loss does not name the
shape's symmetry order; see aux_turn_loss.py's docstring for why).

usage: python make_chile3d_auxturn.py N S WEIGHT LMAX EPOCHS WATCHDOG_MIN OUT.ipynb [SEED]
  N: 10 or 13 (pyr10 / pyr13 bottom views, set 8 / 9). S: start s_h (120 for pyr10, 200 for pyr13 in the earlier bfw
  session). WEIGHT: aux_turn_loss_weight (try 1.0). LMAX: aux_turn_lmax (16: covers every shape in this project).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_bottom_grid14_variant import make

def build(n, s, weight, lmax, epochs, watchdog, seed=0):
    nb, name = make(n, s, likelihood=False)
    cells = nb["cells"]
    def sub(i, old, new):
        t = "".join(cells[i]["source"]); assert t.count(old) == 1, (i, old); cells[i]["source"] = t.replace(old, new)
    tag = f"aux_w{weight}_lmax{lmax}" + (f"_seed{seed}" if seed else "")
    name2 = f"bottom{n}_gatr_cosdir_grid14_nside8_s{s}_{tag}_e{epochs}"
    sub(0, f"RUN_NAME = 'bottom{n}_gatr_spherecloud_cosdir_h8_grid14_nside8_s{s}_constlr'", f"RUN_NAME = '{name2}'")
    sub(0, "'--n_epochs', '120', '--no-symsol_likelihood',",
        f"'--n_epochs', '{epochs}', '--no-symsol_likelihood', "
        f"'--aux_turn_loss_weight', '{weight}', '--aux_turn_lmax', '{lmax}',")
    sub(0, "WATCHDOG_MINUTES = (240, 680)", f"WATCHDOG_MINUTES = (240, {watchdog})")
    if seed != 0:
        sub(0, "'--sync_bn', '--seed', '0']", f"'--sync_bn', '--seed', '{seed}']")
    cells[0]["source"] = (
        f"# AUXILIARY TURN-HARMONIC LOSS (make_chile3d_auxturn.py): {n}-gon bottom view, start s_h {s}, ring-Fourier "
        f"loss weight {weight} for L = 1..{lmax} (models/aux_turn_loss.py). Requested by a human (2026-12-10): does "
        f"forcing the sphere-token features to carry a turn-coherent n-lobed pattern directly fix the stalls reported "
        f"in reports/cosdir_bottom_view.md's seed-spread section, instead of waiting for one to grow by chance?\n"
        + "".join(cells[0]["source"]))
    return nb, name2

if __name__ == "__main__":
    a = sys.argv[1:]
    nb, name = build(int(a[0]), int(a[1]), float(a[2]), int(a[3]), int(a[4]), int(a[5]),
                     seed=int(a[7]) if len(a) > 7 else 0)
    json.dump(nb, open(a[6], "w")); print(name)
