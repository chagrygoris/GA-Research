"""Runner: BOTTOM-FIRST + TILT WIDENING in one run, for other SYMSOL-CHILE shapes (requested 2026-12-01).

Repeats, in a single run, the recipe that resolved the 3D 7-gonal pyramid up to 81 deg of tilt
(make_chile3d_bottomfirst.py, then make_chile3d_widen.py), for SHAPE in pyr10, pyr13, prism10:
  * stage A: only exact bottom views R = Rz(theta) (the base, or for a prism one end, facing the camera) until the
    validation median on bottom views is below GATE_A deg;
  * stage W (widening): views with tilt <= T, uniform in tilt (tilt = angle between the shape's axis R e3 and the
    camera's +z); T starts at T0 and grows by STEP deg whenever the median of the newest tilt bin and the overall
    validation median are both below GATE deg; at T = 180 deg views are drawn with weight sin(tilt), i.e. uniform on
    SO(3). Bin 0 = tilt <= T0, bin k = (T0 + STEP (k - 1), T0 + STEP k]; every validation view carries its bin as
    the evaluation label, so the per-class metrics give the median per bin (TILTBINS lines, final per-bin table).
  * pool (rendered in the kernel by the SYMSOL-CHILE renderer, bfw_pool.py below): per split NA bottom views, then NW
    views with tilt uniform on [0, 180] deg, tilt direction and turn uniform; tilt_deg.npy holds every view's tilt.
  * state: the stage and T live in shared-memory tensors (DataLoader workers are persistent) and are written to
    /kaggle/working/curriculum_state.json after every epoch; a resumed session (this kernel attached as input) reads
    it back, so the curriculum continues where the last session stopped.
Fixes carried over from the 7-gon runs: the gate reaches the dataset inside the DDP validation Subset; the code
snapshot is taken from datasets only (the attached own kernel output holds a code copy); the resumed RNG state is
moved to the CPU; the final per-class table names tilt bins.
env POSE3D_BFW="NA_TRAIN,NA_TEST,GATE_A,T0,STEP,GATE,E_TRAIN,E_VAL". Set --symsol_set 16 = (SHAPE,) from symsol_chile/.
Guessing level (axis known, turn guessed) 90/n deg; GATE_A and GATE default to a third of it.

usage: python make_chile3d_bfwiden.py SHAPE SEED S_H GRID EPOCHS WATCHDOG_MIN OUT.ipynb   -> prints the run name
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_chile3d_runner import build
from make_pascal_cosdir_runner import RESUME_FIX

HERE = os.path.dirname(os.path.abspath(__file__))
_PRISM = open(os.path.join(HERE, "..", "probes", "cosdir_interp", "prism_pool.py")).read()
PRISM_FUNCS = _PRISM[_PRISM.index("def prism_faces"):_PRISM.index('if __name__ == "__main__":')]

POOL_SRC = r'''
import sys, os, math, numpy as np, torch
from PIL import Image
sys.path.insert(0, '/kaggle/working/GA-Research/pose3d')
import pose3d.datasets.symsol_chile as sc
''' + PRISM_FUNCS + r'''
root, split, shape, NA, NW, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
n = int(''.join(ch for ch in shape if ch.isdigit()))
if shape.startswith('pyr'):
    faces, G = sc.pyramid_faces(n), sc.pyramid_group(n)
elif shape.startswith('prism'):
    faces, G = prism_faces(n), dihedral_group(n)
else:
    raise ValueError(shape)
path = os.path.join(root, 'symsol_chile', split); os.makedirs(path + '/images', exist_ok=True)
g = torch.Generator().manual_seed(seed); N = NA + NW
tilt = torch.cat([torch.zeros(NA, dtype=torch.float64), math.pi * torch.rand(NW, generator=g, dtype=torch.float64)])
phi = 2 * math.pi * torch.rand(N, generator=g, dtype=torch.float64)
th = 2 * math.pi * torch.rand(N, generator=g, dtype=torch.float64)
def rz(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(-1, 3, 3)
def ry(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).view(-1, 3, 3)
R = rz(phi) @ ry(tilt) @ rz(th)
R[:NA] = rz(th[:NA])                 # stage A: exactly the generator's bottom view Rz(theta)
rays = sc._rays('cuda' if torch.cuda.is_available() else 'cpu')
for i in range(0, N, 32):
    imgs = sc.render(faces, R[i:i + 32].to(rays.device), rays).cpu().numpy()
    for j, im in enumerate(imgs):
        Image.fromarray(np.repeat(im[..., None], 3, -1)).save(f'{path}/images/{shape}_{i + j:05d}.png')
np.savez(path + '/rotations.npz', **{shape: np.einsum('vij,gjk->vgik', R.numpy(), G).astype(np.float32)})
np.save(path + '/tilt_deg.npy', np.degrees(tilt.numpy()))
print(f'bfw pool: {shape} {split}: {NA} bottom views + {NW} views with tilt uniform on [0, 180] deg; {len(G)} equivalents', flush=True)
'''

BFW_PATCH = r'''

def apply_bfw(root, shape):
    """POSE3D_BFW: stage A (bottom views) then tilt widening, with per-bin labels, a persisted state and all fixes."""
    f = os.path.join(root, "pose3d", "datasets/symsol.py"); t = open(f).read()
    assert t.count("SHAPE_SETS = {\n") == 1 and t.count("SET_DIRS = {") == 1, "symsol.py layout changed"
    t = t.replace("SHAPE_SETS = {\n", "SHAPE_SETS = {\n    16: (\"" + shape + "\",),   # bottom-first + widening pool\n")
    t = t.replace("SET_DIRS = {", "SET_DIRS = {16: \"symsol_chile\", ")
    open(f, "w").write(t)
    edit(f, "        self.max_equivalents = max([MAX_EQUIVALENTS] + [len(r) for r in self.rots])\n",
         "        self.max_equivalents = max([MAX_EQUIVALENTS] + [len(r) for r in self.rots])\n"
         "        import os as _os, glob as _glob, json as _json\n"
         "        _c = _os.environ.get('POSE3D_BFW')\n"
         "        self.curriculum = None\n"
         "        if _c:\n"
         "            _natr, _nate, _ga, _t0, _step, _gate, _etr, _eva = _c.split(',')\n"
         "            _na = int(_natr if train else _nate)\n"
         "            _tilt = np.load(os.path.join(path, 'tilt_deg.npy'))[:len(self.rots)]\n"
         "            self.curriculum = dict(na=_na, gate_a=float(_ga), t0=float(_t0), step=float(_step), gate=float(_gate), tilt=_tilt)\n"
         "            self.curriculum_len = int(_etr if train else _eva)\n"
         "            _st, _T = 0, float(_t0)\n"
         "            _saved = sorted(_glob.glob('/kaggle/input/**/curriculum_state.json', recursive=True))\n"
         "            if _saved:\n"
         "                _s = _json.load(open(_saved[0])); _st, _T = int(_s['stage']), float(_s['T'])\n"
         "                print(f'curriculum state restored from {_saved[0]}: stage {_st}, T {_T:g}', flush=True)\n"
         "            self.curriculum_stage = torch.full((1,), _st, dtype=torch.long).share_memory_()\n"
         "            self.curriculum_T = torch.full((1,), _T, dtype=torch.float64).share_memory_()\n"
         "            self._cur_cache = {}\n"
         "            print(f'bfw ({\"train\" if train else \"test\"}): {_na} bottom views + {len(self.rots) - _na} tilted; gate A {_ga}, '\n"
         "                  f'T0 {_t0}, step {_step}, gate {_gate}; {self.curriculum_len} draws per epoch', flush=True)\n")
    edit(f, "    def __len__(self):\n        return len(self.images)\n",
         "    def __len__(self):\n"
         "        if getattr(self, 'curriculum', None) is not None:\n"
         "            return self.curriculum_len\n"
         "        return len(self.images)\n\n"
         "    def tilt_bin(self, t):\n"
         "        c = self.curriculum\n"
         "        return 0 if t <= c['t0'] else int(np.ceil((t - c['t0']) / c['step'] - 1e-9))\n")
    edit(f, "    def __getitem__(self, i):\n        rots = self.rots[i]\n",
         "    def _curriculum_index(self, i):\n"
         "        c = self.curriculum; st = int(self.curriculum_stage[0]); T = float(self.curriculum_T[0])\n"
         "        key = (st, T)\n"
         "        if key not in self._cur_cache:\n"
         "            if st == 0:\n"
         "                idx = np.arange(c['na'])\n"
         "                w = np.ones(len(idx))\n"
         "            else:\n"
         "                idx = c['na'] + np.nonzero(c['tilt'][c['na']:] <= T + 1e-9)[0]\n"
         "                w = np.sin(np.radians(c['tilt'][idx])) + 1e-12 if T >= 180.0 else np.ones(len(idx))\n"
         "            self._cur_cache = {key: (idx, np.cumsum(w / w.sum()))}\n"
         "        idx, cw = self._cur_cache[key]\n"
         "        seed0 = (st * 100000 + int(T * 10)) * 1000003 + i\n"
         "        if self.train:\n"
         "            self._draws = getattr(self, '_draws', 0) + 1\n"
         "            u = np.random.default_rng(seed0 * 7919 + self._draws).random()\n"
         "        else:   # fixed within a stage: the epochs of one stage are scored on the same views\n"
         "            u = np.random.default_rng(seed0).random()\n"
         "        return int(idx[min(int(np.searchsorted(cw, u)), len(idx) - 1)])\n\n"
         "    def __getitem__(self, i):\n"
         "        if getattr(self, 'curriculum', None) is not None:\n"
         "            i = self._curriculum_index(i)\n"
         "            if not self.train:   # the tilt bin as the evaluation label (bottom views: bin 0)\n"
         "                item = self._getitem_plain(i)\n"
         "                item['cls_eval'] = torch.tensor([self.tilt_bin(float(self.curriculum['tilt'][i]))])\n"
         "                return item\n"
         "        return self._getitem_plain(i)\n\n"
         "    def _getitem_plain(self, i):\n"
         "        rots = self.rots[i]\n")
    f = os.path.join(root, "pose3d", "engine/trainer.py")
    edit(f, "        if run is not None:\n            run.log(metrics)\n        scheduler.step()\n",
         "        _tr, _va = getattr(train_loader, 'dataset', None), getattr(val_loader, 'dataset', None)\n"
         "        _va = getattr(_va, 'dataset', _va)   # under DDP the validation set is a Subset (strided shard)\n"
         "        if getattr(_tr, 'curriculum', None) is not None:\n"
         "            _c = _tr.curriculum; _st = int(_tr.curriculum_stage[0]); _T = float(_tr.curriculum_T[0])\n"
         "            metrics['curriculum_stage'] = _st; metrics['curriculum_tilt_limit'] = _T\n"
         "            _bins = (macro or {}).get('class_medians', {})\n"
         "            if _st == 0:\n"
         "                _go = mre is not None and mre < _c['gate_a']\n"
         "                _newest, _kT = None, None\n"
         "                _nst, _nT = (1, _c['t0']) if _go else (0, _T)\n"
         "            else:\n"
         "                _kT = _tr.tilt_bin(_T); _newest = _bins.get(_kT, _bins.get(str(_kT)))\n"
         "                _ok = mre is not None and mre < _c['gate'] and _newest is not None and _newest < _c['gate']\n"
         "                _nst, _nT = 1, (min(180.0, _T + _c['step']) if (_ok and _T < 180.0) else _T)\n"
         "            import torch.distributed as _dist\n"
         "            if _dist.is_available() and _dist.is_initialized():\n"
         "                _t = torch.tensor([float(_nst), _nT], dtype=torch.float64, device=cfg.device); _dist.broadcast(_t, 0)\n"
         "                _nst, _nT = int(_t[0].item()), float(_t[1].item())\n"
         "            if is_main():\n"
         "                if _st == 0:\n"
         "                    print(f'STAGE epoch {i + 1}: bottom views, median {mre} -> ' + ('start widening at T ' + format(_nT, 'g') + ' deg' if _nst == 1 else 'stay'), flush=True)\n"
         "                else:\n"
         "                    _bs = ' '.join(f'{int(k)}:{float(v):.2f}' for k, v in sorted(_bins.items(), key=lambda kv: int(kv[0])))\n"
         "                    print(f'WIDEN epoch {i + 1}: tilt limit {_T:g} deg, median {mre}, newest bin {_kT} median {_newest} -> '\n"
         "                          + (f'widen to {_nT:g} deg' if _nT != _T else 'stay'), flush=True)\n"
         "                    print(f'TILTBINS epoch {i + 1} T {_T:g}: {_bs}', flush=True)\n"
         "                import json as _json\n"
         "                _json.dump({'stage': _nst, 'T': _nT, 'epoch': i + 1}, open('/kaggle/working/curriculum_state.json', 'w'))\n"
         "            for _d in (_tr, _va):\n"
         "                if getattr(_d, 'curriculum', None) is not None:\n"
         "                    _d.curriculum_stage[0] = _nst; _d.curriculum_T[0] = _nT\n"
         "        if run is not None:\n            run.log(metrics)\n        scheduler.step()\n")
    edit(f, "                        else SHAPE_SETS[cfg.data.symsol_set][c] if cfg.run.dataset in (\"symsol\", \"symsol_points\")\n",
         "                        else (SHAPE_SETS[cfg.data.symsol_set][c] if c < len(SHAPE_SETS[cfg.data.symsol_set]) and not __import__('os').environ.get('POSE3D_BFW') else f'tiltbin{c}') if cfg.run.dataset in (\"symsol\", \"symsol_points\")\n")

apply_bfw('/kaggle/working/GA-Research/pose3d', BFW_SHAPE)
print('patched: POSE3D_BFW (set 16 =', BFW_SHAPE, ')', flush=True)
'''

def build_bfw(shape, seed=0, s=120, grid=14, epochs=240, watchdog=690, na=4500, nw=36000, ma=1000, mw=9000,
              t0=5, step=4, gate_a=None, gate=None, etr=6750, eva=2000):
    n = int("".join(ch for ch in shape if ch.isdigit())); guess = 90.0 / n
    gate_a = round(guess / 3, 2) if gate_a is None else gate_a; gate = round(guess / 3, 2) if gate is None else gate
    nb, name = build(seed, epochs, watchdog, s=s, grid=grid); cells = nb["cells"]
    def sub(old, new):
        hits = [c for c in cells if old in "".join(c["source"])]; assert len(hits) == 1, (old, len(hits))
        t = "".join(hits[0]["source"]); assert t.count(old) == 1, old; hits[0]["source"] = t.replace(old, new)
    sub("'--symsol_set', '14'", "'--symsol_set', '16'")
    sub("'--symsol_train_views', '4500'", f"'--symsol_train_views', '{na + nw}'")
    sub("'--symsol_test_views', '1000'", f"'--symsol_test_views', '{ma + mw}'")
    sub("if not os.path.exists(f'{DATA}/symsol_chile/train/rotations.npz'):\n",
        "if not os.path.exists(f'{DATA}/symsol_chile/train/rotations.npz'):\n"
        "    open('/kaggle/working/bfw_pool.py', 'w').write(POOL_SRC)\n"
        f"    subprocess.run([sys.executable, '-u', '/kaggle/working/bfw_pool.py', DATA, 'test', '{shape}', '{ma}', '{mw}', '{8181 + seed}'], check=True)\n"
        f"    subprocess.run([sys.executable, '-u', '/kaggle/working/bfw_pool.py', DATA, 'train', '{shape}', '{na}', '{nw}', '{9191 + seed}'], check=True)\n"
        "if False:\n")
    sub("os.environ['POSE3D_SYMSOL_COS_SCALE'] = ",
        f"os.environ['POSE3D_BFW'] = '{na},{ma},{gate_a},{t0},{step},{gate},{etr},{eva}'\nos.environ['POSE3D_SYMSOL_COS_SCALE'] = ")
    sub("markers = glob.glob('/kaggle/input/**/pose3d/pose3d/config.py', recursive=True)\n",
        "markers = [m for m in glob.glob('/kaggle/input/**/pose3d/pose3d/config.py', recursive=True) if '/ga-research-natcos/' in m]   # the snapshot dataset only, never an attached kernel output's code copy\n")
    # A watchdog stop must end the kernel cleanly, or Kaggle discards /kaggle/working (and the resume checkpoint) with
    # the failed kernel. Under DDP the SIGTERM also reaches the DataLoader workers and pose3d exits with 1, not 75
    # (seen 2026-12-02 on all three first sessions): once the watchdog has fired, any exit code counts as resumable.
    sub("    def _watchdog():\n", "    WD_FIRED = []\n    def _watchdog():\n")
    sub("            proc.terminate()\n", "            WD_FIRED.append(1)\n            proc.terminate()\n")
    sub("if rc == 75:\n", "if rc == 75 or WD_FIRED:\n")
    t = "".join(cells[2]["source"]); k = "apply_chile3d('/kaggle/working/GA-Research/pose3d')"
    assert t.count(k) == 1; cells[2]["source"] = t.replace(k, k + f"\nBFW_SHAPE = {shape!r}" + BFW_PATCH + RESUME_FIX)
    new = name.replace("chile3d_pyr7", f"chile3d_{shape}_bfw")
    sub(f"RUN_NAME = '{name}'", f"RUN_NAME = '{new}'\nPOOL_SRC = {POOL_SRC!r}")
    cells[0]["source"] = (f"# BOTTOM-FIRST + TILT WIDENING (2026-12-01, human-requested), {shape}, seed {seed}: stage A on {na} exact bottom "
                          f"views until the bottom-view median < {gate_a} deg (a third of the guessing level {guess:.1f}), then tilt widening "
                          f"from {t0} deg in {step}-deg steps (newest bin and overall median < {gate} deg); {epochs} epochs of {etr} draws; "
                          f"cosine GATr, {grid}x{grid} map, start s_h {s}. 2xT4, resumable across sessions (curriculum state saved).\n") + "".join(cells[0]["source"])
    return nb, new

if __name__ == "__main__":
    a = sys.argv[1:]
    nb, name = build_bfw(a[0], int(a[1]), int(a[2]), int(a[3]), int(a[4]), int(a[5]))
    json.dump(nb, open(a[6], "w")); print(name)
