"""Runner: WIDEN THE TILT step by step on the 3D SYMSOL-CHILE 7-gon, continuing the bottom-first run (requested 2026-11-29).

The bottom-first run (make_chile3d_bottomfirst.py) learned the turn on exact bottom views and then on tilts uniform in
[0, 5] deg (validation median about 1.1 deg against the guessing level 90/7 = 12.9 deg). This run continues from its
last checkpoint (model, optimizer, epoch counter) and widens the tilt limit T in small steps:
  * pools (rendered in the kernel by the SYMSOL-CHILE renderer, widen_pool.py below): N training and M validation poses
    R = Rz(phi) Ry(tilt) Rz(theta), tilt uniform on [0, 180] deg, phi and theta uniform (tilt = angle between the
    pyramid's axis R e3 and the camera's +z; 0 = the bottom view);
  * per epoch E_TRAIN training draws and E_VAL validation draws, both from the pool views with tilt <= T, uniform in
    tilt (so the small tilts keep being rehearsed); at T = 180 deg with weight sin(tilt), i.e. uniform on SO(3).
    Validation draws are fixed within a stage;
  * TILT BINS: every validation draw carries its tilt bin as the evaluation label (cls_eval, which the model never sees),
    so the existing per-class metrics give the median error per bin every epoch (median_error_class<k>; the final
    evaluation also reports per-bin acc@15 / acc@30). Bin 0 = tilt <= T_BASE, bin k = (T_BASE + STEP (k - 1),
    T_BASE + STEP k], so each widening step adds exactly one bin;
  * gate: after each epoch, if the median of the NEWEST bin (the views just added) is below GATE deg AND the overall
    median is below GATE deg, T grows by STEP deg (capped at 180); rank 0 decides and broadcasts. Gating on the newest
    bin keeps the easy small tilts, which dominate the draws, from opening the gate by themselves.
env POSE3D_WIDEN="T0,STEP,GATE,T_BASE,E_TRAIN,E_VAL". The resume checkpoint is found by name: this run's own
(a continuation of this run) or else the bottom-first run's (POSE3D_WIDEN_INIT glob). Its options are allowed to differ
from this run's only in n_epochs and the symsol view counts (patched into engine/resume.py's RESUME_FREE).
Model and recipe as make_chile3d_runner.py (ImageNet ResNet-50, 14x14 map, s_h 100, constant lr), 2xT4.

usage: python make_chile3d_widen.py N M T0 STEP GATE T_BASE E_TRAIN E_VAL EPOCHS_TOTAL WATCHDOG_MIN INIT_RUN OUT.ipynb
       -> prints the run name (EPOCHS_TOTAL counts the epochs of the bottom-first run too)
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_chile3d_runner import build
from make_pascal_cosdir_runner import RESUME_FIX   # the saved CPU RNG state comes back on the GPU (map_location=cuda); move it to the CPU

POOL_SRC = r'''
import sys, os, math, numpy as np, torch
from PIL import Image
sys.path.insert(0, '/kaggle/working/GA-Research/pose3d')
import pose3d.datasets.symsol_chile as sc
root, split, N, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
path = os.path.join(root, 'symsol_chile', split); os.makedirs(path + '/images', exist_ok=True)
g = torch.Generator().manual_seed(seed)
tilt = math.pi * torch.rand(N, generator=g, dtype=torch.float64)
phi = 2 * math.pi * torch.rand(N, generator=g, dtype=torch.float64)
th = 2 * math.pi * torch.rand(N, generator=g, dtype=torch.float64)
def rz(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(-1, 3, 3)
def ry(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).view(-1, 3, 3)
R = rz(phi) @ ry(tilt) @ rz(th)
faces, rays = sc.pyramid_faces(7), sc._rays('cuda' if torch.cuda.is_available() else 'cpu')
for i in range(0, N, 32):
    imgs = sc.render(faces, R[i:i + 32].to(rays.device), rays).cpu().numpy()
    for j, im in enumerate(imgs):
        Image.fromarray(np.repeat(im[..., None], 3, -1)).save(f'{path}/images/pyr7_{i + j:05d}.png')
np.savez(path + '/rotations.npz', pyr7=np.einsum('vij,gjk->vgik', R.numpy(), sc.pyramid_group(7)).astype(np.float32))
np.save(path + '/tilt_deg.npy', np.degrees(tilt.numpy()))
print('widen pool:', split, N, 'views, tilt uniform on [0, 180] deg', flush=True)
'''

WIDEN_PATCH = r'''

def apply_widen(root):
    """POSE3D_WIDEN="T0,STEP,GATE,T_BASE,E_TRAIN,E_VAL": tilt-limited draws with tilt-bin labels + gate on the newest bin."""
    f = os.path.join(root, "pose3d", "datasets/symsol.py")
    edit(f, "        self.max_equivalents = max([MAX_EQUIVALENTS] + [len(r) for r in self.rots])\n",
         "        self.max_equivalents = max([MAX_EQUIVALENTS] + [len(r) for r in self.rots])\n"
         "        import os as _os\n"
         "        _c = _os.environ.get('POSE3D_WIDEN')\n"
         "        self.curriculum = None\n"
         "        if _c:\n"
         "            _t0, _step, _gate, _tb, _etr, _eva = (float(x) for x in _c.split(','))\n"
         "            _tilt = np.load(os.path.join(path, 'tilt_deg.npy'))[:len(self.rots)]\n"
         "            self.curriculum = (_step, _gate, _tb, _tilt)\n"
         "            self.curriculum_len = int(_etr if train else _eva)\n"
         "            self.curriculum_T = torch.full((1,), _t0, dtype=torch.float64).share_memory_()\n"
         "            self._cur_cache = {}\n"
         "            print(f'widen ({\"train\" if train else \"test\"}): T0 {_t0:g} deg, step {_step:g}, gate {_gate:g} deg on the newest bin; '\n"
         "                  f'{len(_tilt)} pool views, tilts {_tilt.min():.1f}..{_tilt.max():.1f}; {self.curriculum_len} draws per epoch', flush=True)\n")
    edit(f, "    def __len__(self):\n        return len(self.images)\n",
         "    def __len__(self):\n"
         "        if getattr(self, 'curriculum', None) is not None:\n"
         "            return self.curriculum_len\n"
         "        return len(self.images)\n\n"
         "    def tilt_bin(self, t):\n"
         "        _step, _gate, tb, _ = self.curriculum\n"
         "        return 0 if t <= tb else int(np.ceil((t - tb) / _step - 1e-9))\n")
    edit(f, "    def __getitem__(self, i):\n        rots = self.rots[i]\n",
         "    def _curriculum_index(self, i):\n"
         "        _step, _gate, _tb, tilt = self.curriculum\n"
         "        T = float(self.curriculum_T[0])\n"
         "        if T not in self._cur_cache:\n"
         "            idx = np.nonzero(tilt <= T + 1e-9)[0]\n"
         "            w = np.sin(np.radians(tilt[idx])) + 1e-12 if T >= 180.0 else np.ones(len(idx))\n"
         "            self._cur_cache = {T: (idx, np.cumsum(w / w.sum()))}\n"
         "        idx, cw = self._cur_cache[T]\n"
         "        if self.train:\n"
         "            self._draws = getattr(self, '_draws', 0) + 1\n"
         "            u = np.random.default_rng((int(T * 10) * 1000003 + i) * 7919 + self._draws).random()\n"
         "        else:   # fixed within a stage: the epochs of one stage are scored on the same views\n"
         "            u = np.random.default_rng(int(T * 10) * 1000003 + i).random()\n"
         "        return int(idx[min(int(np.searchsorted(cw, u)), len(idx) - 1)])\n\n"
         "    def __getitem__(self, i):\n"
         "        if getattr(self, 'curriculum', None) is not None:\n"
         "            i = self._curriculum_index(i)\n"
         "            if not self.train:   # the tilt bin as the evaluation label: per-bin medians from the per-class metrics\n"
         "                item = self._getitem_plain(i)\n"
         "                item['cls_eval'] = torch.tensor([self.tilt_bin(float(self.curriculum[3][i]))])\n"
         "                return item\n"
         "        return self._getitem_plain(i)\n\n"
         "    def _getitem_plain(self, i):\n"
         "        rots = self.rots[i]\n")
    f = os.path.join(root, "pose3d", "engine/trainer.py")
    edit(f, "        if run is not None:\n            run.log(metrics)\n        scheduler.step()\n",
         "        _tr, _va = getattr(train_loader, 'dataset', None), getattr(val_loader, 'dataset', None)\n"
         "        # under DDP the validation set is a Subset (strided shard): reach the Symsol inside it (bug fixed 2026-11-30)\n"
         "        _va = getattr(_va, 'dataset', _va)\n"
         "        if getattr(_tr, 'curriculum', None) is not None:\n"
         "            _step, _gate, _tb, _ = _tr.curriculum\n"
         "            _T = float(_tr.curriculum_T[0])\n"
         "            metrics['curriculum_tilt_limit'] = _T\n"
         "            _bins = (macro or {}).get('class_medians', {})\n"
         "            _kT = _tr.tilt_bin(_T)\n"
         "            _newest = _bins.get(_kT, _bins.get(str(_kT)))\n"
         "            _ok = mre is not None and mre < _gate and _newest is not None and _newest < _gate\n"
         "            _new = min(180.0, _T + _step) if (_ok and _T < 180.0) else _T\n"
         "            import torch.distributed as _dist\n"
         "            if _dist.is_available() and _dist.is_initialized():\n"
         "                _t = torch.tensor([_new], dtype=torch.float64, device=cfg.device); _dist.broadcast(_t, 0); _new = float(_t.item())\n"
         "            if is_main():\n"
         "                _bs = ' '.join(f'{int(k)}:{float(v):.2f}' for k, v in sorted(_bins.items(), key=lambda kv: int(kv[0])))\n"
         "                print(f'WIDEN epoch {i + 1}: tilt limit {_T:g} deg, median {mre}, newest bin {_kT} median {_newest} -> '\n"
         "                      + (f'widen to {_new:g} deg' if _new != _T else 'stay'), flush=True)\n"
         "                print(f'TILTBINS epoch {i + 1} T {_T:g}: {_bs}', flush=True)\n"
         "            for _d in (_tr, _va):\n"
         "                if getattr(_d, 'curriculum', None) is not None:\n"
         "                    _d.curriculum_T[0] = _new\n"
         "        if run is not None:\n            run.log(metrics)\n        scheduler.step()\n")
    # final per-class table: the classes are tilt bins here, not shapes (v3 crashed on SHAPE_SETS[set][1])
    edit(f, "                        else SHAPE_SETS[cfg.data.symsol_set][c] if cfg.run.dataset in (\"symsol\", \"symsol_points\")\n",
         "                        else (SHAPE_SETS[cfg.data.symsol_set][c] if c < len(SHAPE_SETS[cfg.data.symsol_set]) and not __import__('os').environ.get('POSE3D_WIDEN') else f'tiltbin{c}') if cfg.run.dataset in (\"symsol\", \"symsol_points\")\n")
    f = os.path.join(root, "pose3d", "engine/resume.py")
    edit(f, "               (\"run\", \"path_to_datasets\"), (\"data\", \"num_workers\")}\n",
         "               (\"run\", \"path_to_datasets\"), (\"data\", \"num_workers\"),\n"
         "               (\"train\", \"n_epochs\"), (\"data\", \"symsol_train_views\"), (\"data\", \"symsol_test_views\")}   # widen: continues the bottom-first run\n")

apply_widen('/kaggle/working/GA-Research/pose3d')
print('patched: POSE3D_WIDEN', flush=True)
'''

def build_widen(n=36000, m=9000, t0=9, step=4, gate=3.0, tbase=5, etr=6750, eva=2000, epochs=181, watchdog=690,
                init_run="chile3d_pyr7_bottomfirst_t5_gatr_cosdir_grid14_nside8_s100_e66"):
    nb, name = build(0, epochs, watchdog); cells = nb["cells"]
    def sub(old, new):
        hits = [c for c in cells if old in "".join(c["source"])]; assert len(hits) == 1, (old, len(hits))
        t = "".join(hits[0]["source"]); assert t.count(old) == 1, old; hits[0]["source"] = t.replace(old, new)
    sub("'--symsol_train_views', '4500'", f"'--symsol_train_views', '{n}'")
    sub("'--symsol_test_views', '1000'", f"'--symsol_test_views', '{m}'")
    sub("if not os.path.exists(f'{DATA}/symsol_chile/train/rotations.npz'):\n",
        "if not os.path.exists(f'{DATA}/symsol_chile/train/rotations.npz'):\n"
        "    open('/kaggle/working/widen_pool.py', 'w').write(POOL_SRC)\n"
        f"    subprocess.run([sys.executable, '-u', '/kaggle/working/widen_pool.py', DATA, 'test', '{m}', '7373'], check=True)\n"
        f"    subprocess.run([sys.executable, '-u', '/kaggle/working/widen_pool.py', DATA, 'train', '{n}', '6464'], check=True)\n"
        "if False:\n")
    sub("os.environ['POSE3D_SYMSOL_COS_SCALE'] = ",
        f"os.environ['POSE3D_WIDEN'] = '{t0},{step},{gate},{tbase},{etr},{eva}'\nos.environ['POSE3D_SYMSOL_COS_SCALE'] = ")
    sub("resume = sorted(glob.glob(f'/kaggle/input/**/{name}_resume.pth', recursive=True))\n",
        "resume = sorted(glob.glob(f'/kaggle/input/**/{name}_resume.pth', recursive=True))\n"
        f"if not resume:   # first session: start from the bottom-first run's last checkpoint\n"
        f"    resume = sorted(glob.glob('/kaggle/input/**/{init_run}_resume.pth', recursive=True))\n"
        f"    assert resume, 'widen: the bottom-first checkpoint {init_run}_resume.pth is not attached'\n")
    # the attached bottom-first kernel's output also holds a copy of the code: take the snapshot from datasets only
    sub("markers = glob.glob('/kaggle/input/**/pose3d/pose3d/config.py', recursive=True)\n",
        "markers = [m for m in glob.glob('/kaggle/input/**/pose3d/pose3d/config.py', recursive=True) if '/kaggle/input/notebooks/' not in m]\n")
    t = "".join(cells[2]["source"]); k = "apply_chile3d('/kaggle/working/GA-Research/pose3d')"
    assert t.count(k) == 1; cells[2]["source"] = t.replace(k, k + WIDEN_PATCH + RESUME_FIX)
    new = name.replace("chile3d_pyr7", f"chile3d_pyr7_widen_s{step:g}_g{gate:g}")
    sub(f"RUN_NAME = '{name}'", f"RUN_NAME = '{new}'\nPOOL_SRC = {POOL_SRC!r}")
    cells[0]["source"] = (f"# WIDEN THE TILT (2026-11-29, human-requested): continues {init_run} (turn learned on bottom views and on "
                          f"tilt <= 5 deg); tilt limit from {t0} deg, +{step} deg whenever the newest {step}-deg tilt bin and the overall "
                          f"validation median are below {gate} deg; per-bin medians logged every epoch (TILTBINS). Pools {n} / {m} views "
                          f"with tilt uniform on [0, 180] deg; {etr} training / {eva} validation draws per epoch; epochs up to {epochs} "
                          "(counting the bottom-first run's 66). 2xT4.\n") + "".join(cells[0]["source"])
    return nb, new

if __name__ == "__main__":
    a = sys.argv[1:]
    nb, name = build_widen(int(a[0]), int(a[1]), float(a[2]), float(a[3]), float(a[4]), float(a[5]), int(a[6]), int(a[7]),
                           int(a[8]), int(a[9]), a[10])
    json.dump(nb, open(a[11], "w")); print(name)
