"""Runner: BOTTOM-FIRST two-stage curriculum on the 3D SYMSOL-CHILE 7-gonal pyramid (requested 2026-11-29).

Stage A trains only on exact bottom views (tilt 0: R = Rz(theta), the base facing the camera), where the same model
learned the turn in 2 of 4 earlier runs, until the turn is learned. Stage B then frees the tilt a little: tilt uniform
on [0, TMAX] deg, so the question is whether the turn learned on the bottom view carries over to, or can be extended
to, slightly tilted views (the gated curriculum, trained from scratch on tilt <= 10 deg, never learned them).
  * pool (rendered in the kernel by the SYMSOL-CHILE renderer, stage_pool.py below): the first NA views of each split
    are stage A (R = Rz(theta), theta uniform), the remaining NB views stage B (R = Rz(phi) Ry(tilt) Rz(theta) with tilt
    uniform on [0, TMAX] deg, phi and theta uniform; tilt = angle between the pyramid's axis R e3 and the camera's +z);
  * the stage is a shared-memory tensor (DataLoader workers are persistent); in stage A only the first NA views are
    drawn, in stage B only the rest, for training and for the per-epoch validation (validation draws fixed per stage);
  * gate: after an epoch in stage A, if the validation median (on bottom views) is below GATE deg, stage B starts with
    the next epoch; rank 0 decides and broadcasts. Stage B lasts until the end of the run.
env POSE3D_BOTTOMFIRST="NA_TRAIN,NA_TEST,GATE[,STAGE0]" (STAGE0 = 1 starts a resumed run in stage B). Model and recipe as make_chile3d_runner.py (ImageNet ResNet-50, 14x14
map, 368 sphere points, start s_h 100, constant lr), 2xT4.

usage: python make_chile3d_bottomfirst.py SEED NA NB MA MB TMAX GATE EPOCHS WATCHDOG_MIN OUT.ipynb   -> prints the run name
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_chile3d_runner import build

POOL_SRC = r'''
import sys, os, math, numpy as np, torch
from PIL import Image
sys.path.insert(0, '/kaggle/working/GA-Research/pose3d')
import pose3d.datasets.symsol_chile as sc
root, split, NA, NB, tmax, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
path = os.path.join(root, 'symsol_chile', split); os.makedirs(path + '/images', exist_ok=True)
g = torch.Generator().manual_seed(seed)
N = NA + NB
tilt = torch.cat([torch.zeros(NA, dtype=torch.float64), math.radians(tmax) * torch.rand(NB, generator=g, dtype=torch.float64)])
phi = 2 * math.pi * torch.rand(N, generator=g, dtype=torch.float64)
th = 2 * math.pi * torch.rand(N, generator=g, dtype=torch.float64)
def rz(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(-1, 3, 3)
def ry(a):
    c, s, o, z = torch.cos(a), torch.sin(a), torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).view(-1, 3, 3)
R = rz(phi) @ ry(tilt) @ rz(th)
R[:NA] = rz(th[:NA])          # stage A: exactly the generator's bottom view Rz(theta)
faces, rays = sc.pyramid_faces(7), sc._rays('cuda' if torch.cuda.is_available() else 'cpu')
for i in range(0, N, 32):
    imgs = sc.render(faces, R[i:i + 32].to(rays.device), rays).cpu().numpy()
    for j, im in enumerate(imgs):
        Image.fromarray(np.repeat(im[..., None], 3, -1)).save(f'{path}/images/pyr7_{i + j:05d}.png')
np.savez(path + '/rotations.npz', pyr7=np.einsum('vij,gjk->vgik', R.numpy(), sc.pyramid_group(7)).astype(np.float32))
print(f'stage pool: {split} {NA} bottom views + {NB} views with tilt uniform on [0, {tmax:g}] deg', flush=True)
'''

STAGE_PATCH = r'''

def apply_bottomfirst(root):
    """POSE3D_BOTTOMFIRST="NA_TRAIN,NA_TEST,GATE": stage A draws views [0, NA), stage B views [NA, N); gate in the loop."""
    f = os.path.join(root, "pose3d", "datasets/symsol.py")
    edit(f, "        self.max_equivalents = max([MAX_EQUIVALENTS] + [len(r) for r in self.rots])\n",
         "        self.max_equivalents = max([MAX_EQUIVALENTS] + [len(r) for r in self.rots])\n"
         "        import os as _os\n"
         "        _c = _os.environ.get('POSE3D_BOTTOMFIRST')\n"
         "        self.curriculum = None\n"
         "        if _c:\n"
         "            _na_tr, _na_te, _gate, *_s0 = _c.split(',')\n"
         "            _na = int(_na_tr if train else _na_te)\n"
         "            assert 0 < _na < len(self.rots), (_na, len(self.rots))\n"
         "            self.curriculum = (_na, float(_gate))\n"
         "            self.curriculum_stage = torch.full((1,), int(_s0[0]) if _s0 else 0, dtype=torch.long).share_memory_()\n"
         "            print(f'bottom-first ({\"train\" if train else \"test\"}): stage A = views 0..{_na - 1}, stage B = views '\n"
         "                  f'{_na}..{len(self.rots) - 1}; gate {float(_gate):g} deg', flush=True)\n")
    edit(f, "    def __getitem__(self, i):\n        rots = self.rots[i]\n",
         "    def _curriculum_index(self, i):\n"
         "        na, _gate = self.curriculum\n"
         "        st = int(self.curriculum_stage[0])\n"
         "        lo, hi = (0, na) if st == 0 else (na, len(self.rots))\n"
         "        if self.train:\n"
         "            self._draws = getattr(self, '_draws', 0) + 1\n"
         "            u = np.random.default_rng((st * 1000003 + i) * 7919 + self._draws).random()\n"
         "        else:   # fixed within a stage: the epochs of one stage are scored on the same views\n"
         "            u = np.random.default_rng(st * 1000003 + i).random()\n"
         "        return lo + min(int(u * (hi - lo)), hi - lo - 1)\n\n"
         "    def __getitem__(self, i):\n"
         "        if getattr(self, 'curriculum', None) is not None:\n"
         "            i = self._curriculum_index(i)\n"
         "        rots = self.rots[i]\n")
    f = os.path.join(root, "pose3d", "engine/trainer.py")
    edit(f, "        if run is not None:\n            run.log(metrics)\n        scheduler.step()\n",
         "        _tr, _va = getattr(train_loader, 'dataset', None), getattr(val_loader, 'dataset', None)\n"
         "        # under DDP the validation set is a Subset (strided shard): reach the Symsol inside it (bug fixed 2026-11-30)\n"
         "        _va = getattr(_va, 'dataset', _va)\n"
         "        if getattr(_tr, 'curriculum', None) is not None:\n"
         "            _gate = _tr.curriculum[1]\n"
         "            _st = int(_tr.curriculum_stage[0])\n"
         "            metrics['curriculum_stage'] = _st\n"
         "            _new = 1 if (_st == 1 or (mre is not None and mre < _gate)) else 0\n"
         "            import torch.distributed as _dist\n"
         "            if _dist.is_available() and _dist.is_initialized():\n"
         "                _t = torch.tensor([_new], dtype=torch.long, device=cfg.device); _dist.broadcast(_t, 0); _new = int(_t.item())\n"
         "            if is_main():\n"
         "                print(f'STAGE epoch {i + 1}: stage {\"AB\"[_st]}, median {mre} -> ' + ('switch to stage B (tilted views)' if _new != _st else 'stay'), flush=True)\n"
         "            for _d in (_tr, _va):\n"
         "                if getattr(_d, 'curriculum', None) is not None:\n"
         "                    _d.curriculum_stage[0] = _new\n"
         "        if run is not None:\n            run.log(metrics)\n        scheduler.step()\n")

apply_bottomfirst('/kaggle/working/GA-Research/pose3d')
print('patched: POSE3D_BOTTOMFIRST', flush=True)
'''

def build_bottomfirst(seed=0, na=4500, nb=9000, ma=1000, mb=1000, tmax=5.0, gate=3.0, epochs=68, watchdog=690):
    nb_, name = build(seed, epochs, watchdog); cells = nb_["cells"]
    def sub(old, new):
        hits = [c for c in cells if old in "".join(c["source"])]; assert len(hits) == 1, (old, len(hits))
        t = "".join(hits[0]["source"]); assert t.count(old) == 1, old; hits[0]["source"] = t.replace(old, new)
    sub("'--symsol_train_views', '4500'", f"'--symsol_train_views', '{na + nb}'")
    sub("'--symsol_test_views', '1000'", f"'--symsol_test_views', '{ma + mb}'")
    sub("if not os.path.exists(f'{DATA}/symsol_chile/train/rotations.npz'):\n",
        "if not os.path.exists(f'{DATA}/symsol_chile/train/rotations.npz'):\n"
        "    open('/kaggle/working/stage_pool.py', 'w').write(POOL_SRC)\n"
        f"    subprocess.run([sys.executable, '-u', '/kaggle/working/stage_pool.py', DATA, 'test', '{ma}', '{mb}', '{tmax}', '{6161 + seed}'], check=True)\n"
        f"    subprocess.run([sys.executable, '-u', '/kaggle/working/stage_pool.py', DATA, 'train', '{na}', '{nb}', '{tmax}', '{5252 + seed}'], check=True)\n"
        "if False:\n")
    sub("os.environ['POSE3D_SYMSOL_COS_SCALE'] = ",
        f"os.environ['POSE3D_BOTTOMFIRST'] = '{na},{ma},{gate}'\nos.environ['POSE3D_SYMSOL_COS_SCALE'] = ")
    t = "".join(cells[2]["source"]); k = "apply_chile3d('/kaggle/working/GA-Research/pose3d')"
    assert t.count(k) == 1; cells[2]["source"] = t.replace(k, k + STAGE_PATCH)
    new = name.replace("chile3d_pyr7", f"chile3d_pyr7_bottomfirst_t{tmax:g}")
    sub(f"RUN_NAME = '{name}'", f"RUN_NAME = '{new}'\nPOOL_SRC = {POOL_SRC!r}")
    cells[0]["source"] = (f"# BOTTOM-FIRST CURRICULUM (2026-11-29, human-requested), seed {seed}: 3D 7-gon; stage A trains on {na} exact "
                          f"bottom views until the validation median on bottom views is below {gate} deg, then stage B on {nb} views "
                          f"with tilt uniform on [0, {tmax:g}] deg until the end; {epochs} epochs of {na + nb} images. Recipe otherwise "
                          "unchanged (ImageNet ResNet-50). 2xT4.\n") + "".join(cells[0]["source"])
    return nb_, new

if __name__ == "__main__":
    a = sys.argv[1:]
    nb_, name = build_bottomfirst(int(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4]), float(a[5]), float(a[6]), int(a[7]), int(a[8]))
    json.dump(nb_, open(a[9], "w")); print(name)
