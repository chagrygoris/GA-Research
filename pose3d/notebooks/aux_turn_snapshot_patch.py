"""Adds the auxiliary turn-harmonic loss (pose3d/models/aux_turn_loss.py) to the code snapshot of the Kaggle dataset
ga-research-offline-deps-natcos as uploaded on 2026-11-15 (the snapshot the bottom-view and bottom-first runs used:
it has the SYMSOL-CHILE generator, resumable training and the cosine attention, which no single git branch has).

Run after the runner's own patch cell (--dircloud_nside / --dircloud_grid). Every edit must apply exactly once, so a
different snapshot fails here instead of training something else. make_chile3d_auxturn.py embeds this file and
models/aux_turn_loss.py into the notebook.

New command-line options (FlowConfig): --aux_turn_loss_weight (0: off), --aux_turn_lmax, --aux_turn_harmonics,
--aux_turn_norm, --aux_turn_log_every; see the repository's config.py for their meaning.
"""
import os


def edit(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) == count, (path, old, s.count(old))
    open(path, "w").write(s.replace(old, new))


def apply(root, module_source):
    """root: the snapshot's pose3d/ folder (holding the pose3d package); module_source: aux_turn_loss.py's text."""
    p = lambda f: os.path.join(root, "pose3d", f)
    open(p("models/aux_turn_loss.py"), "w").write(module_source)
    edit(p("config.py"), "    dircloud_scalars: int = 64\n",
         "    dircloud_scalars: int = 64\n"
         "    # Auxiliary turn-harmonic loss (models/aux_turn_loss.py); exact bottom views only. 0: off.\n"
         "    aux_turn_loss_weight: float = 0.0\n"
         "    aux_turn_lmax: int = 16\n"
         "    aux_turn_harmonics: str = \"\"\n"
         "    aux_turn_norm: Literal[\"cells\", \"per_l\"] = \"cells\"\n"
         "    aux_turn_log_every: int = 50\n")
    edit(p("models/__init__.py"), "        n_points=cfg.data.points_n,\n",
         "        n_points=cfg.data.points_n,\n"
         "        aux_turn_loss_weight=fl.aux_turn_loss_weight, aux_turn_lmax=fl.aux_turn_lmax,\n"
         "        aux_turn_harmonics=fl.aux_turn_harmonics, aux_turn_norm=fl.aux_turn_norm,\n"
         "        aux_turn_log_every=fl.aux_turn_log_every,\n")
    cf = p("models/clifford_flow.py")
    edit(cf, "                 n_points: int = 256):\n",
         "                 n_points: int = 256,\n"
         "                 aux_turn_loss_weight: float = 0.0,\n"
         "                 aux_turn_lmax: int = 16,\n"
         "                 aux_turn_harmonics: str = \"\",\n"
         "                 aux_turn_norm: str = \"cells\",\n"
         "                 aux_turn_log_every: int = 0):\n")
    edit(cf, "                self.n_cond_mv = self.adapter.n_mv   # the cloud's size, not a free choice\n",
         "                self.n_cond_mv = self.adapter.n_mv   # the cloud's size, not a free choice\n"
         "        self.aux_turn = None\n"
         "        self.aux_turn_loss_weight = float(aux_turn_loss_weight)\n"
         "        if self.aux_turn_loss_weight > 0:\n"
         "            if cond_tokens != \"spherecloud\":\n"
         "                raise ValueError(\"aux_turn_loss_weight needs cond_tokens='spherecloud'\")\n"
         "            from pose3d.models.aux_turn_loss import RingFourierAux\n"
         "            self.aux_turn = RingFourierAux(\n"
         "                self.adapter.conv_adapter.lift.points, scalars=dircloud_scalars, Lmax=aux_turn_lmax,\n"
         "                harmonics=[int(L) for L in str(aux_turn_harmonics).split(',') if L.strip()],\n"
         "                norm=aux_turn_norm, log_every=aux_turn_log_every)\n")
    edit(cf, "        cond_mv, fisher_a = self._features(img, cls)\n",
         "        cond_mv, fisher_a = self._features(img, cls)\n"
         "        aux_loss = None\n"
         "        if self.aux_turn is not None:\n"
         "            # Bottom views only (tilt = 0); before the k-fold repeat below, in float32.\n"
         "            from pose3d.models.aux_turn_loss import bottom_view_turn\n"
         "            P = self.aux_turn.M.shape[1]\n"
         "            sig = cond_mv[:, :P, 8:8 + self.aux_turn.mix.in_features].float()\n"
         "            with torch.autocast(img.device.type, enabled=False):\n"
         "                aux_loss = self.aux_turn(sig, bottom_view_turn(rot_gt.float()))\n")
    edit(cf, "        loss = (pred - target).pow(2).sum(-1).mean()\n",
         "        loss = (pred - target).pow(2).sum(-1).mean()\n"
         "        if aux_loss is not None:\n"
         "            loss = loss + self.aux_turn_loss_weight * aux_loss\n")
