"""Auxiliary turn-harmonic loss: pushes the sphere-token features directly to carry an n-lobed pattern
that turns with the object, instead of relying on the flow loss to discover it by itself (see
reports/cosdir_bottom_view.md, "Why identical runs break through at different times").

Why not read from the flattened tokens: the turn is already linearly readable there even in runs that
never grow an n-lobed pattern (diag2.py found R^2 around 0.997 in stalled checkpoints too), so a generic
MLP head on the flattened tokens could satisfy a turn-prediction loss without the tokens ever forming
lobes. Instead this head is forced to read a single per-azimuth Fourier coefficient computed ring by
ring, which is exactly the geometric quantity (reports call it u) that only a true n-lobed, phase-locked
pattern can supply.

Only valid for bottom views (tilt = 0): then the image turn about the optical axis is exactly the body's
own turn, and the token azimuths psi_p (fixed by the sphere lift's HEALPix points, identical across the
batch) are azimuths around the *body* axis too. For a tilted view this is no longer true (see the report's
"Other shapes" / "Widening the tilt" sections); do not apply this loss once tilt is nonzero without first
reworking it (options discussed: keep it as an approximation, or add an in-plane-rotation equivariance
loss, which needs no theta label and holds at any tilt).

Because an unlabelled symmetry order is not assumed, the loss is computed for every L = 1 .. Lmax: for an
n-gon, only the L that are exact multiples of n have a real target (cos(L theta), sin(L theta)) that is
the same across the shape's n equivalent poses (the training label picks one at random); for the other L
the averaged target is (close to) zero over many samples, and the loss simply asks those channels to stay
silent. No n is hard-coded, so the same loss applies unmodified to pyr7, pyr10, pyr13, prism10, ...
"""
import torch
import torch.nn as nn


def bottom_view_turn(rot_gt: torch.Tensor) -> torch.Tensor:
    """The body's turn about the optical axis (e3), in radians, for an exact bottom view (R e3 = e3).

    rot_gt: (B, 3, 3), body -> camera. Equivalent to the twist() helper in probes/cosdir_interp/turn_readout.py
    with tilt = 0, where the swing S is the identity.
    """
    return torch.atan2(rot_gt[:, 1, 0], rot_gt[:, 0, 0])


class RingFourierAux(nn.Module):
    """For each ring of the sphere-token cloud that has more than 2L tokens, a learned complex channel
    mix of the ring's scalar features is compared with (cos L theta, sin L theta), up to a learned phase
    per (ring, L) (the convention the token azimuths start from is arbitrary).

    pts: (P, 3) the sphere lift's fixed token directions (z = optical axis), identical across the batch
         (SphereCloudHead.lift.points). Only the first P tokens of the packed condition tensor are sphere
         tokens; the last one is the constant optical-axis token and is not passed here.
    scalars: width of the token's scalar-feature block (dircloud_scalars).
    Lmax: highest harmonic tried (16 covers pyr7, pyr10, pyr13, prism10: all have <= 16 lobes and every
          ring that can resolve them has > 32 tokens on the current nside=8 grid, i.e. > 2*16).
    """

    def __init__(self, pts: torch.Tensor, scalars: int, Lmax: int = 16, harmonics=None, norm: str = "cells",
                 log_every: int = 0):
        super().__init__()
        # harmonics: the L values used (default 1..Lmax). norm: "cells" averages the squared error over every valid
        # (ring, L) cell, so an L with few valid rings weighs little; "per_l" averages over the valid rings of each L
        # first and then over L, so every L weighs the same. log_every > 0: print the per-L loss averaged over that
        # many training steps (rank 0 only).
        if norm not in ("cells", "per_l"):
            raise ValueError(f"norm must be 'cells' or 'per_l', got {norm!r}")
        harmonics = list(range(1, Lmax + 1)) if not harmonics else sorted(int(L) for L in harmonics)
        self.Lmax = len(harmonics)                                      # number of harmonics (channels per token)
        self.norm = norm
        self.log_every = int(log_every)
        self.register_buffer("Ls", torch.tensor(harmonics, dtype=torch.float32), persistent=False)
        z = torch.round(pts[:, 2], decimals=4)
        zs = torch.unique(z, sorted=True).flip(0)                       # poles first
        ring_id = torch.searchsorted(-zs, -z)
        n_rings = len(zs)
        psi = torch.atan2(pts[:, 1], pts[:, 0])                         # (P,)
        Ls = torch.tensor(harmonics, dtype=torch.float64)
        L_psi = Ls[None, :] * psi[:, None].double()                     # (P, Lmax)
        self.register_buffer("cos_L_psi", L_psi.cos().float(), persistent=False)
        self.register_buffer("sin_L_psi", L_psi.sin().float(), persistent=False)
        M = torch.zeros(n_rings, pts.shape[0])
        M[ring_id, torch.arange(pts.shape[0])] = 1.0
        counts = M.sum(1)                                               # (n_rings,) tokens per ring
        self.register_buffer("M", M, persistent=False)                  # (n_rings, P): ring membership
        self.register_buffer("counts", counts.clamp(min=1.0), persistent=False)
        valid = counts[:, None] > 2 * Ls[None, :].float()                # (n_rings, Lmax)
        self.register_buffer("valid", valid, persistent=False)
        self.n_valid = float(valid.sum().clamp(min=1).item())
        if not bool(valid.any(0).all()):
            raise ValueError(f"no ring has more than 2L tokens for L in {[L for L, v in zip(harmonics, valid.any(0)) if not v]}")
        self.register_buffer("n_valid_per_l", valid.sum(0).clamp(min=1).float(), persistent=False)
        self._log_sum = None
        self._log_n = 0
        self.mix = nn.Linear(scalars, 2 * self.Lmax)                        # per-token complex coeff, every L
        # Free (cos, sin) phase per (ring, L), initialised to the identity rotation (1, 0): initialising at
        # (0, 0) instead would make phase / |phase| degenerate (undefined direction, ill-conditioned
        # gradient) at the start of training.
        init_phase = torch.zeros(n_rings, self.Lmax, 2)
        init_phase[..., 0] = 1.0
        self.phase = nn.Parameter(init_phase)

    def forward(self, sig: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """sig: (B, P, scalars) token scalar features (the same P tokens as pts, in order).
        theta: (B,) turn angle in radians. Returns a scalar loss."""
        B, P, _ = sig.shape
        g = self.mix(sig).view(B, P, self.Lmax, 2)                      # per-token complex coeff g_p^L
        g_re, g_im = g[..., 0], g[..., 1]                                # (B, P, Lmax)
        # g_p^L * exp(+i L psi_p), real/imag parts. The object's turn by theta moves a pattern on the
        # ring as h(psi) -> h(psi - theta); its Fourier coefficient at +L then picks up a factor
        # exp(+i L theta) only with this sign (checked by hand: with the opposite sign the predicted
        # phase turns backwards relative to theta, and no per-ring phase offset can undo a wrong sign).
        term_re = g_re * self.cos_L_psi[None] - g_im * self.sin_L_psi[None]
        term_im = g_im * self.cos_L_psi[None] + g_re * self.sin_L_psi[None]
        # ring sum (mean): (n_rings, P) @ (B, P, Lmax) -> (B, n_rings, Lmax)
        c_re = torch.einsum("rp,bpl->brl", self.M, term_re) / self.counts[None, :, None]
        c_im = torch.einsum("rp,bpl->brl", self.M, term_im) / self.counts[None, :, None]
        # free per-(ring, L) phase, normalised to a unit complex number
        ph = self.phase / self.phase.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        ph_cos, ph_sin = ph[None, ..., 0], ph[None, ..., 1]              # (1, n_rings, Lmax)
        pred_re = c_re * ph_cos - c_im * ph_sin
        pred_im = c_re * ph_sin + c_im * ph_cos
        Ls = self.Ls.to(theta.dtype)
        target_re = torch.cos(Ls[None, :] * theta[:, None])              # (B, Lmax)
        target_im = torch.sin(Ls[None, :] * theta[:, None])
        sq = (pred_re - target_re[:, None, :]) ** 2 + (pred_im - target_im[:, None, :]) ** 2  # (B, n_rings, Lmax)
        mask = self.valid[None].to(sq.dtype)
        per_l = (sq * mask).sum(dim=(0, 1)) / (B * self.n_valid_per_l)   # (n_L,) mean error of each L
        if self.log_every > 0 and self.training:
            self._log(per_l.detach())
        if self.norm == "per_l":
            return per_l.mean()
        return (sq * mask).sum() / (B * self.n_valid)

    def _log(self, per_l):
        """Rank 0 prints the per-L error every log_every steps: 1 = the readout predicts nothing (zero), 0 = the
        n-lobed component is fully phase-locked to the turn. For an L that is not a multiple of the symmetry order
        the target is random (a fresh equivalent pose per read), so about 1 is the best possible there."""
        import os
        if os.environ.get("RANK", "0") != "0":
            return
        self._log_sum = per_l if self._log_sum is None else self._log_sum + per_l
        self._log_n += 1
        if self._log_n >= self.log_every:
            m = (self._log_sum / self._log_n).tolist()
            print("AUXTURN " + " ".join(f"L{int(L)}={v:.4f}" for L, v in zip(self.Ls.tolist(), m)), flush=True)
            self._log_sum, self._log_n = None, 0
