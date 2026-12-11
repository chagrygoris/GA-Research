"""Where do the pose token's attention windows sit on the sphere, how wide are they, and what n-lobed pattern do they
see? One checkpoint per call (env CKPT, NGON, COSDIR_SNAPSHOT, BDATA, EXTRA_ARGS, OUT .npz, NIMG default 300,
NWIN default 40). Saves:
  pts (P, 3)        the image tokens' directions on the hemisphere (z = optical axis);
  coh (P, C)        complex coherent part c_pc = mean_i f_ipc exp(i n theta_i) of every scalar token channel c
                    (theta_i = turn of image i): the part of the feature that follows the turn at frequency n;
  pattern (P,)      the n-lobed turn pattern 2 Re(c_p) (value at turn 0) for the channel whose coherent part winds n
                    times around the rings most strongly, score_c = sum over rings with more than 2n tokens of
                    |mean over the ring of c_pc exp(-i n psi_p)| (psi_p = token azimuth): a true n-lobed pattern
                    that turns with the object, not just a token that changes with the turn;
  pattern_r2 (P,)   per token, the fraction of that channel's variance explained by (cos n theta, sin n theta);
  centre (B, H, NWIN, 3)  per block B, head H and image, the centre of the head's angular window: the mean direction of
                    its angular attention weights softmax(s_h cos(angle(query direction, token direction))) at the true
                    pose, t = 0.9;
  rbar (B, H, NWIN) mean resultant length of that window (1 = a point, 0 = uniform); kappa (B, H, NWIN) the
                    von Mises-Fisher concentration with that rbar, kappa = rbar (3 - rbar^2) / (1 - rbar^2);
  full_ring (B, H, NWIN, 15)  the share of the head's full attention weight (all three logit terms) on each ring
                    of constant polar angle; ring_polar (15,) the rings' polar angles;
  s_h (B, H), theta (NWIN,) the images' turns."""
import os, sys, math
os.environ.setdefault("COSDIR_DATA", "/nonexistent")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from PIL import Image
import lib
from probe import pose_tokens, stream
from attn import parts

D, n = os.environ["BDATA"], int(os.environ["NGON"]); NIMG = int(os.environ.get("NIMG", 300)); NWIN = int(os.environ.get("NWIN", 40))
lib.CKPT = os.environ["CKPT"]; torch.set_num_threads(8)
m = lib.load_model(fused=False)
rots = np.load(D + "/test/rotations.npz")[f"pyr{n}"][:NIMG]
theta = np.arctan2(rots[:, 0, 1, 0], rots[:, 0, 0, 0])
with torch.no_grad():
    cond = torch.cat([m.condition(torch.from_numpy(np.stack([np.asarray(Image.open(D + f"/test/images/pyr{n}_{j:05d}.png").convert("RGB"))
                      for j in range(i, min(i + 25, NIMG))])).permute(0, 3, 1, 2).float() / 255) for i in range(0, NIMG, 25)])
P = cond.shape[1] - 1; pts = cond[0, :P, 1:4].numpy(); sig = cond[:, :P, 8:72].double().numpy()
e = np.exp(1j * n * theta)
coh = (sig * e[:, None, None]).mean(0)                     # (P, C) coherent part
z0 = np.round(pts[:, 2], 4); psi0 = np.arctan2(pts[:, 1], pts[:, 0]); score = np.zeros(coh.shape[1])
for v in np.unique(z0):
    idx = np.where(z0 == v)[0]
    if len(idx) > 2 * n: score += np.abs((coh[idx] * np.exp(-1j * n * psi0[idx])[:, None]).mean(0))
ch = int(score.argmax())
pattern = np.real(np.conj(coh[:, ch])) * 2                 # value at turn 0 of 2 Re(c e^{-i n theta})
f = sig[:, :, ch] - sig[:, :, ch].mean(0)
pred = 2 * np.real(coh[:, ch][None] * np.conj(e)[:, None])   # 2 Re(c e^{-i n theta})
pattern_r2 = 1 - ((f - pred) ** 2).mean(0) / np.maximum(f.var(0), 1e-12)

if NWIN == 0:
    np.savez(os.environ["OUT"], pts=pts, coh=coh, pattern=pattern, pattern_r2=pattern_r2, channel=ch, n=n); print("saved", os.environ["OUT"], "channel", ch); sys.exit()
z = np.round(pts[:, 2], 4); zs = np.unique(z)[::-1]; ring_id = np.searchsorted(-zs, -z)
ring_polar = np.degrees(np.arccos(np.clip(zs, -1, 1)))
B = len(m.vector_field.angular_attention); H = None
centre, rbar, full_ring = [], [], []
for img in range(NWIN):
    rec = []
    hooks = [a.register_forward_pre_hook(lambda mod, args, rec=rec: rec.append(parts(mod, args[0], args[1], args[3], args[4])))
             for a in m.vector_field.angular_attention]
    with torch.no_grad():
        stream(m.vector_field, pose_tokens(torch.from_numpy(rots[img, 0].astype(np.float32))[None]), torch.full((1,), 0.9), cond[img:img + 1].float())
    for h in hooks: h.remove()
    c_i, r_i, f_i = [], [], []
    for ang, sc, dist, *_ in rec:
        wa = ang.softmax(-1)[0, :, 0, 1:P + 1].double().numpy()           # (H, P) angular window only
        wf = (ang + sc + dist).softmax(-1)[0, :, 0, 1:P + 1].double().numpy()
        v = wa @ pts / wa.sum(-1, keepdims=True); r = np.linalg.norm(v, axis=-1)
        c_i.append(v / r[:, None]); r_i.append(r)
        f_i.append(np.stack([np.bincount(ring_id, weights=w, minlength=len(zs)) for w in wf]))
    centre.append(c_i); rbar.append(r_i); full_ring.append(f_i)
centre = np.transpose(np.array(centre), (1, 2, 0, 3)); rbar = np.transpose(np.array(rbar), (1, 2, 0))
full_ring = np.transpose(np.array(full_ring), (1, 2, 0, 3))
kappa = rbar * (3 - rbar ** 2) / np.maximum(1 - rbar ** 2, 1e-9)
s_h = np.stack([a.log_scale.clamp(max=math.log(a.max_scale)).exp().detach().numpy() for a in m.vector_field.angular_attention])
np.savez(os.environ["OUT"], pts=pts, coh=coh, pattern=pattern, pattern_r2=pattern_r2, channel=ch, centre=centre, rbar=rbar, kappa=kappa,
         full_ring=full_ring, ring_polar=ring_polar, s_h=s_h, theta=theta[:NWIN], n=n)
pol = np.degrees(np.arccos(np.clip(centre[..., 2], -1, 1)))
print("saved", os.environ["OUT"], "channel", ch, "pattern R2 max %.2f" % pattern_r2.max(),
      "| window centre polar median per block:", np.round(np.median(pol, axis=(1, 2)), 1), "kappa median", np.round(np.median(kappa, axis=(1, 2)), 1))
