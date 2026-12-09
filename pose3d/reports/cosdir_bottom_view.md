# Why the cosine-attention GATr guesses the turn of bottom-view pyramids

Investigation, 2026-11-16. Scripts and numbers: `probes/cosdir_interp/` (`bottom_diag.py`, `ft.py`, `snr.py`).
Background: `reports/cosdir_mechanism.md` (how this model reaches high rotation degrees) and
`reports/symmetry_spectrum.md` on branch `claude/symsol-symsol2-differences-2dukos` (SYMSOL-CHILE).

## The task and the failure

* **Bottom view** (SYMSOL-CHILE, `--view bottom`): a pyramid with a regular `n`-sided base, seen from straight
  below. The only thing that varies is the turn `theta` about the optical axis, so the pose is `R = Rz(theta)`,
  and turns that differ by `360/n` degrees are the same image.
* **Model**: the cosine-direction attention GATr of `reports/cosdir_mechanism.md` (a flow model: a ResNet-50 turns
  the image into 89 tokens on the sphere, a GATr predicts the velocity of the pose), trained for 40 epochs with a
  cosine learning-rate schedule, one run per `n` (Kaggle kernels `bottom{4,5,7,10,13}-gatr-spherecloud-cosdir-h8-t4x2`).
* **Result of those runs**: the median rotation error ends at 22.6, 18, 13, 9 and 7 degrees for `n` = 4, 5, 7, 10,
  13. That is `90/n` degrees, the error of a model that knows the pose is a turn about the axis and guesses the
  turn.

All five runs have the same curve: a first plateau at 35 to 45 degrees for 17 to 18 epochs, one drop to `90/n`
between epochs 17 and 19, then nothing.

| n | median error by epoch (every 3rd) |
|---|---|
| 4 | 75 48 46 44 44 44 **24** 23 23 23 23 23 23 23 |
| 5 | 73 45 43 42 41 40 **18** 18 18 18 18 18 18 18 |
| 7 | 72 43 38 38 37 37 **15** 13 13 13 13 13 13 13 |
| 10 | 71 41 37 36 36 36 **17** 9 9 9 9 9 9 9 |
| 13 | 73 41 37 35 35 34 **8** 7 7 7 7 7 7 7 |

## Findings (square, `n` = 4, final checkpoint of the run, 1,000 test images)

**1. The image encoder knows the turn.** A linear read-out of `(cos 4 theta, sin 4 theta)` from the 89 x 64 scalar
features that the GATr receives reaches a held-out R² of 1.00 (0.99 even from their mean over tokens; 1.00 from
the ResNet map).

**2. The turn is on the sphere grid.** On the rings of 16 grid points around the optical axis, 15 to 25 % of the
signal's variance along the ring is at azimuthal frequency 4, and its phase follows the turn (coherence 0.76 to
0.80, where 1 is perfect). The rings of 4 and 8 points near the axis cannot hold frequency 4, as predicted, but
the outer rings can.

**3. The velocity already contains the right component, about 100 times too small.** For a fixed image, the
predicted velocity about the axis as a function of the pose's turn is a clean wave of frequency 4 whose phase
matches the true turn (aligned part 0.0055 of an amplitude 0.0055 at flow time 0.5; 0.0205 of 0.0208 at 0.9). The
correct field has amplitude of order 1.

**4. How far the model is from the best possible field.** With `v*` the exact velocity that flow matching
converges to (the average of the directions to the `n` equivalent poses, weighted by how likely each is given the
current pose; `vstar` in `ft.py`), and "blind" the same for a model that never sees the image:

| mean squared distance | value |
|---|---|
| blind field to `v*` (what knowing the turn is worth) | 0.789 |
| trained model to `v*` | 0.747 |
| trained model to the blind field | 0.078 |

The training loss at the plateau is 2.33, so the turn is worth a third of it, and the model has collected 5 % of
that. It is the blind field.

**5. The architecture can learn it, and so can plain flow matching, given more steps.** Training only the GATr
field from the final checkpoint, on frozen image tokens, AdamW at the run's full learning rate 1.41e-4, batch 64,
one (noise, time) sample per image (so one pass over the 4,500 images is 70 steps):

| passes | exact velocity as the target | standard flow matching (control) |
|---|---|---|
| 0 | 24.0 | 24.0 |
| 3 | 24.1 | 23.9 |
| 5 | 22.3 | 22.8 |
| 6 | 20.1 | 20.8 |
| 7 | 15.4 | 19.1 |
| 8 | 8.0 | 12.1 |
| 9 | 4.2 | 5.3 |
| 10 | 2.4 | 3.4 |
| 11 | 2.6 | 3.7 |
| 14 | 1.8 | (stopped at 11) |

(median error in degrees to the nearest equivalent pose, 200 test images, one sample each, 20 flow steps). Both
leave the plateau after about 350 steps and resolve the turn after about 700. The unchanged model, objective and
data therefore do learn the square's turn.

**6. The noise of the flow-matching target is not the obstacle.** At the plateau checkpoint the sampled target
adds a gradient noise of norm 8.7 per batch of 64, on top of a batch-to-batch scatter of 16 that the exact target
has as well; and the control in 5 follows the exact-target run with a delay of about one pass.

## Pentagon and 7-gon: the frozen-encoder test does not move them

The continuation test of finding 5 was repeated on the final checkpoints of the pentagon (`n` = 5) and 7-gon
(`n` = 7) runs, one thread or two per run, so 3 to 5 minutes per pass. Median error in degrees after the last pass
(start: 19.0 and 13.5; a guessed turn gives 18 and 12.9):

| what is trained, target, learning rate | passes | pentagon | 7-gon |
|---|---|---|---|
| field, standard flow matching, 1.41e-4 | 11 | 19.7 | 12.9 |
| field, standard flow matching, 7.07e-6 (the rate the runs ended with) | 8 | 19.4 | 13.0 |
| field + projection onto the sphere (1x1 convolution and lift, on cached ResNet maps), standard, 1.41e-4 | 10 | 19.8 | 12.8 |
| field + projection, exact velocity `v*` as the target, 1.41e-4 | 9 | 18.7 | 13.8 |

Nothing leaves the plateau, and the distance to the exact field does not shrink (pentagon 0.62 to 0.67, 7-gon 0.44
to 0.48). The square, under the first row's setting, was at 12 degrees after 8 passes and 3.4 after 10. (The end-to-end run in the next section shows that this test was too
restrictive for the pentagon.)

What differs, measured on the two checkpoints with `bottom_diag.py` (1,000 test images each):

| | square | pentagon | 7-gon |
|---|---|---|---|
| turn readable from the tokens, linear R² | 1.00 | 1.00 | 1.00 |
| share of the signal along a 16-point ring at azimuthal frequency `n` | 0.15 to 0.25 | 0.01 to 0.04 | 0.002 to 0.012 |
| coherence of that component's phase with the turn (1 = perfect) | 0.76 to 0.80 | 0.34 to 0.41 | 0.05 to 0.10 |

In all three cases the encoder knows the turn, but only for the square is it laid out on the sphere as a pattern
with `n` lobes around the optical axis that turns with the object. The attention windows of
`reports/cosdir_mechanism.md` read exactly such a pattern: the pose token looks at the sphere where its own body
direction points, so the value it reads depends on the pose's turn only if the features vary along the ring. For
the pentagon and 7-gon the turn is in the tokens as a code that is nearly the same at every ring position, which
the pose token can read but cannot compare with its own turn at frequency `n`.

A likely reason the square is special, not tested: the 7x7 feature map, the lift and the HEALPix grid all have
four-fold symmetry, so a four-lobed pattern fits them, while a five- or seven-lobed pattern does not.

## Pentagon, end to end with a constant learning rate: it learns the turn

Kaggle kernel `saudic/bottom5-gatr-cosdir-h8-constlr-e120-t4x2` (2026-11-16): the original pentagon run with two
changes, a constant learning rate (`--lr_schedule step --lr_step_gamma 1.0`) and 120 epochs instead of 40. Same
code snapshot, 2xT4, batch 64, seed 0, ResNet trainable; 72 s per epoch.

| epochs | median error, degrees |
|---|---|
| 1 to 14 | 74 down to 40 (first plateau) |
| 15, 16 | 28, 19.5 |
| 17 to 36 | 18 (guessed turn: 20 epochs) |
| 37 to 43 | 17.7, 17.6, 17.5, 16.7, 16.2, 14.0, 14.0 |
| 44, 45, 46 | 4.8, 2.2, 1.6 |
| 47 to 120 | 0.5 to 2.5, about 0.7 at the end (0.65 at epoch 120) |

Final evaluation (32 samples per image, 1,000 test views): median error 0.50 degrees, acc@15 1.0, log-likelihood
14.28 (uniform: -2.29).

![pentagon error by epoch](figures/cosdir_bottom5_mre.png)

The second plateau lasts about 27 epochs (1,900 steps of batch 512); the 40-epoch run had 22 epochs left when it
reached it, at a decaying rate. So the schedule explains the pentagon too, and the CPU test above was misleading
for it: it froze the ResNet and stopped after about 800 steps of batch 64. Which of the two (frozen ResNet, short
budget) made the difference is not known.


## 7-gon, end to end with a constant learning rate: it stays on the plateau

Kaggle kernel `cheesewaffler/bottom7-gatr-cosdir-h8-constlr-e120-t4x2` (2026-11-16): the same two changes on the
original 7-gon run.

| epochs | median error, degrees |
|---|---|
| 1 to 15 | 72 down to 37 (first plateau) |
| 16 | 18.7 |
| 17 to 120 | 12.3 to 13.5 (guessed turn: 12.9); mean 12.7 over epochs 17 to 40, 12.6 over 41 to 80, 12.5 over 81 to 120 |

![pentagon vs 7-gon error by epoch](figures/cosdir_bottom5_vs_bottom7_mre.png)

Final evaluation (32 samples per image, 1,000 test views): median error 11.75 degrees, acc@15 0.623, log-likelihood
7.84. The model stays on the guessed-turn plateau for 104 epochs, against 27 for the pentagon; the mean drifts down
by about 0.1 degrees over the run. So within 120 epochs the schedule does not explain the 7-gon. This is the case
that the grid argument singled out: 88 hemisphere points give at most 16 per ring around the optical axis, the
bare minimum for a 7-fold pattern, and the attention windows pass degree 7 at 6 to 32 % of its amplitude.

## 7-gon on a denser sphere grid with sharper attention: no change

Kaggle kernel `cheesewaffler/bottom7-gatr-cosdir-nside8-s60-constlr-e120-t4x2` (2026-11-17): the constant-rate
7-gon run with `--dircloud_nside 8` (368 hemisphere points, up to 32 per ring around the optical axis, instead of
88 with at most 16) and the cosine attention started at inverse temperature 60 instead of 30
(`notebooks/bottom7-gatr-cosdir-nside8-runner.ipynb`; 180 s per epoch on 2xT4).

| | 88 points, temperature 30 | 368 points, temperature 60 |
|---|---|---|
| first plateau ends | epoch 16 | epoch 16 |
| median error, epochs 17 to 120 | 12.3 to 13.5 | 12.4 to 13.1 |
| mean over epochs 17-40 / 41-80 / 81-120 | 12.66 / 12.63 / 12.53 | 12.70 / 12.70 / 12.66 |

Final evaluation (32 samples per image): median error 12.04 degrees, acc@15 0.614, log-likelihood 12.92 (88 points:
11.75 degrees, 0.623, 7.84). The log-likelihood is much higher although the turn is still guessed: it rewards how
tightly the poses are placed on the ring of turns about the axis, which the denser grid sharpens, not the turn.

The two curves coincide (figure above). So the number of points per ring and the width of the attention windows
are not, alone, what keeps the 7-gon at the guessed-turn level.

The next section tests the remaining suspect, the 7x7 ResNet feature map, which the lift only interpolates onto
the sphere (a denser sphere grid adds no information).

## 7-gon with a 14x14 feature map: the turn is learned

Kaggle kernel `cheesewaffler/bottom7-gatr-cosdir-grid14-nside8-s60-e120-t4x2` (2026-11-17): the denser-grid run
above plus `--dircloud_grid 14`, which runs the ResNet's last stage at stride 1 with dilation 2 (pretrained weights
kept; output checked against torchvision's own dilated ResNet-50), so the sphere tokens are lifted from a 14x14 map
instead of 7x7 (`notebooks/bottom7-gatr-cosdir-grid14-nside8-runner.ipynb`; 189 s per epoch on 2xT4).

| epochs | median error, degrees |
|---|---|
| 1 to 14 | 72 down to 38 (first plateau) |
| 15 | 14.2 |
| 16 to 60 | 12.4 to 13.1 (guessed turn 12.9: 45 epochs) |
| 61 to 66 | 12.0, 12.1, 11.7, 10.6, 7.4, 5.6 |
| 67, 68 | 1.8, 1.6 |
| 69 to 120 | 0.5 to 2.1, mean 0.74 over the last 20 epochs (0.56 at epoch 120) |

Final evaluation (32 samples per image, 1,000 test views): median error 0.40 degrees, acc@15 0.999, log-likelihood
13.28. The run that differs only
in the map size stayed at 12.4 to 13.1 degrees for all 120 epochs, so the 7x7 feature map was a limit for the
7-gon. Whether the 14x14 map is enough without the denser sphere grid and sharper attention was not run. The
second plateau lasts 45 epochs here against 27 for the pentagon.

## 10-gon and 13-gon with the 14x14 map, and the start temperature on the 7-gon

Four more runs of the 14x14 setup (2026-11-19; 368 sphere points, constant rate, 120 epochs, about 192 s per epoch on
2xT4; notebooks from `notebooks/make_bottom_grid14_variant.py`). "Start temperature" is the value the cosine
attention's inverse temperature `s_h` begins at (it is learnable, and capped at 100 in the code).

| kernel | pyramid | start temperature | median error, epochs 17 to 120 | last 20 epochs: mean | guessed turn |
|---|---|---|---|---|---|
| `cheesewaffler/bottom10-gatr-cosdir-grid14-nside8-s60-e120-t4x2` | 10-gon | 60 | 8.7 to 9.7 | 9.18 | 9.0 |
| `saudic/bottom13-gatr-cosdir-grid14-nside8-s60-e120-t4x2` | 13-gon | 60 | 6.8 to 7.7 | 6.95 | 6.9 |
| `pepeschneyne/bottom7-gatr-cosdir-grid14-nside8-s30-e120-t4x2` | 7-gon | 30 | 12.2 to 13.0 | 12.58 | 12.9 |
| (the run of the section above) | 7-gon | 60 | plateau to epoch 60, then down | 0.74 | 12.9 |
| `pepeschneyne/bottom7-gatr-cosdir-grid14-nside8-s100-e120-t4x2` | 7-gon | 100 | plateau to epoch 65, then down | 0.75 | 12.9 |

![7-, 10-, 13-gon with the 14x14 map](figures/cosdir_bottom_grid14_7_10_13.png)

**10-gon and 13-gon: not learned.** Both stay at their guessed-turn level for all 104 epochs after the first
plateau, with no trend. The setup that learns the 7-gon does not reach a 10- or 13-fold pattern in 120 epochs.

![start temperature on the 7-gon](figures/cosdir_bottom7_temperature_sweep.png)

**Start temperature on the 7-gon.** With 60 the error first drops below 5 degrees at epoch 67, with 100 at epoch
71; both settle at the same level (final 32-sample evaluation 0.40 and 0.46 degrees, acc@15 0.999 and 1.0). With
30, the value of all earlier runs, the model never leaves the plateau (final evaluation 12.21 degrees, acc@15
0.625). So with the 14x14 map the sharper attention is needed too: 30 fails, 60 and 100 succeed about equally.
Together with the earlier runs, the 7-gon needs both changes: a 14x14 map with temperature 30 fails, and
temperature 60 with a 7x7 map fails. One seed per setting, so "30 never learns" means "not in 120 epochs, seed 0".
(Correction, 2026-11-20: two later start-60 runs did not break through in 120 epochs; both changes make the 7-gon
learnable, not reliably learned. See the s_h section below.)
The learned values of `s_h` are not printed in the log and were not read from the checkpoints.

Final evaluations (32 samples per image): 10-gon median error 9.11 degrees, acc@15 0.825, log-likelihood 14.71;
13-gon 6.68 degrees, acc@15 1.0, log-likelihood 13.172. The high log-likelihoods again reflect how tightly the poses sit
on the ring of turns, not knowledge of the turn (acc@15 is 1.0 for the 13-gon only because a guessed turn is never
more than 13.8 degrees off).

## Why the 10-gon and 13-gon are not learned: the attention windows are too wide

CPU analysis of the four finished 14x14 checkpoints (`probes/cosdir_interp/diag2.py`, 600 test images each;
`gap_vs_n.py`). Columns: R2 of a linear read-out of the turn (cos and sin of n times the turn) from the sphere tokens;
the largest share of a ring's variance at azimuthal frequency n, and that component's phase coherence with the turn
(1 = it turns exactly with the object); the turn-dependent part of the predicted velocity; the median concentration
kappa of the pose token's attention windows (fitted as in `reports/cosdir_mechanism.md`), and the amplitude
a_n = i_n(kappa) / i_0(kappa) with which a window of that width passes a degree-n signal.

| checkpoint | learned? | R2 | n-lobed share / coherence | velocity, frequency n | median kappa | a_n (median) |
|---|---|---|---|---|---|---|
| 7-gon, start temperature 60 | yes | 1.00 | 0.92 / 1.00 | 2.5 | 25.7 | a_7 = 0.33 |
| 7-gon, start temperature 30 | no | 1.00 | 0.05 / 0.29 | 0.0 | 10.8 | a_7 = 0.07 |
| 10-gon, start temperature 60 | no | 1.00 | 0.03 / 0.18 | 0.0 | 24.2 | a_10 = 0.10 |
| 13-gon, start temperature 60 | no | 1.00 | 0.01 / 0.05 | 0.0 | 26.7 | a_13 = 0.03 |

* Every model knows the turn (R2 1.00). Success coincides with the turn being laid out on the sphere as an n-lobed
  pattern that turns with the object, which is the form the attention windows can read; only the successful run has it.
* The learned temperatures stay at their start values (about 29 for a start of 30, 54 to 60 for 60), and kappa is
  about 0.37 to 0.48 times s_h. So the start value fixes the window width for the whole run.
* At start temperature 60 the 10-gon's windows pass degree 10 at 0.10 and the 13-gon's degree 13 at 0.03: less than
  the 0.07 at which the 7-gon with start temperature 30 failed. The plausible mechanism is the same plateau as before:
  the n-lobed pattern gets gradient only through what the windows pass, and the windows only matter once the pattern
  exists, so a small a_n makes the escape from the guessed-turn plateau very slow or impossible.
* What learning the turn is worth to the loss also falls with n (distance between the exact and the best blind field:
  0.79, 0.65, 0.46, 0.34, 0.27 for n = 4, 5, 7, 10, 13), a second, milder reason the larger pyramids are harder.

Prediction: to pass degree n as well as the successful 7-gon passed degree 7 (a = 0.33), the windows need kappa of
about 50 for the 10-gon and 83 for the 13-gon, that is start temperatures of about 110 and 185. The code caps s_h at
100. A window of kappa 83 is 6.3 degrees wide, finer than the 7.3-degree spacing of the 368-point sphere grid, so the
13-gon probably also needs the next grid density (nside 16). This is a hypothesis from one seed per setting; the
10-gon at start temperature about 110 is the direct test.

Run on 2026-11-20/21 (results in the section on the higher start temperature below; four 180-epoch runs, about 10.4 h each on 2xT4, cap on s_h raised to 1000): the
10-gon at start 120 and the 13-gon at start 200, and each with the 8 heads of every block started at log-spaced
temperatures from 30 to 250 (wide heads for the low degrees, sharp ones for degree n). nside 16 costs about 4x per
step (CPU timing), 25 h per run, so it was not scheduled. Smoke tests (3 epochs): `pepeschneyne/bottom13-s200-smoke-e3-t4x2`
and `pepeschneyne/bottom13-spread-smoke-e3-t4x2`, both finite, 199 to 203 s per epoch.

## The learned s_h in all finished runs

The learned inverse temperatures of all 32 heads (4 blocks x 8) at the end of every finished cosine-attention run
(`results/s_h_final_all_runs.json`, `results/s_h_final_vs_weight_decay.json`):

![learned s_h, all runs](figures/cosdir_s_h_final_all_runs.png)

* **The average does not learn.** AdamW applies its default weight decay (0.01) to log s_h as to every parameter. That
  alone predicts the median s_h of every run within about 2 % (for example 57.2 against 57.0, 57.2, 56.7, 56.3 for the
  four runs started at 60), whether the run learned the turn or not. The gradient adds nothing systematic.
* **The heads spread apart in runs that learned.** The spread of log s_h across heads, after removing the decay, is
  0.053 to 0.091 in the four runs that learned (SYMSOL I, the pentagon, the 7-gon at start 60 and 100) and 0.025 to
  0.037 in the runs that did not (0.052 for the 13-gon). Some heads sharpen (up to 35.8 from 30, 65.7 from 60), others
  widen.
* **Bounded speed.** With one learning rate (1.41e-4) and about 70 steps per epoch, Adam can move log s_h by at most
  about 0.01 per epoch, so no head can change s_h by more than about 7 % during the 7 epochs of a breakthrough. A large
  jump at the breakthrough is impossible by construction; a small coordinated change is not.
* In the run started at 100 several heads end exactly at the cap (100).

## Summary of the s_h experiments

![starting s_h vs final error](figures/cosdir_s_h_vs_mre.png)

Final median rotation error (32-sample evaluation) of every 120-epoch bottom-view run with the 14x14 map and 368
sphere points, by starting s_h and number of pyramid sides. Dashed lines: the guessing level 90/n degrees, the error of
a model that knows everything but the turn. The 7-gon learned at 60 (one of three runs) and at 100; the 10- and 13-gon
were only run at 60. Not shown: the 60-epoch run with log s_h moving 30x faster (7-gon, start 30: 11.69 degrees).
Runs at 120 (10-gon) and 200 (13-gon), and with heads spread from 30 to 250, are scheduled for 2026-11-21.
Why the threshold moves with n: `figures/cosdir_s_h_scaling.png` (how much of degree n an attention window passes).

## Higher start temperature on the 10-gon and 13-gon (180 epochs)

Four runs of the 14x14 setup (2026-11-20/21; 368 sphere points, constant rate, 180 epochs, cap on s_h raised to 1000,
runners from `notebooks/make_sh_trace_variant.py`, 188 to 200 s per epoch on 2xT4). The single start values were chosen
so that the windows pass degree n about as much as start 60 passed degree 7 (see the section on why the 10- and 13-gon
are not learned); the spread runs start the 8 heads of every block at log-spaced values 30, 41, 55, 74, 101, 136, 185, 250.

| kernel | pyramid | start s_h | median error, epochs 20 to 170 | last epochs | final evaluation (32 samples) |
|---|---|---|---|---|---|
| `elizavetak0zlova/bottom10-s120-cap1000-e180-seed0-t4x2` | 10-gon | 120 | 8.6 to 9.6 | 175 to 180: 8.3, 7.8, 6.9, 6.1, 4.7 | 4.89, acc@15 0.994 |
| `elizavetak0zlova/bottom10-s120-cap1000-resume-e240-t4x2` (the same run, epochs 181 to 240) | 10-gon | 120 | | 181 to 184: 2.9, 1.65, 1.64, 1.02; last 20 epochs 0.36 to 1.21, mean 0.66 | **0.40, acc@15 1.0** |
| `elizavetak0zlova/bottom10-spread30-250-cap1000-e180-t4x2` | 10-gon | 30 to 250 | 8.7 to 9.5 | 9.0 | 8.99, acc@15 0.837 |
| `ainursarimov/bottom13-s200-cap1000-e180-seed0-t4x2` | 13-gon | 200 | 6.7 to 7.3 | 6.9 | 6.49, acc@15 1.0 |
| `ainursarimov/bottom13-spread30-250-cap1000-e180-t4x2` | 13-gon | 30 to 250 | 6.7 to 7.3 | 7.0 | 6.98, acc@15 1.0 |

![starting s_h vs final error](figures/cosdir_s_h_vs_mre.png)

![10- and 13-gon, error by epoch](figures/cosdir_bottom10_13_sweep_curves.png)

* **The 10-gon at start 120 is learned.** Continued from its epoch-180 resume checkpoint for 60 more epochs (constant
  rate, everything else unchanged; `--n_epochs` raised to 240 by adding it to `engine/resume.py`'s options that may
  differ on resume), the error kept falling: 2.9 degrees at epoch 181, about 1 by epoch 184, 0.4 to 0.9 from epoch 200
  on; final evaluation 0.40 degrees, acc@15 1.0, the same level as the 7-gon runs that learned (0.40 and 0.46). The
  first attempt to resume failed: the checkpoint is loaded with `map_location` set to the GPU, which moves the saved CPU
  random-number state there, and `torch.set_rng_state` refuses it ("RNG state must be a torch.ByteTensor"). The runner
  now moves that state back to the CPU before restoring it; the same fix belongs in `engine/resume.py` of the code
  snapshot, which is not on this branch. The median s_h at epoch 240 is 99 (range 79 to 112).
* **The 10-gon at start 120 leaves the plateau at the very end of the first 180 epochs.** After 155 epochs at the guessed-turn level it falls
  from about 8.6 degrees at epoch 170 to 4.7 at epoch 180, still falling when the run stops (final evaluation 4.89
  degrees, guessing level 9.0). This is the first 10-gon run below the guessing level; at start 60 it stayed there for
  120 epochs. Whether it reaches the 7-gon's sub-degree level is not known from this run.
* **The 13-gon at start 200 does not leave it in 180 epochs** (final evaluation 6.49 against 6.9).
* **Spreading the heads from 30 to 250 does not help either pyramid** in 180 epochs; both stay at the guessed turn.
  Only 1 to 2 heads per block are sharp enough for degree 10 or 13, which may be too few.
* **s_h at the 10-gon's breakthrough: no jump.** The median of the 32 values is 104.6 at epoch 170 and 104.1 at 180
  (from 120 at the start, weight decay). The largest per-epoch change of log s_h rises from 0.0025 on the plateau to
  0.009 to 0.012 in epochs 176 to 180: a few heads move slightly while the error falls, as at the 7-gon's transitions.
  The first transition (epochs 16 to 18, onto the plateau) again has the largest changes (0.027). In the spread runs
  the heads keep their spread (final values 28 to 222).
* One run per setting, and the 7-gon showed that the breakthrough epoch varies between identical runs, so "the 13-gon
  does not learn at 200" means "not in 180 epochs, in this run".

Diagnostics of the 14x14 section (`probes/cosdir_interp/diag2.py`, 600 test images, patched model so that s_h above 100
is not clipped; `results/diag2_sweep_*.json`):

| checkpoint | ring share at n / coherence | turn-following velocity at n | a_n median (max) |
|---|---|---|---|
| 10-gon, start 120, epoch 120 (plateau) | 0.033 / 0.52 | 1.2e-4 | 0.32 (0.57) |
| 10-gon, start 120, epoch 180 (breaking through) | 0.73 / 0.99 | 0.52 | 0.31 (0.56) |
| 10-gon, heads 30 to 250, epoch 180 | 0.026 / 0.06 | 1.3e-5 | 0.20 (0.69) |
| 13-gon, start 200, epoch 180 | 0.006 / 0.04 | 1.1e-6 | 0.30 (0.54) |
| (7-gon that learned, start 60, epoch 120) | 0.92 / 1.00 | 2.5 | 0.33 (0.60) |

* The prediction for the window width held: start 120 gives the 10-gon a median a_10 of 0.31, the value at which the
  7-gon learned, and by epoch 180 the 10-lobed pattern has formed (73 % of a ring's variance at frequency 10, phase
  coherence 0.99), while the window width did not change from epoch 120 to 180.
* The 13-gon at start 200 also reaches a_13 = 0.30, yet no 13-lobed pattern grows at all (share 0.006, below the
  10-gon's plateau value). So for the 13-gon the window width is not the only obstacle. Candidates: its windows (about
  6 degrees wide) are narrower than the spacing of the 368-point grid on the outer rings (11 degrees), and what the
  turn is worth to the loss falls with n (0.27 for n = 13 against 0.34 for n = 10). Not tested.

## Why the plateau ends suddenly: a geometric picture and a toy model

**Not grokking in the strict sense.** In the 10-gon run at start 120 the training loss stays at 2.32 to 2.36 from epoch
20 to 170 and falls to 2.26 by epoch 180 together with the validation loss: there is no phase of fitting the training
set first. It is a long plateau and a sudden escape from it, in training and validation alike.

**Geometry.** Symbols: theta is the turn of the pyramid about the optical axis, psi the azimuth of a point on a ring of
image tokens, phi the centre of a pose-token attention window, n the number of sides. Turning the pyramid by theta
shifts its n-fold pattern along every ring, so the turn-dependent part of a token feature on the ring is
c_n cos(n (psi - theta)) for some amplitude c_n. A window with concentration kappa centred at phi averages the ring; the
turn survives only at frequency n, with weight a_n = i_n(kappa) / i_0(kappa), and the head reads
a_n c_n cos(n (phi - theta)). A readout weight r turns that into velocity. So the turn reaches the output as a
product, a_n x c_n x r, and on the plateau c_n and r are both near zero. Under gradient descent each factor's gradient
is proportional to the others (the gradient of r carries a_n c_n, the gradient of c_n carries a_n r): both start
growing slowly, each speeds up the other, and the product stays small for a long time and then rises within a few
epochs. This is the plateau-and-drop of deep linear networks (Saxe, McClelland & Ganguli, "Exact solutions to the
nonlinear dynamics of learning in deep linear neural networks", ICLR 2014), where the plateau lasts about
ln(1 / starting size) / (strength of the input-output correlation along that mode); here that strength contains a_n.
A related observation: in grokking on modular addition the network also forms Fourier-mode circuits late (Nanda et al.,
"Progress measures for grokking via mechanistic interpretability", ICLR 2023); here the mode is frequency n on a ring.

**Toy model** (`probes/cosdir_interp/toy_plateau.py`, `results/toy_plateau.json`): one ring of 32 tokens carrying
cos(n (psi - theta)) plus a constant, a learnable circular convolution (encoder, 4 channels), 8 fixed von Mises-Fisher
windows of concentration kappa at random centres (attention), a learnable linear readout to (cos n theta, sin n theta),
encoder and readout started at scale eps, minibatches of 64 turns with target noise of standard deviation 2 (the
flow-matching target is mostly noise around a small turn-dependent mean). n = 10, three seeds per setting.

![toy model of the plateau](figures/cosdir_toy_plateau.png)

* Every run shows the plateau at the turn-blind loss and then a sudden drop.
* Gradient descent: plateau length proportional to a_10^-1.07 (from 11,000 steps at a_10 = 0.003 to 75 at 0.28), and
  linear in ln(1 / eps) (about 500 more steps per factor of 10), as the deep-linear-network solution predicts.
* Adam: plateau length proportional to a_10^-0.55 and independent of eps (Adam rescales each parameter's step by its
  gradient's size), so the window width still sets the length, more weakly.
* The seeds agree closely in the toy (within about 10 %). The large spread of the real runs (a 7-gon breakthrough at
  epoch 61 in one run and none by 120 in an identical one) is therefore not explained by this toy; it presumably comes
  from what the toy leaves out, such as the competition with everything else the shared weights learn. Not tested.

**The real 10-gon has the same signature** (diag2 on the snapshots of the start-120 run, `results/diag2_sweep_b10s120_e*.json`):

| epoch | turn-following velocity at frequency 10 | growth rate since the previous row (per epoch) | ring share at 10 | phase coherence | a_10 |
|---|---|---|---|---|---|
| 10 | 1.4e-6 | | 0.011 | 0.12 | 0.35 |
| 30 | 6.7e-5 | (first transition) | 0.017 | 0.18 | 0.36 |
| 90 | 1.0e-4 | 0.008 | 0.020 | 0.36 | 0.32 |
| 120 | 1.2e-4 | 0.004 | 0.033 | 0.52 | 0.32 |
| 150 | 3.0e-4 | 0.031 | 0.064 | 0.80 | 0.31 |
| 180 | 0.52 | 0.25 | 0.73 | 0.99 | 0.31 |

* The growth rate itself grows (0.004, 0.031, 0.25 per epoch): faster than exponential, which is what a product of
  growing factors gives and what a single exponential mode would not.
* The phase coherence rises steadily through the plateau (0.18, 0.36, 0.52, 0.80): the pattern lines up with the turn
  long before its amplitude matters, so the plateau is not idle. The window width stays the same throughout.
* Why the 10-gon at a_10 = 0.31 waited about 155 epochs while the 7-gon at a_7 = 0.33 waited 45 (in the run that
  learned): in the picture above the other factors must be weaker for the 10-gon: the image's finer 10-fold detail in the
  ResNet features (c_n at the start) and the smaller value of knowing the turn (0.34 against 0.46). Not separated here.

## s_h epoch by epoch on the 7-gon: not the cause of the breakthrough, and the breakthrough is not reliable

Three runs of the 14x14 setup on the 7-gon (2026-11-19/20; 368 sphere points, constant rate; runners from
`notebooks/make_sh_trace_variant.py`). A watcher thread in each notebook read the per-epoch resume checkpoint and
logged all 32 values of s_h (4 blocks x 8 heads) and, where s_h is learnable, Adam's first and second moments of
log s_h (m and v; |m| / sqrt(v) near 1 means a consistent gradient sign, near 0 noise). It also saved model
snapshots for CPU analysis.

| kernel | s_h | epochs | median error, last 20 epochs | final evaluation (32 samples) |
|---|---|---|---|---|
| `pepeschneyne/bottom7-shtrace-s60-learn-t4x2` ("trace") | starts at 60, learnable | 120 | 12.3 to 12.9 | 12.12, acc@15 0.609 |
| `saudabubin/bottom7-shtrace-s60-frozen-t4x2` ("frozen") | fixed at 60 | 120 | 12.4 to 12.9 | 11.91, acc@15 0.625 |
| `avgurpetrovich/bottom7-shtrace-s30-free30x-t4x2` ("fast") | starts at 30, log s_h moves 30x faster, cap 1000 | 60 | 12.3 to 13.1 | 11.69, acc@15 0.637 |

None of the three left the guessed-turn plateau (12.9 degrees).

![s_h per head and block, with the error curves](figures/cosdir_bottom7_s_h_trace.png)

* **The breakthrough is stochastic.** The trace run has the same configuration and seed as the first start-60 run of
  the 14x14 section, which broke through at epoch 61. The two error curves differ by about 1 % from epoch 1 on (GPU
  nondeterminism) and part at the plateau: one learns, the other does not in 120 epochs. Of the four 7-gon runs with
  the 14x14 map and start s_h of at least 60, two learned (start 60, start 100) and two did not (trace, frozen). The
  conclusion of the 14x14 section is corrected accordingly: the 14x14 map with start s_h 60 or more makes the 7-gon
  learnable, not reliably learned in 120 epochs.
* **s_h moves only at the first two transitions, and they do not need it.** The largest per-epoch changes of log s_h
  fall at epoch 2 (error 73 to 53 degrees) and epochs 14 to 16 (38 to 13 degrees, when the ring of possible poses is
  found), in the trace run (largest single change 0.025) and in the fast run (0.45 and 0.74: one head doubles). The
  frozen run makes the same transitions at the same epochs (15) with s_h fixed. Between them the trace run's median
  s_h falls smoothly from 60 to 57, as weight decay predicts, and Adam's |m| / sqrt(v) is 2.0 in the first epoch and
  0.11 to 0.16 afterwards: no consistent push.
* **The fast run spreads its heads but does not learn.** By epoch 16 its 32 values span 16 to 97 (median 38). Its
  windows are wider than at start 60 (median a_7 = 0.14 against 0.33), and the 60 epochs are short.

**What grows on the plateau.** The diagnostics of the 14x14 section (`probes/cosdir_interp/diag2.py`, 600 test
images) on the snapshots (`results/diag2_snap_*.json`, `results/plateau_growth.json`): the turn-following
frequency-7 part of the predicted velocity at t = 0.9 (zero for a model that guesses the turn), the largest share of a
ring's token variance at azimuthal frequency 7, its phase coherence with the turn, and the median window pass a_7.

| snapshot | velocity, turn-following frequency 7 | ring share at 7 | coherence | a_7 |
|---|---|---|---|---|
| frozen, epoch 10 | 3.1e-6 | 0.028 | 0.26 | 0.33 |
| frozen, epoch 60 | 9.1e-5 | 0.028 | 0.11 | 0.35 |
| frozen, epoch 120 | 1.1e-3 | 0.122 | 0.89 | 0.34 |
| trace, epoch 10 | 5.3e-6 | 0.038 | 0.39 | 0.32 |
| trace, epoch 60 | 5.4e-5 | 0.032 | 0.15 | 0.34 |
| trace, epoch 120 | 6.1e-4 | 0.068 | 0.35 | 0.30 |
| fast, epochs 10 / 15 / 20 / 60 | 1.1e-6 / 3.8e-6 / 6.5e-5 / 2.0e-5 | 0.03 to 0.04 | 0.2, at 60: 0.04 | 0.13 to 0.15 |
| run that learned, epoch 120 | 2.5 | 0.92 | 1.00 | 0.33 |

![growth on the plateau](figures/cosdir_bottom7_plateau_growth.png)

* The windows are as wide in the runs that stayed on the plateau as in the one that learned (a_7 0.30 to 0.35 against
  0.33), so window width does not separate them.
* The 7-lobed pattern is there and grows: in the frozen run the turn-following velocity rises about 10x every 60
  epochs, and by epoch 120 a ring carries 12 % of its variance at frequency 7, turning with the object (coherence
  0.89). It is still about 2,000x below the run that learned. In the fast run, with windows half as wide in degree 7, nothing grows: at epoch
  60 the turn-following velocity is lower than at epoch 20 and the pattern has no phase coherence (0.04).
* Plausible picture: the plateau is a saddle, and the n-lobed direction escapes it roughly exponentially from a tiny
  starting amplitude. The epoch of the breakthrough is then set by that amplitude and the growth rate, so runs that
  differ only by noise break through at different times, some after 120 epochs. This is a reading of three
  snapshots per run, not a measured growth law.

So the answer to "is the 7-gon's breakthrough connected with a jump in the learned s_h": no. s_h jumps at the earlier
transitions, a frozen s_h does not prevent them, and what precedes the breakthrough is the slow growth of the n-lobed
pattern at unchanged window width.

## Image2Sphere with L = 6 on the 7-gon: the constant rate changes nothing

Kaggle kernel `arynabiaroza/symsol-bottom7-i2s-l6-constlr-e120-l4` (2026-11-16): the 40-epoch run
`arynabiaroza/symsol-chile-bottom7-i2s-l6-l4` (Image2Sphere, spherical-harmonic degrees up to `L` = 6, so no degree-7
component) with a constant learning rate after its 5 warm-up epochs and 120 epochs. Same snapshot, 4xL4.

| | 40 epochs, cosine | 120 epochs, constant |
|---|---|---|
| median error, last 20 epochs | 5.7 to 6.7 | 5.6 to 7.0 |
| final evaluation, 32 samples: median error | 6.49 | 6.74 |
| acc@15 | 0.88 | 0.919 |
| log-likelihood | 4.52 | 4.11 |

Both runs reach 6 to 7 degrees by epoch 18 and stay there; 80 more epochs at the full rate move nothing. So for
this model the level is a limit of the model, not of the schedule, as its band limit predicts.

![7-gon: GATr vs Image2Sphere](figures/cosdir_bottom7_gatr_vs_i2s.png)

**The same scaling as for the GATr** (`cheesewaffler/bottom7-i2s-l6-grid14-proj3-constlr-e120-t4x2`, 2026-11-17;
`notebooks/bottom7-i2s-l6-grid14-runner.ipynb`): `--i2s_grid 14` (the ResNet map at 14x14, as above) and
`--i2s_proj_rec_level 3` (the map is projected onto 400 hemisphere points instead of upstream's 104), constant rate,
120 epochs, `L` = 6 unchanged; 2xT4 instead of 4xL4, same global batch 64; 55 s per epoch.

| | 7x7 map, 104 points | 14x14 map, 400 points |
|---|---|---|
| median error, epochs 21 to 120: mean | (6 to 7 throughout) | 6.66 |
| median error, last 20 epochs | 5.6 to 7.0 | 5.4 to 7.2 (mean 6.65) |
| epoch 120 | 6.8 | 6.25 |

No change: the level is the same 6 to 7 degrees, reached at the same epoch (about 15). The larger map that took the
cosine-attention GATr from 12.6 to 0.4 degrees does nothing for a model limited to degree 6. The kernel ended with an
error after training, in the final evaluation (this snapshot calls the flow models' likelihood on Image2Sphere:
`'I2SReal' object has no attribute 'condition'`), so there is no 32-sample evaluation or log-likelihood for this
run; the per-epoch errors are complete.

Note that this level is half the 12.9 degrees of a guessed turn. Why a degree-6 model does better than guessing on
the bottom view was not investigated. One untested explanation: it cannot represent seven equal peaks, but it can
put one broad peak on one of the seven equivalent poses.

## 28x28 feature map: the 13-gon is learned (2 of 3 seeds), the 10-gon is not

**Why a finer map.** The ResNet feature map samples the silhouette's rim with a fixed number of cells. The rim is a
circle of about 57 px radius, so about 361 px around; an `n`-lobed pattern on it has 361/`n` px per lobe, and a map whose
cells are `c` px wide has 361/(`n c`) cells per lobe. An `n`-fold pattern needs at least 2 cells per lobe (the sampling
theorem: two samples per period). On the 14x14 map (`c` = 16 px) the 13-gon has 1.7 cells per lobe and formed no pattern
at all, while the 7-gon (3.2) and the 10-gon (2.3) did. Dilating the last two ResNet stages (`--dircloud_grid 28`,
stride 8, pretrained weights kept) gives `c` = 8 px: 3.5 cells per lobe for the 13-gon, 4.5 for the 10-gon.

**Memory.** The 28x28 activations left too little memory on a T4: the first launch ran out of CUDA memory in the GATr.
GATr's own block checkpointing (each block recomputed in the backward pass; same function and parameters) fixed it at
about 280 to 300 s per epoch on 2xT4. Every run was stopped by the Kaggle watchdog after its first session (epoch 138 or
145) and continued from its per-epoch checkpoint (the resume needed two fixes: the RNG state moved back to the CPU, and
`--n_epochs` allowed to change).

**Runs** (240 epochs, constant learning rate, 368 sphere points, s_h learnable; the breakthrough epoch is the first
epoch whose validation median falls below half the guessing level 90/`n`):

| pyramid | start s_h | seed | breakthrough epoch | final 32-sample median |
|---|---|---|---|---|
| 13-gon | 200 | 0 | 185 | **0.46** (acc@15 1.0) |
| 13-gon | 200 | 1 | 84 | not resumed; 0.55 to 0.9 over epochs 135 to 145 |
| 13-gon | 200 | 2 | none | 6.66 (guessing level 6.9) |
| 10-gon | 120 | 0 | none | 9.54 (guessing level 9.0) |

![28x28 runs](figures/cosdir_g28_curves.png)

**The 10-gon control contradicts the prediction.** At 14x14 with start s_h 120 the 10-gon broke through at epoch about
175 (2.3 cells per lobe); with 4.5 cells per lobe I predicted an earlier breakthrough. It stayed at the guessing level
for all 240 epochs. So more cells per lobe is necessary below 2 (the 13-gon) but does not shorten the plateau above it:
the plateau length is dominated by something else, and it varies a lot between seeds (13-gon: epochs 84, 185 and never
in 240 with identical settings except the seed). One run per setting cannot separate the map from the seed.

**What the learned 13-gon looks like** (seed 1, snapshots; ring share: the fraction of the ring-reading head's attention
on the ring of tokens 20 to 65 degrees from the optical axis, where the 13-lobed pattern lives; coherence: how well the
pattern's phase follows the object's turn over 300 test images, 1 = perfectly; a_13 = i_13(kappa)/i_0(kappa) at the
head's concentration kappa about 0.4 s_h, the fraction of a 13-fold pattern its window passes):

| epoch | 60 | 75 | 90 | 105 | 145 |
|---|---|---|---|---|---|
| ring share | 0.03 | 0.17 | 0.70 | 0.78 | 0.84 |
| coherence | 0.21 | 0.94 | 0.99 | 1.00 | 1.00 |

At epoch 145 the head's a_13 is 0.37. As in the 10-gon, coherence rises first (epoch 75, error still at guessing),
then the head moves its window onto the ring, then the error falls. The 3D picture of the windows
(`figures/cosdir_vmf_windows_3d.png`) shows this head's window sliding along the 13-lobed ring as the pose hypothesis
turns, and, for the failed 14x14 13-gon, a head that looks at the rim where there is no pattern.

## The bottom-view recipe on the 3D SYMSOL-CHILE 7-gon: not learned

Question (requested 2026-11-22): does the recipe that learned the bottom-view 7-gon (14x14 feature map, 368 sphere
points, start s_h 100, learnable, constant learning rate, 4,500 train / 1,000 test views) also learn the 7-gonal pyramid
when its poses are uniform on all rotations SO(3), the original SYMSOL-CHILE task? The only change is the data
(`--symsol_set 14`: pyr7 rendered with `--view random`; runner `notebooks/make_chile3d_runner.py`). 180 epochs, seeds 0
and 1, 2xT4, 190 s per epoch (the same as the bottom view).

| run | final 32-sample median | acc@15 | breakthrough |
|---|---|---|---|
| 3D, seed 0 | 12.74 | 0.597 | none in 180 epochs |
| 3D, seed 1 | 13.11 | 0.584 | none in 180 epochs |
| bottom view, same recipe (reference) | 0.46 | | epoch about 70 |

![3D 7-gon](figures/cosdir_chile3d_pyr7.png)

Both runs make the usual first drop (to the guessing level 90/7 = 12.9 degrees, at epoch 25 instead of 16) and then stay
there, matching Image2Sphere on the same shape (12.67, reports/symmetry_spectrum.md on the SYMSOL-CHILE branch).
Not tested, but likely reasons, from the mechanism of the bottom view:
* On the bottom view the 7-lobed pattern sits on a ring around the optical axis, where the image tokens' fixed
  directions and the cosine windows are centred. With a tilted pyramid the ring around its axis is off-centre and
  foreshortened into an ellipse in the image, so no fixed window rides along it as the hypothesis turns.
* 4,500 views sample a one-parameter set of turns densely but the three-parameter SO(3) sparsely: about 1,500 times
  fewer views per unit of pose space.
What would separate the two: the same model on 3D views restricted to small tilts (pose = small tilt then turn about
the axis), and on 10x more 3D views.

## Is the turn in the image, and in which backbone? (3D 7-gon, CPU read-outs)

The 3D model's own encoder gives a held-out R^2 of about 0 for (cos 7 theta, sin 7 theta), where theta is the turn
about the pyramid's own axis from the swing-twist split of the pose, while the axis direction reads out at 0.999
(`probes/cosdir_interp/turn_readout.py`, 1,879 images). Here the same read-out is applied to other features
(`probes/cosdir_interp/turn_readout_backbones.py`). The features are raw pixels (56 x 56, grey), an ImageNet ResNet-50
(the start of every SYMSOL run) and the ResNet-101 of the Pascal3D+ run (`reports/pascal_cosdir.md`, trained with
synthetic renders to report pose). The CNN features are taken from the last stage, average-pooled globally ("global")
or to a 4 x 4 grid ("4x4"). Each is scored on the standard renders and on the same poses re-rendered with all 14
edges drawn black (`probes/cosdir_interp/render_chile_edges.py`; the 7-fold symmetry is kept). There are two
read-outs: ridge regression ("linear") and 10 nearest neighbours ("kNN", non-linear).

![standard (top) and black-edge (bottom) renders](figures/chile3d_edges_demo.png)

| features | standard: turn, linear | standard: turn, kNN | edges: turn, linear | edges: turn, kNN | axis, linear (std / edges) |
|---|---|---|---|---|---|
| raw pixels | -0.01 | -0.03 | **0.17** | **0.23** | 0.84 / 0.80 |
| ImageNet ResNet-50, global | 0.02 | 0.12 | 0.03 | 0.09 | 0.96 / 0.97 |
| ImageNet ResNet-50, 4x4 | (unstable) | 0.15 | (not finished) | | 0.84 |
| Pascal ResNet-101, global | **0.10** | 0.11 | 0.08 | 0.11 | 0.97 / 0.98 |
| Pascal ResNet-101, 4x4 | 0.03 | 0.15 | (unstable) | 0.12 | 0.94 / 0.96 |
| the 3D model's own encoder (trained 180 epochs) | ~0 | | | | 0.999 |

Linear R^2 of the turn by tilt, the angle between the pyramid's axis and the optical axis: the Pascal backbone reaches
0.38 (global) and 0.43 (4x4) for tilts under 30 degrees and 0.25 / 0.28 for 30 to 60, where ImageNet stays near 0. With
black edges the pixels reach 0.25 / 0.35 for tilts of 60 to 120 degrees (side views), where the edges show the faces
most clearly.

**Reading.**
1. **The turn is in the images, but not in an easy form.** Even raw pixels give R^2 about 0 on the standard renders,
   though the faces visibly differ in shading. With 1,879 views spread over all rotations these read-outs lack power,
   so R^2 about 0 means "not readable linearly or locally", not "absent".
2. **Black edges make the turn more readable in pixels** (0 to 0.17 / 0.23), mostly for side views. The CNN features
   pool that gain away: neither backbone improves on the edge images.
3. **The Pascal backbone carries some of the turn for near-bottom views** (R^2 about 0.4 under 30 degrees of tilt), and
   ImageNet's does not. That fits the idea that training with synthetic renders to report pose removes some
   invariance. But overall it is far from the R^2 of 1.00 that the bottom-view models reach.
**Follow-up GPU run (2026-11-24/25, human-approved option (a)): the Pascal backbone as the starting encoder.**
The same 3D recipe, but with a ResNet-101 encoder started from the Pascal3D+ run's backbone (EMA weights, loaded
strictly; runner `notebooks/make_chile3d_runner.py` with PASCAL=1), 180 epochs on 4xL4 (69 s per epoch). It made the
usual first drop and then stayed at the guessing level, like the two ImageNet-started runs: final 32-sample median
**13.31 degrees**, acc@15 0.569 (curve in `figures/cosdir_chile3d_pyr7.png`). The Pascal initialisation alone does not
fix the 3D 7-gon.

4. Every number here is far below 1, so neither change alone looks like a full fix. The direct route is to supervise
   the turn: an auxiliary loss on (cos 7 theta, sin 7 theta) from the encoder's features, which are the same for all 7
   equivalent poses. It can be combined with the Pascal initialisation.

## More training views (3x and 10x): still the guessing level

Question (requested 2026-11-25): is the 3D 7-gon failure a data problem? SYMSOL methods train on 45k-100k views per
shape, and our 4,500 is below the smallest setting any of those papers reports (`reports/chile3d_literature.md`). Same
recipe (ImageNet ResNet-50, 14x14 map, s_h 100, constant learning rate, seed 0), with 13,500 and 45,000 training
views and about 20,000 optimizer steps each (1.6x the steps of the 4,500-view runs), on 4xL4
(`notebooks/make_chile3d_datascale.py`).

| training views | steps | images seen | final 32-sample median | acc@15 |
|---|---|---|---|---|
| 4,500 (2 seeds) | 12,650 | 0.81M | 12.74 / 13.11 | 0.60 / 0.58 |
| 13,500 | 20,040 | 1.28M | 13.37 | 0.566 |
| 45,000 | 20,390 | 1.31M | 13.16 | 0.579 |

![data scaling](figures/cosdir_chile3d_datascale.png)

Against the number of training images seen, the four curves lie on top of each other. The first drop (from about 38
degrees to the guessing level, i.e. the axis learned) comes after about 100k images whatever the dataset size, and
none of the runs leaves the guessing level afterwards. Ten times more distinct views changes nothing within this
budget, so too little data is not the explanation, at least up to 45k views and 1.3M images seen. Two things remain
untested: much longer training (the strongest SYMSOL models see about 100M images) and more than 45k views.

## Easy-to-hard curriculum, from the bottom view to all tilts: still the guessing level

Question (requested 2026-11-25): the same model learns the turn of the bottom-view 7-gon, so does starting from bottom
views and widening the tilt carry that over to 3D? Runner `notebooks/make_chile3d_curriculum.py`, same recipe
(ImageNet ResNet-50, 14x14 map, s_h 100, constant learning rate), 4xL4:
* **Training pool:** 20,000 views R = Rz(phi) Ry(tilt) Rz(theta), where the tilt is the angle between the pyramid's
  axis and the bottom-view direction, uniform on [0, 180] degrees.
* **Schedule:** in epoch e only views with tilt <= T(e) are drawn, with T rising linearly from 15 degrees to 180 by
  epoch 33 of 64. After that the draws are weighted by sin(tilt), so the training distribution equals the uniform test
  distribution.
* **Budget:** about 20,000 steps, as in the data-scaling runs. The test set is the usual 1,000 views uniform on all
  rotations.

| run | final 32-sample median | acc@15 |
|---|---|---|
| curriculum | 14.13 | 0.536 |
| uniform pool, 4,500 views (2 seeds) | 12.74 / 13.11 | 0.60 / 0.58 |

![curriculum](figures/cosdir_chile3d_curriculum.png)

The uniform-test error falls as the tilt limit widens and reaches the guessing level when the limit nears 180 degrees
(epoch 28-30). After that it stays there, noisier than the uniform runs.

**The turn read-out of the final encoder** (`probes/cosdir_interp/turn_readout.py`, 1,879 images; held-out R^2 of
(cos 7 theta, sin 7 theta)) is about 0 at every tilt, including tilts under 30 degrees:

| features | all tilts | 0-30 | 30-60 | 60-90 | 90-120 | 120-180 | axis |
|---|---|---|---|---|---|---|---|
| tokens (368 x 64) | -0.09 | -0.05 | -0.28 | 0.01 | -0.12 | -0.07 | 0.999 |
| ResNet map, pooled | -0.005 | 0.02 | -0.01 | -0.01 | -0.01 | -0.02 | 0.995 |

So the curriculum did not leave the turn in the encoder, not even for near-bottom views. The likely reason is that the
easy stage was too short to be learned at all. The bottom-view runs needed about 300k images (epoch about 70 of 4,500
views) to break through their plateau. Here the tilt limit stayed under 30 degrees for only 4 epochs (about 80k
images), and under 60 degrees for 9. A curriculum that waits for the easy stage would hold the bottom view
(tilt <= 5-10 degrees) until the turn is learned there, as measured on bottom-view validation images, and only then
widen. That has not been run.

## Gated curriculum: even views within 10 degrees of the bottom are not learned

Question (requested 2026-11-26): the widening curriculum moved on before its easy stage was learned. What if the tilt
limit only widens once the current range is learned? Runner `notebooks/make_chile3d_gated.py`, 2xT4:
* **Pools:** 10,000 training and 1,500 validation views, both with tilt uniform on [0, 180] degrees.
* **Stage 1:** tilt <= 10 degrees, for training and for the per-epoch validation.
* **Gate:** the limit widens by 15 degrees when the validation median on the current range falls below 6.4 degrees
  (half the guessing level).
* **Budget:** 75 epochs, 750k images, recipe otherwise unchanged.

| run | images | tilt limit reached | final 32-sample median (on tilt <= 10) | acc@15 |
|---|---|---|---|---|
| gated curriculum | 750k | 10 degrees (never widened) | 12.69 | 0.584 |
| exact bottom view, same model (s_h 100), reference | 540k | (tilt 0) | 0.46 | |

![gated curriculum](figures/cosdir_chile3d_gated.png)

Against training images seen, the two curves are nearly identical up to about 300k images: the same first drop, at
the same place, to the guessing level. Then the exact bottom view breaks through and the near-bottom run (tilt <= 10)
stays at the guessing level for another 450k images.

**Reading.** Allowing small tilts (two extra pose dimensions, each within 10 degrees) seems to be enough to block the
breakthrough that exact bottom views allow. That fits the picture of the bottom-view mechanism:
* On exact bottom views the 7-lobed ring is centred on the optical axis and fixed attention windows ride along it.
* A small tilt moves and squashes the ring, so a fixed window no longer follows it.

The comparison is one run against one run. The exact bottom view does not always break through either: 2 of 4 runs
learned within 120 epochs. So this is suggestive, not conclusive. A stage 1 of exact bottom views (tilt 0) would test
whether learning the turn there carries over to small tilts. That is the version of the curriculum that has not been
run yet.

## A 7-gonal prism instead of the pyramid: still the guessing level

Question (requested 2026-11-27): is the failure specific to the pyramid, whose turn is visible mainly near the bottom
view? A 7-gonal prism shows its 7 rectangular sides and 7-gon ends from most directions. Same recipe as the 3D pyramid
runs (ImageNet ResNet-50, 14x14 map, 368 sphere points, start s_h 100, constant learning rate, 4,500 training and
1,000 test views uniform on SO(3), 180 epochs, 2xT4, seed 0); only the shape changes
(`notebooks/make_chile3d_prism.py`, renderer `probes/cosdir_interp/prism_pool.py`):
* **Shape:** a regular 7-gon cross-section with circumradius 1/sqrt 2, extruded to half-height 1/sqrt 2, rendered by the
  SYMSOL-CHILE renderer.
* **Symmetry:** the dihedral group D7, 14 equivalent poses (7 turns about the axis, each also combined with the
  half-turn that swaps the two ends). A model that knows the axis line but guesses the turn has the same median error
  as for the pyramid, 90/7 = 12.9 degrees.

![prism demo](figures/chile3d_prism7_demo.png)

| shape | symmetry | first drop (axis learned), epoch | final 32-sample median | acc@15 | acc@30 |
|---|---|---|---|---|---|
| pyramid, seeds 0 / 1 | C7 | 25 / 24 | 12.74 / 13.11 | 0.60 / 0.58 | |
| prism, seed 0 | D7 | 41 | 13.47 | 0.576 | 0.971 |

![prism vs pyramid](figures/cosdir_chile3d_prism7.png)

The prism follows the same two steps as the pyramid but slower: a plateau at about 35 degrees, then the first drop at
epoch 41 (pyramid: 24 to 25) to just above the guessing level, where it stays for the remaining 140 epochs (mean of the
last 20 epochs 13.5 degrees, against 12.8 to 12.9 for the pyramid). The extra plateau is plausibly the end-swap: the
model must also learn that the two ends are equivalent, which the pyramid does not ask for. acc@30 of 0.97 says
nearly every pose is within 30 degrees of a correct one, i.e. the axis is right almost everywhere.

**Reading.** Making the turn visible from most directions did not help. So the failure is not about where the turn
can be seen: even when 7 edges cross the image in nearly every view, the encoder does not turn them into the 7-fold
signal the attention needs. This points back at the encoder and the training signal rather than at the pyramid's
geometry, and makes the auxiliary (cos 7 theta, sin 7 theta) loss and the exact-bottom-view stage 1 the remaining
direct tests. One seed only.

## Bottom views first, then tilts up to 5 degrees: the turn is learned and carries over to small tilts

Question (requested 2026-11-29): the gated curriculum suggested that even small tilts block the breakthrough that exact
bottom views allow. What if the model first learns the turn on exact bottom views, and only then sees tilted views?
Runner `notebooks/make_chile3d_bottomfirst.py`, 2xT4, seed 0, recipe otherwise unchanged (ImageNet ResNet-50, 14x14
map, 368 sphere points, start s_h 100, constant learning rate):
* **Pool:** 4,500 exact bottom views (stage A: R = Rz(theta), identical to the earlier bottom-view runs) and 9,000 views
  with tilt uniform on [0, 5] degrees and random tilt direction and turn (stage B). Validation pool: 1,000 views of each.
* **Gate:** training draws only stage-A views until the validation median on bottom views falls below 3 degrees; from
  the next epoch on, only stage-B views, until the end.
* **Budget:** 66 epochs of 13,500 draws (890k images).

**Correction (2026-11-30).** The validation set was meant to switch to stage-B views together with training, but it
did not: under DDP the validation set is wrapped in a `Subset` (the per-GPU shard), and the gate only updated objects
that carry the curriculum attribute directly. Training switched to tilted views at epoch 18; validation stayed on
exact bottom views for the whole run, including the final evaluation. The numbers below are labelled accordingly. The
bug is fixed in all three gate runners (`make_chile3d_bottomfirst.py`, `make_chile3d_gated.py`,
`make_chile3d_widen.py`); it did not affect the gated run (its tilt limit never changed) or the widening curriculum
(validation there is uniform on SO(3) by design).

| what | epoch | images seen | validation median (views) |
|---|---|---|---|
| stage A, first drop (axis and ring learned) | 6 | 81k | 12.6 (bottom; guessing level) |
| stage A, breakthrough (gate passed) | 17 | 230k | 2.39 (bottom) |
| training on tilts 0-5 deg, end | 66 | 890k | 0.47-0.63 (bottom); final 32-sample evaluation 0.52, acc@15 1.00 (bottom) |
| held-out TILTED views, after 1 more epoch on tilts 0-9 deg (first epoch of the widening run) | 67 | 897k | 0.98 overall; 0.93 on tilt <= 5, 1.06 on tilt (5, 9] |

![bottom-first curriculum](figures/cosdir_chile3d_bottomfirst.png)

**Reading.**
* Stage A broke through after 230k images, a little earlier than the earlier exact-bottom run (about 300k). That run and
  this one are 2 successes, against 2 failures within 120 epochs among the earlier bottom-view runs.
* Training on tilts up to 5 degrees for 49 epochs kept the bottom views at about 0.5 degrees.
* On held-out tilted views (the widening run's validation pool, never trained on) the model scores about 1 degree for
  tilts up to 9 degrees, after one epoch that included tilts of 5 to 9 degrees. The gated curriculum, which trained from
  scratch on tilts up to 10 degrees, stayed at the guessing level for 750k images. So for small tilts the order
  matters: a turn learned on bottom views carries over; learning it from slightly tilted views from scratch did not
  happen in our budget.
* The median is the full rotation error (axis direction and turn), so where it is about 1 degree the tilt is resolved
  too.

**Follow-up (2026-11-30): 115 more epochs on tilts up to 13 degrees, scored on held-out tilts up to 9 degrees.** The first
widening run (kernel v3) carried the same validation bug: its gate widened once, from 9 to 13 degrees after epoch 67,
and then could never open again, because validation kept drawing tilts up to 9 degrees only. It therefore trained for
115 epochs (776k images) on tilts uniform in [0, 13] degrees and was scored every epoch on held-out views with tilt up to
9 degrees (`results/chile3d_pyr7_widen_v3_stuck.json`). Final 32-sample evaluation: median 0.45 degrees, acc@15 0.9995,
acc@30 1.00 (tilt <= 5: 0.43). Per-epoch medians, mean of the last 10 epochs: 0.76 (tilt <= 5) and 0.88 (tilt 5-9);
single epochs are noisy (0.4-2 degrees overall). So the turn holds on held-out tilts up to 9 degrees for the rest of
the run. Larger tilts were not scored. The run then crashed in the per-class table, which looks up shape names for
the class labels (here tilt bins); fixed for the corrected run.

Limits: one seed; the tilted-view number is a single epoch; the transfer to tilted views without any training on them
was not measured. Next: the corrected widening run (`notebooks/make_chile3d_widen.py`, next section), which widens the tilt limit by 4 degrees
whenever the newest 4-degree bin and the overall median are below 3 degrees, with per-bin medians every epoch.

## Widening the tilt from the bottom-first checkpoint: the turn is resolved up to 81 degrees

Question (requested 2026-11-29): starting from the bottom-first checkpoint, can the tilt be widened step by step, by
about 3 to 5 degrees at a time, and how far does it go? Track the median not only overall but per tilt bin.
Runner `notebooks/make_chile3d_widen.py`, 2xT4, seed 0, kernel `alexgvr1027/chile3d-pyr7-widen-s4-g3-e181-fix-t4x2`.
* **Start:** the bottom-first run's last checkpoint (model, optimizer, epoch counter 66), continued to epoch 181
  (115 more epochs).
* **Pools:** 36,000 training and 9,000 validation views with tilt uniform on [0, 180] degrees (tilt = angle between the
  pyramid's axis and the camera axis). Per epoch 6,750 training and 2,000 validation draws, uniform in tilt on
  [0, T], where T is the tilt limit.
* **Tilt bins:** bin 0 = tilt <= 5 degrees, bin k = (5 + 4(k - 1), 5 + 4k] degrees, so every widening adds one bin.
  Each validation view carries its bin as the evaluation label, and the per-class metrics give the median per bin.
* **Gate:** T starts at 9 degrees and grows by 4 degrees when the median of the newest bin and the overall median are
  both below 3 degrees (a quarter of the guessing level 12.9).

**Launch history.** Three earlier launches did not produce a valid run.
* v1 stopped at start-up: the attached bottom-first kernel output holds a copy of the code, so two code snapshots were
  found.
* v2 stopped when loading the checkpoint: the saved CPU RNG state is moved to the GPU by `map_location`.
* v3 trained but was stuck at 13 degrees by the DDP `Subset` bug described in the bottom-first section: the validation
  tilt limit never followed training. Its results are in the follow-up note above.

All three are fixed in the runner; the run reported here has every fix.

![tilt widening](figures/cosdir_chile3d_widen.png)

**Pace.** The limit grew at 18 epochs (67, 68, 69, 71, 74, 75, 77, 80, 83, 88, 92, 99, 113, 120, 132, 137, 156, 170), from 9 to 81 degrees.
Up to about 40 degrees it widened every 1 to 3 epochs; from 50 degrees on each step took 4 to 19 epochs. The
newest bin starts at 4 to 10 degrees after each widening and falls below the gate within those epochs. The older bins
did not erode. After the early widenings they kept falling (41-45 degrees: 2.35 at epoch 108, 1.20 at epoch 120), and
later they settled at 1.2 to 1.6 degrees in the per-epoch scores.

**Final evaluation** (32 samples per image, held-out views, tilt uniform on [0, 81] degrees): median
1.12 degrees, acc@15 0.999, acc@30 1.0.

| tilt bin (degrees) | median | acc@15 |
|---|---|---|
| <= 5 | 0.80 | 1.000 |
| 5-9 | 0.80 | 1.000 |
| 9-13 | 0.74 | 1.000 |
| 13-17 | 0.78 | 1.000 |
| 17-21 | 0.82 | 1.000 |
| 21-25 | 0.92 | 1.000 |
| 25-29 | 0.95 | 1.000 |
| 29-33 | 0.93 | 1.000 |
| 33-37 | 1.00 | 1.000 |
| 37-41 | 0.97 | 1.000 |
| 41-45 | 1.09 | 1.000 |
| 45-49 | 1.41 | 1.000 |
| 49-53 | 1.45 | 1.000 |
| 53-57 | 1.63 | 1.000 |
| 57-61 | 1.55 | 1.000 |
| 61-65 | 1.55 | 1.000 |
| 65-69 | 1.58 | 1.000 |
| 69-73 | 1.73 | 1.000 |
| 73-77 | 2.66 | 0.971 |
| 77-81 | 2.75 | 1.000 |

**Reading.**
* The turn of the 3D 7-gonal pyramid is resolved for tilts up to 81 degrees: every bin is below 3 degrees and acc@15 is
  1.00 everywhere except 73-77 degrees (0.97). The error rises smoothly with tilt, from 0.8 degrees near the bottom view
  to about 1.6 degrees at 50-73 degrees and 2.7 degrees at 73-81 degrees. Uniform-SO(3) training of the same model never
  left the guessing level (12.9 degrees) in any of the earlier attempts.
* My prediction before the run (a stall at 30-60 degrees, 90 or more unlikely) was too pessimistic. The run slowed
  where predicted, around 50 degrees, but did not stop: it ran out of epochs, not out of progress.
* Views with tilt above 81 degrees, side views and views from the apex side, were never trained on and are not scored.

Limits: one seed; one curriculum setting (step 4 degrees, gate 3 degrees); the bottom-first stage itself broke through
in 2 of 4 earlier bottom-view runs. Next: continue from this checkpoint to 180 degrees (at about 10 epochs per step,
roughly 25 more steps, about 20 h on 2xT4, needs approval), then score on uniform SO(3), the original SYMSOL-CHILE
test.

## Other shapes: pyr10, prism10, pyr13 (bottom-first and tilt widening in one run)

Question (requested 2026-12-01): does the recipe that resolved the pyr7 (bottom views first, then widening the tilt)
repeat on pyr10, pyr13 and prism10 (a 10-gonal prism, symmetry D10, 20 equivalent poses)? Runner
`notebooks/make_chile3d_bfwiden.py`, one run per shape, 2xT4, 240 epochs of 6,750 draws:
* **Stage A:** 4,500 exact bottom views, until the bottom-view median is below a third of the guessing level
  (3.0 degrees for n = 10, 2.3 for n = 13).
* **Stage W:** the widening of the pyr7 run, from 5 degrees in 4-degree steps (newest bin and overall median below the
  same gate), with per-bin medians every epoch; the stage and tilt limit are saved every epoch for the resume.
* **Recipes per shape** (the bottom-view settings that had learned that n before): pyr10 and prism10 14x14 map,
  start s_h 120; pyr13 28x28 map, start s_h 200.

**Seed 0, all three shapes:** stage A never broke through. The runs stayed at the guessing level for their whole first
session: pyr10 136 epochs (920k images), prism10 135 (910k), pyr13 87 (590k)
(`probes/cosdir_interp/results/chile3d_bfw_session1.json`). The checkpoints of that session were lost (see below), and
pyr13 was not restarted.

**Seed 1, pyr10 and prism10** (240 epochs, two sessions each):
* **pyr10:** stage A broke through at epoch 35 (bottom-view median 8.2 at epoch 32, then 6.8, 4.3, 2.1; 236k images),
  close to pyr7's 230k and far earlier than seed 0 (none in 920k) or the earlier bottom-view pyr10 run (790k). The
  widening then went past the side view to 101 degrees (pyr7 stopped at 81 in a shorter budget); it was held longest at
  85 degrees (36 epochs). Final 32-sample evaluation on held-out views with tilt uniform in [0, 101] degrees: median
  1.11 degrees, acc@15 0.9925, acc@30 1.0.
* **prism10:** stage A never broke through: at the guessing level (9.0) for all 240 epochs, 1.62M images. Final 32-sample evaluation on bottom views: median 9.56 degrees, acc@15 0.787, acc@30 0.948. With seed 0,
  two seeds and about 2.5M bottom-view images in total without a breakthrough.

| tilt bin (degrees) | pyr10 seed 1 final median | acc@15 |
|---|---|---|
| <= 5 | 0.52 | 0.990 |
| 13-17 | 0.64 | 0.984 |
| 25-29 | 0.71 | 1.000 |
| 37-41 | 0.78 | 0.988 |
| 49-53 | 0.98 | 1.000 |
| 61-65 | 1.28 | 1.000 |
| 73-77 | 1.92 | 1.000 |
| 81-85 | 2.51 | 0.974 |
| 85-89 | 2.62 | 1.000 |
| 89-93 | 2.65 | 0.989 |
| 93-97 | 3.00 | 0.978 |
| 97-101 | 3.21 | 0.973 |

![other shapes](figures/cosdir_chile3d_bfw_shapes.png)

**Reading.**
* For pyr10 the whole recipe repeats: once the bottom view is learned, widening carries the turn to at least 101 degrees
  of tilt, with the error rising smoothly from 0.5 degrees near the bottom to about 3 degrees at 93-101 degrees.
* Whether stage A breaks through is still the bottleneck, and it looks like seed luck: identical settings gave a
  breakthrough at 236k images (seed 1) and none in 920k (seed 0). This matches the earlier bottom-view runs (7-gon 2 of
  4, 13-gon 2 of 3).
* prism10 failed with both seeds. Its bottom view is the same 10-gon silhouette as pyr10's, so the difference is not
  the image of the bottom view itself; the prism's symmetry D10 (the end-swapping half-turn) is one candidate, not tested.

**Infrastructure fixes** (all in `make_chile3d_bfwiden.py`):
* **Watchdog exit:** under DDP the watchdog's SIGTERM also reaches the DataLoader workers, the trainer exits with 1, and
  Kaggle discards the failed kernel's output, checkpoint included; this lost the seed-0 checkpoints. Now any exit after
  the watchdog has fired counts as resumable.
* **Code snapshot:** an attached own kernel output mounts at `/kaggle/input/<slug>/` and holds a code copy; the snapshot
  is now taken only from the snapshot dataset.

Limits: one successful seed (pyr10); prism10 and pyr13 have no breakthrough to widen from. A direct turn target (an
auxiliary loss on (cos n theta, sin n theta)) would remove the dependence on a lucky stage-A breakthrough; not tested.

## Why identical runs break through at different times, or never

Same settings, different outcomes so far: the 13-gon at 28x28 broke through at epochs 84 (seed 1) and 185 (seed 0)
and not in 240 epochs (seed 2); pyr10 bottom-first at epoch 34 (seed 1) and not in 136 (seed 0); the 7-gon in 2 of 4
runs, one of the failures identical to a success up to GPU nondeterminism. This section uses only existing logs and
saved snapshots (no GPU time). Script `probes/cosdir_interp/plot_seed_spread.py`, data `results/seed_spread.json`.

![seed spread](figures/cosdir_seed_spread.png)

**1. The loss gives no warning, and there is no overfitting.** On every plateau, broken-through or not, train and
validation loss sit at the same level (2.31 to 2.37 for the n-gons, 3.25 to 3.33 for prism10) and differ by less than
0.07 at every epoch checked. So the runs that stall are not memorising the 4,500 training views instead of learning
the turn; memorisation is ruled out as the competitor.

**2. The breakthrough itself is the same short event whenever it happens** (panel b). From the last epoch above
0.95 x guessing level to the first below 0.5 x takes 5, 8, 3, 6 epochs (13-gon seeds 0 and 1, pyr10 seed 1, 7-gon),
whether it starts at epoch 31 or 180. So the whole seed spread is in the waiting time before it.

**3. The waiting time is not idle: a hidden amplitude grows slowly through it** (panel c). Define, from the
`diag2.py` ring analysis of the sphere-token features (368 tokens on 15 rings of constant polar angle):
* `share`: the fraction of a ring's token-feature variance at azimuthal frequency `n` (the `n`-lobed pattern);
* `coherence`: how well the phase of that component follows `n theta` across images (`theta` = the turn); 1 = locked,
  about 0.05 = random phase for 1,000 test images;
* `u` = mean over the rings that can hold `n` lobes (more than `2n` tokens) of `coherence x sqrt(share)`: the
  turn-carrying amplitude, relative to the ring's total variation.

In the 10-gon run with snapshots every 30 epochs (14x14 map, start s_h 120; breaks through at epoch 178), `u` grows
0.010, 0.018, 0.049, 0.083, 0.169 at epochs 10, 30, 90, 120, 150, while the median stays at 9.0 degrees and the
attention pass `a_10` stays at 0.31 to 0.36; then 0.72 at epoch 180. That is close to exponential at a rate
`lambda` = ln(0.169/0.018)/120 = 0.019 per epoch (`lambda`: the growth rate of `u`, per epoch), speeding up at the
end. The 13-gon seed 1 run (breaks through at about 80) has `u` = 0.046 at epoch 60 and 0.29 at 75 (`lambda` = 0.12).
In both runs the median starts to fall when `u` reaches about 0.2 to 0.3, i.e. when the `n`-lobed component is
5 to 10 % of the ring's variance and almost fully phase-locked.

**4. Runs that stall have no such amplitude.** At epoch 180, the 13-gon 14x14 run (s_h 200) has `u` = 0.002 and the
10-gon run with spread s_h has 0.009, at or below the random-phase floor. The 7-gon run with free s_h 30 decays from
0.034 to 0.024 between epochs 15 and 60. The two 7-gon runs with s_h 60 first lose amplitude (0.05 at epoch 10 to 0.03
at 60) and then grow again (0.09 and 0.17 at 120). They were stopped at 120 epochs; by points 2 and 3, the frozen-s_h
run was probably within a few tens of epochs of its breakthrough. Not verified.

**Reading.** The time to break through is roughly `T_entry + ln(u_star / u_0) / lambda`, with `T_entry` the epoch
where the slow growth starts, `u_0` the amplitude then, and `u_star` about 0.2 the amplitude where the fall begins.
Because `lambda` is small (about 0.02 per epoch in the 10-gon run), the time is very sensitive to both: a factor 5 in
`u_0` alone is ln 5 / 0.02 = 80 epochs, and a `lambda` that is slightly negative in one run means "never" (point 4).
`lambda` is a net rate: whatever amplifies the coherent component minus whatever erodes it; that net rate differs
between runs with identical settings. This is the difference from the toy model of the previous section, where the
growth rate is fixed by `a_n` and the seeds agree within 10 %. Because GPU nondeterminism alone flipped a 7-gon
outcome, the variable is the run, not the seed: after a few epochs two runs with the same seed are effectively
independent draws.

What erodes the component is not known. AdamW's weight decay is too weak to matter: with the default 0.01 and a
learning rate of about 1.4e-4 it removes about 5e-5 of a weight per epoch, 400 times less than `lambda`. The early
loss of amplitude (epochs 10 to 60, while the model is still settling on the guessing level) points to competition
with what the shared features learn first; not tested.

**What this changes in practice.**
* `u` is measurable from a checkpoint on CPU in about a minute (`diag2.py`) and moves long before the median does.
  Logging it every 10 epochs would show at epoch 30 to 60 whether a run is growing (`u` rising), and with the rate
  `lambda` from two points, roughly when it will break through. Runs whose `u` falls can be stopped early.
* Seed screening: start several runs, keep the ones with growing `u`, stop the rest. Cheaper than running every
  seed for 240 epochs.
* A direct push on `u`: an auxiliary loss on the frequency-`n` component of the ring features against
  (cos n theta, sin n theta) supplies the amplification that, today, only some runs find. It removes the lottery if
  the reading above is right.

Limits: only two broken-through runs and five stalled ones have snapshots, from four different settings, so `u_0`
and `lambda` cannot be compared at equal settings; the claim that `lambda` differs between identical runs rests on
the outcomes, not on measured rates. The relation `T ~ ln(u_star / u_0) / lambda` is a description that fits these
points, not a tested model. No GPU time was used.

## Do the attention windows differ between runs that break through and runs that do not?

Question: is the difference between a breakthrough and a stall in where the pose token's attention windows sit on the
sphere and how wide they are, or in the image features they read? Seventeen saved checkpoints, CPU only:
* the same 10-gon run (14x14 map, start s_h 120) at epochs 10, 30, 90, 120, 150 (before its breakthrough at about
  178), 180 and 240 (after);
* the 13-gon seed-1 run at 28x28 at epochs 60, 75 (before), 90 and 145 (after);
* stalled checkpoints: the 13-gon at 14x14 and the 10-gon with spread s_h, both at epoch 180, and three 7-gon runs at
  epoch 120 (s_h 60 learned, s_h 60 frozen, s_h 30);
* a 7-gon run with s_h 60 that broke through.

Scripts: `probes/cosdir_interp/window_coverage.py` (per checkpoint) and `plot_window_coverage.py`; data in
`results/window_coverage.json`.

Definitions:
* **Window:** for each of the 32 heads (4 blocks x 8 heads), the angular attention of the pose token over the image
  tokens, softmax(s_h cos(angle between the query direction and the token direction)). This is a von Mises-Fisher
  kernel with concentration exactly s_h.
* **Window centre:** the mean direction of the window's weights at the true pose (t = 0.9), median over 40 test
  images, expressed in the body frame.
* **a_n = i_n(s_h) / i_0(s_h):** the share of an n-lobed signal that survives the window, where i_n is the modified
  spherical Bessel function.
* **Lobe band:** the rings (constant polar angle) where the token features carry the turn-coherent n-lobed pattern.
  For each ring, A_r = sqrt(sum over channels c of |mean over the ring of c_pc exp(-i n psi_p)|^2), where:
  * c_pc = mean over images i of f_ipc exp(i n theta_i) is the coherent part of channel c at token p;
  * f_ipc is that channel's value at token p in image i;
  * psi_p is the token's azimuth and theta_i the image's turn.

  A_r is scaled to its maximum over rings. The band is the set of rings with A_r above half that maximum.

![n-lobe patterns](figures/cosdir_nlobe_patterns.png)

![window placement](figures/cosdir_window_placement.png)

**1. The window directions are the same in every run, and they do not move during training.**
* All 32 centres lie on one arc, the body's y-z half-plane (circles in the first figure). This is by construction:
  the pose token gives the GATr only the vectors R e2 and R e3 (`pose_tokens=frame_pin`), and an equivariant layer
  can form a query direction only as a combination of them.
* Along that arc, every checkpoint has the same three groups:
  * 19 to 23 centres near the rim (polar angle 65 to 85 degrees);
  * 3 to 7 near the pole (below 25 degrees, inside the rings that cannot hold n lobes);
  * 0 to 6 in the lobe band.
* The 10-gon run's centres at epoch 10 are almost the same as at epoch 240. The breakthrough does not move a single
  window onto the lobes.

**2. The window widths are the same in successes and stalls when s_h is adequate.**
* In every n = 10 or 13 run started at s_h 120 or 200, a_n is 0.5 to 0.65 per head, before and after the
  breakthrough and in stalled runs.
* Only two settings differ: spread s_h (a_n 0.14 to 0.78 across heads) and s_h 30 for the 7-gon (0.38). Both
  stalled, which matches the earlier finding that sharp enough windows are necessary.
* Above that threshold, width does not separate the outcomes.

**3. What differs is the image features.** The first figure shows the n-lobed turn pattern itself. Each disc is the
hemisphere seen from the optical axis (rim = 90 degrees), drawn in the body frame at turn 0. The colour is
2 Re(c_p) for the channel whose coherent part winds n times around the rings most strongly.
* In the 10-gon run, the pattern is irregular at epochs 10 to 150. It becomes clean, alternating 10 lobes on the
  ring at 40 to 55 degrees by epoch 180, which is the breakthrough.
* The 13-gon seed-1 run grows 13 lobes just outside the innermost ring that can hold them, between epochs 75 and 90.
* The stalled 13-gon at 14x14 and the 10-gon with spread s_h show no n-lobed structure, only a blob near the inner
  rings.
* The stalled 7-gon runs show mainly the 14x14 grid's four-fold cross; the frozen-s_h one has lobes on one side only.

So the windows are a fixed sampling grid set early by the architecture and s_h. A run breaks through when the
features grow an n-lobed pattern under them. This is the amplitude u of the previous section, now drawn.

Limits: window centres are taken from the angular term only. The full attention adds a scalar and a distance term,
which can shift weight between rings. The lobe band uses a relative threshold (half the maximum), so for stalled runs,
whose A_r is near the noise floor, the band marks noise. The checkpoints come from four settings, so successes and
stalls are compared at equal settings only within the 10-gon and 13-gon runs over time.

## Conclusion

* **Square and pentagon**: a training-schedule failure. Learning proceeds in steps separated by plateaus. The
  first (the pose is a turn about the optical axis, which does not depend on the image) takes 14 to 18 epochs. The
  second plateau, at the guessed-turn level, takes hundreds to thousands of further steps at the full rate (about
  700 for the square with the encoder frozen, about 1,900 for the pentagon end to end), and the 40-epoch cosine
  schedule has lowered the rate to 60 % when that plateau starts and to 19 % by epoch 30.
* **7-gon**: learnable (0.40 degrees in the final evaluation) once the feature map is 14x14 AND the attention starts
  sharper (start temperature 60 or 100), but not reliably: two of four such runs broke through within 120 epochs (at
  epochs 61 to 72), two did not, including a run identical to a successful one up to GPU nondeterminism. Either change
  alone left it at the guessed-turn level in every run: 7x7 map with temperature 60, or 14x14 map with temperature 30.
  The learned s_h does not jump at the breakthrough. Open: whether it also needs the denser sphere grid (every 14x14
  run used 368 points).
* **10-gon and 13-gon**: not learned with the setup that learns the 7-gon; both stay at the guessed-turn level.
* **Image2Sphere with L = 6** stays at 6 to 7 degrees on the 7-gon under every change tried (constant rate, 120
  epochs, 14x14 map, denser projection): a limit of the model, as its band limit predicts.
* The difference between the square and the others in how the turn is laid out on the sphere (table above) is
  real for the 40-epoch checkpoints, but it is not an obstacle to learning: it probably describes a model that has
  not started the second step, not one that cannot take it.

## Limits

* Field-only training (plus the projection in two rows) with the ResNet frozen and a fresh optimiser, batch 64.
  The original runs train the ResNet too, with batch 512 (8 samples per image). A trainable ResNet might learn to
  produce the `n`-lobed pattern for the pentagon and 7-gon; that was not run, and 9 to 11 passes is a short budget.
* The pentagon and 7-gon diagnostics stopped before their velocity part; the ring and read-out numbers are complete.
* Why the first, image-independent step takes 17 epochs was not investigated. It costs half the budget in every
  run and looks like the cheaper thing to fix.
* A run with nearest coupling (each noise sample flows to its nearest equivalent pose) was started from the same
  checkpoint and had not left the plateau after 3 passes; it is not conclusive.

## Next experiments (GPU, need approval)

1. The square bottom-view run with a constant learning rate or 120 epochs, end to end. Expected: the turn resolves
   soon after the first drop.
2. The pentagon and 7-gon the same way, to see whether a trainable ResNet finds the `n`-lobed pattern by itself.
   If not: a denser sphere grid and feature map without four-fold structure (HEALPix nside 8; a 14x14 map).
3. Find out why the ring of possible poses takes 17 epochs (for instance: start from a checkpoint trained on
   another `n`; the first step should transfer).
