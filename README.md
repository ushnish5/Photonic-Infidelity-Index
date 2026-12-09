# Photonic Infidelity Index

The Photonic Infidelity Index $I_{\mathrm{ph}}$ estimates the output-field error and the matrix fidelity of an imperfect Clements MZI mesh from component statistics alone. It is zero for a perfect mesh, and the contributions of independent error channels add.

## The index

$$
I_{\mathrm{ph}} = I_\theta + I_S + I_L + I_\sigma
$$

with one term per error channel:

$$
I_\theta = \frac{a_\theta^{2}(N-1)\sigma_\theta^{2}}{2}
$$

$$
I_S = \frac{a_S^{2}(N-1)\sigma_S^{2}}{2}
$$

$$
I_L = \frac{1}{2}\left[ a_L \sqrt{\ln\left(1+\frac{N-2}{c_L}\right)}\mu_L + b_L \sqrt{N-2}\mu_L^{2} \right]^{2}
$$

$$
I_\sigma = \frac{a_\sigma^{2}(N-1)^{2}\sigma_{\mathrm{eff}}^{2}}{2(N+1)}
$$

### Inputs

| Symbol | Meaning | Unit |
|---|---|---|
| $N$ | mesh size (number of modes) | – |
| $\sigma_\theta$ | std. dev. of the phase-shifter errors | rad |
| $\sigma_S$ | std. dev. of the coupler splitting ratio $\eta$ (absolute, $\eta_0 = 1/2$) | – |
| $\mu_L$ | mean per-arm loss | dB |
| $\sigma_{\mathrm{eff}}$ | realized std. dev. of the per-arm loss | dB |

### Fitted parameters

| Parameter | Value | Theory |
|---|---|---|
| $a_\theta$ | $0.9931$ | $1$ |
| $a_S$ | $1.4293$ | $\sqrt{2}$ |
| $a_L$ | $0.1245~\mathrm{dB}^{-1}$ | – (empirical) |
| $c_L$ | $10.51$ | – (empirical) |
| $b_L$ | $0.00596~\mathrm{dB}^{-2}$ | – (empirical) |
| $a_\sigma$ | $0.1140~\mathrm{dB}^{-1}$ | $\ln 10 / 20 \approx 0.1151$ |

The mean-loss law ($a_L$, $c_L$, $b_L$) is an empirical interpolation without a derivation. The phase, splitting-ratio and loss-spread terms follow first-order theory to 1–3 %.

## Normalized output-field error

$$
E_{\mathrm{rms}} = \sqrt{2}\sqrt{1 - e^{-I_{\mathrm{ph}}}}
\qquad\Longleftrightarrow\qquad
I_{\mathrm{ph}} = -\ln\left(1 - \tfrac{1}{2}E_{\mathrm{rms}}^{2}\right)
$$

$E_{\mathrm{rms}}$ is the root-mean-square distance between the normalized output of the real mesh and the ideal output, averaged over input fields, chips and Haar-random targets. It saturates at $\sqrt{2}$.

## Matrix fidelity

$$
F_{\mathrm{matrix}} \simeq \frac{1}{N^{2}} + \left(1 - \frac{1}{N^{2}}\right) e^{-2 I_{\mathrm{ph}}},
\qquad
F_{\mathrm{matrix}} = \frac{\left|\mathrm{Tr}(U^{\dagger}V)\right|^{2}}{N\mathrm{Tr}(V^{\dagger}V)}
$$

For unitary errors (phase and splitting) and isotropic inputs, $\langle F_{\mathrm{matrix}}\rangle \ge e^{-2I_{\mathrm{ph}}}$ holds exactly. The floor-aware formula is an interpolation. It is accurate at moderate errors, and it degrades at large errors when $I_{\mathrm{ph}}$ comes from the fitted formula instead of from simulation.

## Validity

$$
2 \le N \le 256,\quad 0 \le \sigma_\theta \le 0.25~\mathrm{rad},\quad 0 \le \sigma_S \le 0.1,\quad 0 \le \mu_L \le 1~\mathrm{dB},
$$

$$
0 \le \sigma_{\mathrm{eff}} \le \min\left(0.95\frac{\mu_L}{\sqrt{3}},~0.263~\mathrm{dB}\right),\qquad E_{\mathrm{rms}} < 1.2 .
$$

Independent errors, uncorrected Clements meshes and Haar-random targets only. All results come from simulation and have not been compared with measurements of fabricated devices.

---

# What Is in This Repository?

## The Idea in One Paragraph

We build a photonic Clements mesh that is supposed to do a matrix multiplication.

Real chips are not perfect: phases are a bit off, the beam splitters are not exactly 50/50, there is some light loss, and the loss differs from arm to arm. This code simulates thousands of imperfect chips, measures how wrong the output gets, fits the formula above to that (three physical mechanisms, four error channels: phase, splitting ratio, mean loss and loss spread), checks that the formula still works when all the errors act together, and finally checks how the matrix fidelity follows from the index.

The files are numbered in the order you read them and the order you run them. Every file also starts with its own short explanation, so you can open any of them and read the top.

---

## The Files

### `0_shared_settings.py`

The few numbers and tiny helpers that several files need (reference size 100, the square root of 2, the 1.2 cut-off for "error has saturated", number-to-text helpers, and the plot style).

Nothing runs here. Everything else imports from it.

### `1_mzi_mesh.py`

The physics. Makes a random unitary matrix, turns it into the mesh of interferometers, adds the hardware errors (phase, splitting ratio, and per-arm loss with its mean and spread), sends light through many noisy copies of the chip, and measures the error.

The speed-critical loops here are compiled with numba (marked "implemented by Claude" on the same line).

Nothing runs here by itself.

### `2_common_sweep_engine.py`

The machinery behind the four sweeps: makes the test inputs, loops over chip sizes and error values, averages everything, saves the tables and the plot, and runs a few self-tests first.

You never run this directly. The four 2x files use it.

### `2a_phase_error_sweep.py`

Sweep 1: how bad does the output get when the phase shifters are inaccurate?

### `2b_splitting_ratio_error_sweep.py`

Sweep 2: how bad when the beam splitters are not exactly 50/50?

### `2c_mean_loss_sweep.py`

Sweep 3: how bad when the arms lose some light (same loss in every arm, no spread)?

### `2d_loss_spread_sweep.py`

Sweep 4: how bad when the loss is different from arm to arm (the spread of the loss)?

Two panels: panel A varies the chip size, panel B varies the average loss.

Each sweep has a "small" range (used for the fits) and a "large" range (only to see what happens further out).

### `3_common_fit_engine.py`

The machinery behind the fits: the formula, the fitting, the error bars (bootstrap), quality numbers, and the fit plots. Also used by 3d. You never run this directly.

### `3a_phase_error_fit.py`, `3b_splitting_ratio_error_fit.py`, `3c_mean_loss_fit.py`

Fit the formula to sweep 1, 2 and 3. Each is only a few lines because the real work is in `3_common_fit_engine.py`. The fit uses the small range; the same numbers are then shown on the large range without refitting.

- `3a` fits the phase sensitivity $s_\theta(N)=a_\theta\sqrt{N-1}$.
- `3b` fits the splitting sensitivity $s_S(N)=a_S\sqrt{N-1}$.
- `3c` fits the mean-loss law. This law is empirical and has no analytic derivation.

Run 3c before 3d (3d needs its result).

### `3d_loss_spread_fit.py`

Fit for the loss-spread channel (sweep 4). It reuses the mean-loss fit and only fits the extra part caused by the spread, $s_\sigma(N)=a_\sigma(N-1)/\sqrt{N+1}$. It also runs a few robustness checks (drop one curve and refit, etc.).

Six parameters are fitted in total: $a_\theta$, $a_S$, $a_L$, $c_L$, $b_L$ and $a_\sigma$.

### `4_total_error_validation.py`

The "does it all add up" test. Turns on all four channels at the same time, simulates it, and compares with what the four separate fits predict when added together.

Done once for chip sizes we fitted on, and once for in-between (held-out) sizes we did not. The validation uses random seeds that were never used in the fits.

Makes the agreement figure (simulated vs predicted, with residuals).

### `4a_low_error_validation.py`

The "does it also hold at small errors" test. File 4 picks the component errors first, so very few of its points have a small total error. Here it runs backwards: choose a target error between 0.025 and 0.1, split it over the four channels, invert the formula to get the component errors, simulate them, and compare with the formula (no refitting).

Also checks the interaction between the channels (one channel at a time) and the largest mesh size that stays below a target error. Uses a seed that was never used before. Can be run with `--selftest` or `--dry-run` (no simulation).

### `5_fidelity_validation.py`

The matrix-fidelity study. Test 1: does fidelity follow the index no matter which mix of errors you use? Test 2: does the formula with the $1/N^2$ floor hold for different chip sizes?

Makes the two fidelity figures. Can also be run with `--selftest` for a quick sanity check. Like file 4, it uses seeds that were never used in the fits.

### `6_unit_checks.py`

Quick known-answer tests of the small building blocks. Takes a few seconds, independent of everything else. Prints PASS or FAIL for each check.

### `requirements.txt`

The Python packages needed.

---

## How to Run It

### Quick Test

About a minute in total, tiny simulations, results go into folders ending in `_quick`:

```bash
python 2a_phase_error_sweep.py --quick
python 3a_phase_error_fit.py --quick

python 2b_splitting_ratio_error_sweep.py --quick
python 3b_splitting_ratio_error_fit.py --quick

python 2c_mean_loss_sweep.py --quick
python 3c_mean_loss_fit.py --quick

python 2d_loss_spread_sweep.py --quick
python 3d_loss_spread_fit.py --quick

python 4_total_error_validation.py --quick
python 5_fidelity_validation.py --quick
```

### Real Run

The same commands without `--quick`. It takes many hours, but it can be stopped and restarted; it picks up where it left off.

**Order matters:** each 2x before its 3x, 3c before 3d, and 4 and 5 last (they read the fit results).

---

## What You Get Out

Result folders appear next to the scripts:

- `results_phase_error`
- `results_splitting_ratio_error`
- `results_mean_loss`
- `results_loss_spread`
- `results_total_error_validation`
- `results_fidelity_vs_pii`

Inside: tables (csv), arrays (npz), fit results and summaries (json), and the figures as PDF.

The figures are:

- For each sweep: the pooled (all input types) error curves for the small and large range, and the fit on the small range with the same parameters on the large range.
- For the loss spread: the same, separately for panel A and panel B.
- `total_error_validation.pdf`
- `F_vs_PII_N<size>.pdf` and `F_vs_N_floor.pdf`

---

## AI Assistance

Parts of this code and the accompanying manuscript were written or reorganized with AI assistance (Claude, Anthropic):

- The numba-compiled kernels in `1_mzi_mesh.py`; each is marked "implemented by Claude" on the same line.
- The organization of the scripts (section headings and comments).
- The plotting and figure styling.
- The first-order derivations of the size laws in the manuscript appendix, which were checked numerically against the simulations.
- Editing and restructuring the text of the manuscript.

The model, the simulation design and the choice of tests are the author's own, and the author takes full responsibility for the results. The decomposition and propagation code was checked against the PhaseShift library.

---

## Requirements

```text
numpy==2.4.4
scipy==1.17.1
numba==0.68.1
llvmlite==0.50.0
matplotlib==3.10.8
pandas==3.0.2
```
