"""
OUTPUT ERROR OF A CLEMENTS UNITARY MESH vs. SPLITTING-RATIO ERROR sigma_S
=========================================================================

Output error E of a Haar-random unitary Clements mesh vs. splitting-ratio error sigma_S
(eta ~ TruncNorm(1/2, sigma_S^2; 0, 1) per coupler). Only splitting errors are active.

This file is only the PARAMETER BLOCK; the engine (inputs, sweeps, checkpoints, CSV, figures,
validation) lives in 2_common_sweep_engine.py.  One run sweeps BOTH the small and the large range
(50 points each) and writes the figure (PDF), CSV and npz for both.

    python 2b_splitting_ratio_error_sweep.py            # full experiment
    python 2b_splitting_ratio_error_sweep.py --quick    # tiny smoke test (a minute or so), results in a *_quick folder

Requires: numpy, scipy, matplotlib, numba; 1_mzi_mesh.py and 2_common_sweep_engine.py in the same folder
Long runs are checkpointed per curve: re-running the same command resumes where it stopped.
"""

import importlib
sweep_engine = importlib.import_module("2_common_sweep_engine")

CHANNEL = "sigma_S"
N_VALUES = [2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 51, 64, 81, 102, 128, 161, 203, 256]   # 21 sizes: 3 per octave from 2 to 256, powers of 2 exact
N_MATRICES = 25                    # Haar-random unitaries per N (decomposed once, reused for every curve)
CHIPS_PER_MATRIX = 30              # hardware realizations per unitary per sweep point
INPUT_TYPES = ["dense_complex", "dense_real", "binary_pm1", "phase_only", "sparse_10pct", "single_port", "gaussian_beam"]
INPUTS_PER_TYPE = 10               # random draws per input type and unitary; chip c uses draw (c mod 10) of every type
N_POINTS = 50                      # points per range

# --- sweep ranges: the "small" range (near literature-typical values; used for the fits) and the "large" stress range
RANGES = {
    "small": dict(x_max=0.10),     # std of the splitting ratio eta (ideal eta = 0.5)
    "large": dict(x_max=0.50),     # NB: above ~0.3 the truncation to [0, 1] makes the effective std saturate near 0.27-0.29
}

# --- slope marker / saturation estimate ---
SLOPE_FIT_INDICES = (1, 2)         # first two nonzero points (index 0 is x = 0)

SEED = 12345
RUN_VALIDATION = True
RESUME = True                      # reuse per-curve checkpoints if the settings are unchanged
SAVE_PER_CHIP = True               # also store every chip's E in the .npz
SHOW_PLOT = False                  # True: open all figures at the end (many windows)

FIG_SIZE = (16, 9)                 # 16:9
MARKERS = ["o", "^", "s", "D", "v", "<", ">", "P", "X", "*", "h"]
MARKER_SIZE = 5.0
LINE_WIDTH = 1.4
OUTPUT_DIR = "results_splitting_ratio_error"


def main():
    """Collect the UPPER-CASE settings above into one dictionary and run the sweep."""
    sweep_engine.main_entry({k: v for k, v in globals().items() if k.isupper()})


if __name__ == "__main__":
    main()
