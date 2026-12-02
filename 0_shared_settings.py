"""
0_shared_settings.py  --  the few constants and helpers that more than one file needs
======================================================================================

Read this file first.  Every other file imports these names instead of defining its own copy,
so a number is written down in exactly one place.

    SIZE_LAW     the size laws s(N) of the four channels (sqrt(N-1), sqrt(ln(1+(N-2)/c)) and sqrt(N-2), (N-1)/sqrt(N+1)); u_sqrt, u_loss, u_spread implement them
    SQRT2        sqrt(2), the saturation value of the error E_rms (two unrelated unit vectors are sqrt(2) apart)
    E_CUT        points with a simulated E_rms above this value are "on the plateau" (E_rms -> sqrt(2));
                 fit metrics are also reported without them, and the validation excludes them from its metrics
    fmt(v)       number -> short text for labels,              0.5 -> '0.5'
    tag(v)       number -> text that is safe in file names,    0.5 -> '0p5'
    set_paper_style()   matplotlib look of the manuscript figures (serif fonts, inward ticks)
    label_panel(ax, letter)   bold panel letter "(a)" inside an axes
"""
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

SQRT2 = np.sqrt(2.0)
E_CUT = 1.2
HERE = Path(__file__).resolve().parent
MARKERS = ["o", "^", "s", "D", "v", "<", ">", "P", "X", "*", "h"]    # one marker per curve, in this order


# --- error <-> infidelity index:  E = sqrt(2) sqrt(1 - exp(-I)),  I = -ln(1 - E^2/2) ----------------------------------
def E_of_I(I):
    """E_rms from the index I_ph."""
    return SQRT2 * np.sqrt(1.0 - np.exp(-I))


def I_of_E(E):
    """I_ph from E (clipped: the argument of the log is kept in [1e-12, 1], because noise can push E slightly above sqrt(2))."""
    return -np.log(np.clip(1.0 - np.asarray(E, float) ** 2 / 2.0, 1e-12, 1.0))


def I_of_E2(E2):
    """I_ph from the mean squared error E2 (NaN where E2 >= 2)."""
    E2 = np.asarray(E2, dtype=float)
    return np.where(E2 < 2.0, -np.log(np.clip(1.0 - E2 / 2.0, 1e-300, None)), np.nan)


# --- scaling laws of the fitted surrogate (size laws v3) --------------------------------------------------------------
# E = sqrt2 * sqrt(1 - exp(-I)),  I = u_phi^2 + u_S^2 + u_L^2 + u_sigma^2   (every u is linear/quadratic in its own error level x)
SIZE_LAW = "v3: sqrt(N-1) | sqrt(ln(1+(N-2)/c)), sqrt(N-2) | (N-1)/sqrt(N+1)"     # tag stored in every fit_results_*.json; the validation scripts refuse other tags


def u_sqrt(x, N, a):
    """u of the phase and splitting channels:  u = a sqrt(N - 1) x / sqrt(2)   (first-order theory: a = 1 for phase, a = sqrt(2) for splitting)."""
    return a * np.sqrt(np.asarray(N, dtype=float) - 1.0) * x / SQRT2


def u_spread(x, N, a):
    """u of the loss-spread channel:  u = a (N - 1) / sqrt(N + 1) x / sqrt(2)   (first-order theory: a = ln(10)/20 per dB)."""
    N = np.asarray(N, dtype=float)
    return a * (N - 1.0) / np.sqrt(N + 1.0) * x / SQRT2


def u_loss(x, N, a, c, b):
    """u of the mean-loss channel:  u = (s(N) x + gamma(N) x^2) / sqrt(2),  s = a sqrt(ln(1 + n / c)),  gamma = b sqrt(n),  n = N - 2.
    EMPIRICAL law (no analytic derivation; chosen among 55 tested candidates, see the appendix of the report).
    n = 0 at N = 2: a single MZI has equal loss in its two arms, the normalisation removes it, so mean loss gives no error there (exactly)."""
    n = np.maximum(np.asarray(N, dtype=float) - 2.0, 0.0)
    return (a * np.sqrt(np.log1p(n / c)) * x + b * np.sqrt(n) * x ** 2) / SQRT2


# --- bookkeeping shared by the sweep, validation and fidelity scripts ----------------------------------------------------
def fingerprint(obj):
    """Short fingerprint of a JSON-able settings object: a checkpoint / cache file is only reused if it carries the same one."""
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def check_law(fit, path):
    """Stop if a fit-result JSON was made with another size law than the one in this file (that silently changes every prediction)."""
    tag = fit.get("size_law")
    if tag != SIZE_LAW:
        raise SystemExit(f"{path}\nwas fitted with size law {tag!r}, but 0_shared_settings.py has {SIZE_LAW!r}: re-run the fit script of this channel (3a-3d)")


def find_dir(name):
    """A result folder of a previous step (they all live next to the scripts)."""
    if not (HERE / name).is_dir():
        raise SystemExit(f"folder '{name}' not found in {HERE}: run the previous steps (2a-2d, 3a-3d) first")
    return HERE / name


def need(path):
    """The path, or stop with a clear message if the file does not exist."""
    if not path.exists():
        raise SystemExit(f"missing file: {path}\n(run the sweep / fit scripts first)")
    return path


def fmt(v):
    """Number -> short text for labels, e.g. 0.5 -> '0.5'."""
    return f"{v:g}"


def tag(v):
    """Number -> text usable in file names, e.g. 0.5 -> '0p5'."""
    return f"{v:g}".replace(".", "p")


# matplotlib settings common to every figure of the pipeline: serif fonts, ticks pointing inwards on all four sides
STYLE_BASE = {"font.family": "serif", "mathtext.fontset": "stix",
              "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True}


def set_paper_style():
    """Look of the manuscript figures: serif fonts, ticks pointing inwards on all four sides, legends without frame."""
    matplotlib.rcParams.update({**STYLE_BASE, "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                                "font.size": 8, "axes.linewidth": 0.7, "legend.frameon": False})


def label_panel(ax, letter, x=0.03, ha="left"):
    """Write the panel letter, e.g. (a), in bold into the top corner of the axes (x = 0.03 left, x = 0.97 with ha = 'right')."""
    ax.text(x, 0.95, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top", ha=ha)
