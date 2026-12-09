"""
4a_low_error_validation.py  --  does the UNCHANGED combined formula hold where the design tables use it (E_rms 0.025 ... 0.1)?
=====================================================================================================================

Script 4 sampled the component errors first and looked at the resulting E_rms afterwards, so only 62 of its 1314 retained
tested-size points (and 1 of 981 held-out points) fall below E_rms = 0.05.  Here the sampling runs BACKWARDS:

    1. choose a target error eps                      I_eps = -ln(1 - eps^2/2)
    2. split it over the four channels                u_k^2 = q_k * I_eps,   q_theta + q_S + q_L + q_sigma = 1
    3. invert the published channel laws              sigma_rad, sigma_S, mu_L, sigma_eff   (closed forms, see invert())
    4. simulate those parameters with the FULL circuit model (1_mzi_mesh.py, same propagation, same 7 input families)
    5. compare the simulated E_rms with the prediction of the formula with its PUBLISHED coefficients

Nothing is refitted.  The coefficients are read from the fit_results_*.json files and compared with the published values
(a mismatch stops the run unless --allow-refit is given).  A point whose parameters fall outside the calibrated domain, or
whose loss spread is not realisable, is REJECTED and listed in rejected_cases.csv with the reason; nothing is clipped.

THREE KINDS OF TEST POINTS
    backward   N x eps x channel mixture (5 named mixtures + random Dirichlet mixtures).  N = the 16 held-out sizes (never used in
               the single-channel fits) + some calibration sizes (labelled as such).
    iso        (only for the balanced mixture by default, --additivity) the same parameters with ONE channel active at a time,
               to measure the interaction  Delta I = I_combined - (I_theta + I_S + I_(mu,sigma))  directly.
    scenario   forward design test: for the fixed component statistics of Table 5, the largest integer N_max in 2..256 with
               E_pred <= eps is found by scanning, and the circuit is simulated at N_max-1, N_max, N_max+1.

STATISTICS (hierarchical)
    The independent top-level unit is the Haar unitary.  For each unitary u and input family t the mean of E^2 over its chips is
    stored (m2[u, t]);  E_rms^2 = mean over u and t (equal weight per family, as in the manuscript).  The standard error is the
    delta method across unitaries;  the 95 % interval is a bootstrap over unitaries.  Chip and input variability sit inside each
    unitary mean, so they are NOT treated as independent samples.
    Three numbers are reported separately:  the Monte Carlo uncertainty (se / CI), the formula-vs-simulation discrepancy (residual)
    and the excess discrepancy  sqrt(max(0, mean(r^2) - mean(se^2))).
    Coefficient uncertainty and the structural uncertainty of the mean-loss law are NOT part of this script (see the run guide).

SEEDS    master seed SEED (default 20261204; different from the calibration sweeps 2x, from 4 and from 5).  No hidden randomness:
             matrices           default_rng([SEED, 0, N, u])
             chips              default_rng([SEED, 1, N, u])
             random mixtures    default_rng([SEED, 2, N, eps_idx])
             bootstrap          default_rng([SEED, 3, case_index])

NEEDED   the fit_results_*.json files of 3a-3d (they sit in the result folders next to the scripts).  Scripts 0-3 are not modified.

    python 4a_low_error_validation.py --selftest      # algebra and domain checks, a few seconds, no simulation
    python 4a_low_error_validation.py --dry-run       # list / count / reject cases and estimate the cost, no simulation
    python 4a_low_error_validation.py --quick         # small pilot (3 sizes, 2 targets, 6 unitaries): results_low_error_validation_quick/
    python 4a_low_error_validation.py                 # full run (results_low_error_validation/), resumable (per-N caches)
    python 4a_low_error_validation.py --help          # every option

The file is organised like a book:
    1 settings   2 the formula and its inverse   3 reading the published fit   4 test points   5 simulation
    6 analysis   7 figures   8 report files   9 self-test   10 driver
"""
import argparse
import importlib
import json
import math
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # so the numbered modules can be imported
shared = importlib.import_module("0_shared_settings")  # noqa: E402
mesh = importlib.import_module("1_mzi_mesh")  # noqa: E402
sweep_engine = importlib.import_module("2_common_sweep_engine")  # noqa: E402


# ======================================================================================
# 1. SETTINGS
# ======================================================================================
SEED_DEFAULT = 20261204
HELD_OUT_N = (7, 9, 11, 14, 18, 22, 28, 36, 45, 57, 72, 91, 114, 144, 181, 228)     # never used in the single-channel size fits
CALIBRATION_N_DEFAULT = (2, 3, 4, 5, 6, 8, 16, 32, 64, 128, 256)                     # intersected with the sizes present in the sweep CSVs
EPS_DEFAULT = (0.025, 0.035, 0.05, 0.065, 0.075, 0.085, 0.1)                          # target E_rms values

# --- calibrated domain: a request outside it is rejected, never clipped ---
N_RANGE = (2, 256)
SIGMA_RAD_MAX, SIGMA_S_MAX, MU_L_MAX = 0.25, 0.10, 1.0
PARAMETER_NAMES = ("sigma_rad", "sigma_S", "mu_L", "sigma_eff")       # the four component parameters, in this order everywhere
COEFFICIENT_TOLERANCE = 1e-6                                           # relative difference allowed to the published coefficients
TRIES_PER_RANDOM_MIXTURE = 20                                          # attempts allowed per requested random mixture
N_BAND_EDGES = [1, 6, 20, 60, 150, 256]                                # bands of N for the metrics table
N_BAND_LABELS = ["2-6", "7-20", "21-60", "61-150", "151-256"]

# --- channel shares (q_theta, q_S, q_L, q_sigma) ---
NAMED_MIXTURES = {
    "balanced": (0.35, 0.25, 0.25, 0.15),
    "phase_dom": (0.70, 0.10, 0.10, 0.10),
    "split_dom": (0.10, 0.70, 0.10, 0.10),
    "loss_dom": (0.10, 0.10, 0.70, 0.10),
    "spread_heavy": (0.10, 0.10, 0.30, 0.50),      # needs a positive mean-loss baseline: q_L = 0.30 provides it (checked, else rejected)
}

# --- the published coefficients (Table 2 of the manuscript); the run stops if the fit_results_*.json files differ ---
PUBLISHED_FIT = dict(a_phi=0.9930552861150119, a_S=1.4292742940270269, a_L=0.12454494502323912, c_L=10.50850721697652,
                     b_L=0.00595992147695096, a_sigma=0.11402064172290921)

# --- Table 5 scenarios of the manuscript (fixed component statistics, loss spread 0): SCENARIOS, not foundry statistics ---
SCENARIOS_DEFAULT = {
    "split_0.01": dict(sigma_rad=0.0, sigma_S=0.01, mu_L=0.0, sigma_eff=0.0),
    "split_0.0033": dict(sigma_rad=0.0, sigma_S=0.0033, mu_L=0.0, sigma_eff=0.0),
    "phase_0.01": dict(sigma_rad=0.01, sigma_S=0.0, mu_L=0.0, sigma_eff=0.0),
    "phase_0.05": dict(sigma_rad=0.05, sigma_S=0.0, mu_L=0.0, sigma_eff=0.0),
    "meanloss_1dB": dict(sigma_rad=0.0, sigma_S=0.0, mu_L=1.0, sigma_eff=0.0),
    "phase0.01_split0.01": dict(sigma_rad=0.01, sigma_S=0.01, mu_L=0.0, sigma_eff=0.0),
    "phase0.01_split0.0033": dict(sigma_rad=0.01, sigma_S=0.0033, mu_L=0.0, sigma_eff=0.0),
}
SCENARIO_EPS = (0.1, 0.05, 0.025)        # targets of the N_max scan


# ======================================================================================
# 2. THE FORMULA (forward) AND ITS INVERSE
# ======================================================================================

@dataclass
class Fit:
    """The six coefficients of the combined formula."""
    a_phi: float
    a_S: float
    a_L: float
    c_L: float
    b_L: float
    a_sigma: float

    def as_dict(self):
        return asdict(self)


PUBLISHED = Fit(**PUBLISHED_FIT)


def u_channels(fit, N, sigma_rad, sigma_S, mu_L, sigma_eff):
    """(u_theta, u_S, u_L, u_sigma): the four channel amplitudes of the manuscript, from the functions of 0_shared_settings."""
    return (float(shared.u_sqrt(sigma_rad, N, fit.a_phi)), float(shared.u_sqrt(sigma_S, N, fit.a_S)),
            float(shared.u_loss(mu_L, N, fit.a_L, fit.c_L, fit.b_L)), float(shared.u_spread(sigma_eff, N, fit.a_sigma)))


def predict_I(fit, N, sigma_rad=0.0, sigma_S=0.0, mu_L=0.0, sigma_eff=0.0):
    """I_ph = sum of u_k^2."""
    return sum(u * u for u in u_channels(fit, N, sigma_rad, sigma_S, mu_L, sigma_eff))


def predict_E(fit, N, **parameters):
    """Predicted E_rms."""
    return float(shared.E_of_I(predict_I(fit, N, **parameters)))


def I_of_eps(eps):
    """I_eps = -ln(1 - eps^2/2)  (log1p form: exact for tiny eps)."""
    return -math.log1p(-0.5 * eps * eps)


def nmax_scan(fit, eps, **parameters):
    """Largest integer N in 2..256 with E_pred(N) <= eps (a scan, no root finding).  0 = no mesh of the validated range meets the target."""
    fitting = [n for n in range(N_RANGE[0], N_RANGE[1] + 1) if predict_E(fit, n, **parameters) <= eps]
    return max(fitting) if fitting else 0


# --- the inverse, channel by channel: the parameter whose amplitude gives u_k^2 = I_k ---

def invert_phase(I_k, N, a):
    """sigma_theta with u_theta^2 = I_k  (the splitting channel has the same size law, with its own a)."""
    return math.sqrt(2.0 * I_k) / (a * math.sqrt(N - 1.0))


def invert_spread(I_k, N, a):
    """sigma_eff with u_sigma^2 = I_k."""
    return math.sqrt(2.0 * I_k) * math.sqrt(N + 1.0) / (a * (N - 1.0))


def invert_mean_loss(I_k, N, a, c, b):
    """mu_L with u_L^2 = I_k:  B mu^2 + A mu - s = 0,  s = sqrt(2 I_k),  A = a sqrt(ln(1+(N-2)/c)),  B = b sqrt(N-2).
    Numerically stable positive root  mu = 2 s / (A + sqrt(A^2 + 4 B s)).   N = 2 has A = B = 0: only I_k = 0 is possible."""
    s = math.sqrt(2.0 * I_k)
    if N <= 2:
        if I_k > 0.0:
            raise ValueError("mean loss gives no error at N = 2 (u_L = 0): a positive share q_L cannot be realised")
        return 0.0
    A = a * math.sqrt(math.log1p((N - 2.0) / c))
    B = b * math.sqrt(N - 2.0)
    return 2.0 * s / (A + math.sqrt(A * A + 4.0 * B * s))


def effective_shares(N, shares):
    """The shares that are actually realised.  Returns (q_eff, reason); reason is '' if the shares can be used.

    At N = 2 mean loss gives no error (u_L = 0): q_L is set to 0 and the other shares are renormalised (reported as q_*)."""
    q_eff = shares.copy()
    if N == 2 and q_eff[2] > 0.0:
        rest = 1.0 - q_eff[2]
        if rest <= 0.0:
            return q_eff, "N=2: all of the share is on mean loss, which gives no error there"
        q_eff = np.array([q_eff[0], q_eff[1], 0.0, q_eff[3]]) / rest
    return q_eff, ""


def domain_violation(sigma_rad, sigma_S, mu_L, sigma_eff):
    """Reason text if a parameter lies outside the calibrated domain or the loss spread is not realisable, else ''."""
    if sigma_rad > SIGMA_RAD_MAX:
        return f"sigma_rad={sigma_rad:.4g} > {SIGMA_RAD_MAX}"
    if sigma_S > SIGMA_S_MAX:
        return f"sigma_S={sigma_S:.4g} > {SIGMA_S_MAX}"
    if mu_L > MU_L_MAX:
        return f"mu_L={mu_L:.4g} dB > {MU_L_MAX}"
    if sigma_eff > 0.0 and sigma_eff > float(mesh.sigma_eff_top(mu_L)) + 1e-15:
        return f"sigma_eff={sigma_eff:.4g} dB > top(mu_L)={float(mesh.sigma_eff_top(mu_L)):.4g} dB (min(0.95 mu/sqrt3, 0.263))"
    return ""


def invert(fit, N, eps, shares):
    """Component parameters whose formula prediction is exactly eps, for channel shares (q_theta, q_S, q_L, q_sigma).

    Returns a dict with ok (bool), reason (text, '' if ok), the four parameters, the effective shares and the forward check.
    Rules (nothing is clipped; an impossible request is rejected with a reason):
      * N = 2: q_L is set to 0 (u_L = 0 there) and the other shares are renormalised (reported as q_*_eff);  mu_L is then the smallest-
        effort positive baseline that makes the requested sigma_eff realisable (sigma_eff = 2/3 of its allowed top); it does not enter I.
      * N > 2 with q_sigma > 0 needs q_L > 0 (the baseline mean loss that makes the spread possible is the one the share q_L asks for).
      * every parameter must lie in the calibrated domain; sigma_eff must be <= min(0.95 mu_L/sqrt(3), 0.263 dB)."""
    N = int(N)
    q = np.asarray(shares, dtype=float)
    out = dict(ok=False, reason="", N=N, eps=float(eps), I_eps=I_of_eps(eps), sigma_rad=np.nan, sigma_S=np.nan, mu_L=np.nan, sigma_eff=np.nan,
               q_theta_req=q[0], q_S_req=q[1], q_L_req=q[2], q_sigma_req=q[3])

    # --- is the request meaningful at all? ---
    if not (N_RANGE[0] <= N <= N_RANGE[1]):
        out["reason"] = f"N={N} outside the calibrated range {N_RANGE}"
        return out
    if np.any(q < 0) or abs(q.sum() - 1.0) > 1e-9:
        out["reason"] = "shares must be non-negative and sum to 1"
        return out
    q_eff, reason = effective_shares(N, q)
    if reason:
        out["reason"] = reason
        return out
    out.update(q_theta=q_eff[0], q_S=q_eff[1], q_L=q_eff[2], q_sigma=q_eff[3])

    # --- the share of I_eps of every channel, and the parameter that produces it ---
    I_k = q_eff * out["I_eps"]
    sigma_rad = invert_phase(I_k[0], N, fit.a_phi)
    sigma_S = invert_phase(I_k[1], N, fit.a_S)
    sigma_eff = invert_spread(I_k[3], N, fit.a_sigma)
    if I_k[2] > 0.0:
        mu_L = invert_mean_loss(I_k[2], N, fit.a_L, fit.c_L, fit.b_L)
    elif sigma_eff > 0.0 and N == 2:
        mu_L = 1.5 * sigma_eff * math.sqrt(3.0) / mesh.REACH_FRAC          # baseline: sigma_eff = 2/3 of the allowed top (does not enter I at N = 2)
    elif sigma_eff > 0.0:
        out["reason"] = "spread needs a mean-loss baseline (q_L > 0) for N > 2"
        return out
    else:
        mu_L = 0.0
    out.update(sigma_rad=sigma_rad, sigma_S=sigma_S, mu_L=mu_L, sigma_eff=sigma_eff)

    # --- the parameters must be inside the calibrated domain, and the forward formula must give the target back ---
    out["reason"] = domain_violation(sigma_rad, sigma_S, mu_L, sigma_eff)
    if out["reason"]:
        return out
    I_pred = predict_I(fit, N, sigma_rad, sigma_S, mu_L, sigma_eff)
    if abs(I_pred - out["I_eps"]) > 1e-9 * out["I_eps"]:
        out["reason"] = f"internal inconsistency: forward I={I_pred:.6e} differs from target {out['I_eps']:.6e}"
        return out
    out.update(ok=True, I_pred=I_pred, E_pred=predict_E(fit, N, sigma_rad=sigma_rad, sigma_S=sigma_S, mu_L=mu_L, sigma_eff=sigma_eff))
    return out


# ======================================================================================
# 3. READING THE PUBLISHED FIT
# ======================================================================================

def read_fit(allow_refit=False):
    """The coefficients from the fit_results_*.json files, compared with the published values.

    Returns (Fit, {channel: result folder}).  A difference stops the run unless allow_refit is set."""
    folders = {k: shared.find_dir(sweep_engine.RESULT_FOLDER[k]) for k in ("sigma_rad", "sigma_S", "mu_L", "sigma_L")}
    parameters = {}
    for channel, folder in folders.items():
        with open(shared.need(folder / f"fit_results_{channel}.json")) as f:
            fit_result = json.load(f)
        shared.check_law(fit_result, f"fit_results_{channel}.json")
        parameters[channel] = list(fit_result["params"].values())
    fit = Fit(parameters["sigma_rad"][0], parameters["sigma_S"][0], parameters["mu_L"][0], parameters["mu_L"][1], parameters["mu_L"][2],
              parameters["sigma_L"][0])

    differences = {k: abs(v - PUBLISHED_FIT[k]) / abs(PUBLISHED_FIT[k]) for k, v in fit.as_dict().items()}
    if max(differences.values()) > COEFFICIENT_TOLERANCE:
        message = f"fit_results_*.json differ from the published coefficients: {differences}"
        if not allow_refit:
            raise SystemExit(message + "\nThis script validates the PUBLISHED formula; use --allow-refit only if the formula was deliberately changed.")
        print("WARNING:", message)
    return fit, folders


def tested_sizes(folders):
    """Mesh sizes present in the phase-error sweep (the calibration sizes)."""
    table = pd.read_csv(shared.need(folders["sigma_rad"] / "sensitivity_sigma_rad_small_curves.csv"))
    return sorted(int(n) for n in table.N.unique())


# ======================================================================================
# 4. TEST POINTS
# ======================================================================================

def size_group(N, tested_N):
    """Label of a mesh size: held-out (never fitted), calibration (a sweep size) or other."""
    return "heldout" if N in HELD_OUT_N else ("calibration" if N in tested_N else "other")


def add_backward_case(book, inversion, mixture, repeat):
    """File one inversion as an accepted case or as a rejected one, and count it.  Returns the case row, or None if it was rejected."""
    count = book.counts.setdefault((inversion["N"], inversion["eps"], mixture), dict(attempted=0, accepted=0, rejected=0))
    count["attempted"] += 1
    row = dict(inversion, mixture=mixture, repeat=repeat, kind="backward", group=size_group(inversion["N"], book.tested_N))
    if not inversion["ok"]:
        count["rejected"] += 1
        book.rejected.append(row)
        return None
    count["accepted"] += 1
    row["id"] = f"b-N{inversion['N']}-e{inversion['eps']:g}-{mixture}-{repeat}"
    row["role"] = "main"
    row["parent"] = ""
    book.cases.append(row)
    return row


def add_single_channel_companions(cases, parent):
    """Three companions of one backward case with the same parameters but ONE channel at a time:
    iso_theta (phase only), iso_S (splitting only), iso_Lsigma (mean loss + spread)."""
    companions = dict(iso_theta=(parent["sigma_rad"], 0.0, 0.0, 0.0), iso_S=(0.0, parent["sigma_S"], 0.0, 0.0),
                      iso_Lsigma=(0.0, 0.0, parent["mu_L"], parent["sigma_eff"]))
    for role, (sigma_rad, sigma_S, mu_L, sigma_eff) in companions.items():
        cases.append(dict(parent=parent["id"], id=f"{parent['id']}-{role}", role=role, kind="backward", N=parent["N"], group=parent["group"],
                          eps=parent["eps"], mixture=parent["mixture"], repeat=parent["repeat"], ok=True, reason="", sigma_rad=sigma_rad,
                          sigma_S=sigma_S, mu_L=mu_L, sigma_eff=sigma_eff, I_eps=np.nan, E_pred=np.nan, I_pred=np.nan))


def add_named_mixtures(book, fit, N, eps, companion_mixtures):
    """The five named mixtures at (N, eps); the mixtures in companion_mixtures also get their single-channel companions."""
    for name, shares in NAMED_MIXTURES.items():
        case = add_backward_case(book, invert(fit, N, eps, shares), name, 0)
        if case is not None and name in companion_mixtures:
            add_single_channel_companions(book.cases, case)


def add_random_mixtures(book, fit, args, N, eps_index, companion_mixtures):
    """Random Dirichlet mixtures at (N, eps) until args.random_mixtures of them are accepted (or the attempts run out)."""
    eps = args.eps[eps_index]
    rng = np.random.default_rng([args.seed, 2, N, eps_index])
    accepted, tries = 0, 0
    while accepted < args.random_mixtures and tries < TRIES_PER_RANDOM_MIXTURE * max(1, args.random_mixtures):
        tries += 1
        shares = rng.dirichlet(np.ones(4))
        case = add_backward_case(book, invert(fit, N, eps, shares), "random", tries)
        if case is not None:
            accepted += 1
            case["repeat"] = accepted                                              # accepted ones are numbered 1, 2, ...
            case["id"] = f"b-N{N}-e{eps:g}-random-{accepted}"
            if "random" in companion_mixtures:
                add_single_channel_companions(book.cases, case)


def add_scenario_cases(cases, fit, args):
    """Forward design test: N_max from the formula for every scenario and target, then the circuit is simulated at N_max-1, N_max, N_max+1.

    Returns the table of predicted N_max (scenario, eps, N_pred); the cases themselves are appended to `cases`."""
    scenarios = SCENARIOS_DEFAULT
    if args.scenarios_json:
        with open(args.scenarios_json) as f:
            scenarios = json.load(f)
    predictions = []
    for name, parameters in scenarios.items():
        sizes_to_simulate = set()
        for eps in SCENARIO_EPS:
            N_pred = nmax_scan(fit, eps, **parameters)
            if N_pred == 0:                                                        # no size meets the target: look at the two smallest
                around = [N_RANGE[0], N_RANGE[0] + 1]
            else:
                around = sorted({max(N_RANGE[0], N_pred - 1), N_pred, min(N_RANGE[1], N_pred + 1)})
            predictions.append(dict(scenario=name, eps=eps, N_pred=N_pred))
            sizes_to_simulate |= set(around)
        for N in sorted(sizes_to_simulate):
            cases.append(dict(id=f"s-{name}-N{N}", kind="scenario", role="main", parent="", scenario=name, N=N, group="scenario", eps=np.nan,
                              mixture="", repeat=0, ok=True, reason="", sigma_rad=parameters["sigma_rad"], sigma_S=parameters["sigma_S"],
                              mu_L=parameters["mu_L"], sigma_eff=parameters["sigma_eff"], I_eps=np.nan,
                              E_pred=predict_E(fit, N, **parameters), I_pred=predict_I(fit, N, **parameters)))
    return pd.DataFrame(predictions)


def build_cases(args, fit, tested_N):
    """All cases to simulate, the rejected ones and the bookkeeping counts.  Deterministic (seeded).

    Returns (cases, rejected, counts, scenario predictions, sizes used).  The ORDER of the cases is part of the result:
    the chips of a size are drawn from one random stream in this order."""
    sizes = sorted(set(args.sizes)) if args.sizes else sorted(set(HELD_OUT_N) | (set(CALIBRATION_N_DEFAULT) & set(tested_N)))
    companion_mixtures = {"balanced": {"balanced"}, "all": set(NAMED_MIXTURES) | {"random"}, "none": set()}[args.additivity]
    book = SimpleNamespace(cases=[], rejected=[], counts={}, tested_N=tested_N)
    for N in sizes:
        for eps_index, eps in enumerate(args.eps):
            add_named_mixtures(book, fit, N, eps, companion_mixtures)
            add_random_mixtures(book, fit, args, N, eps_index, companion_mixtures)
    scenario_predictions = pd.DataFrame()
    if not args.skip_scenarios:
        scenario_predictions = add_scenario_cases(book.cases, fit, args)
    return book.cases, book.rejected, book.counts, scenario_predictions, sizes


# ======================================================================================
# 5. SIMULATION  (reuses 1_mzi_mesh.run_chips and 2_common_sweep_engine.build_matrix unchanged)
# ======================================================================================

def simulate_size(N, cases_N, args, cfg, out_dir):
    """m2[case, unitary, input family]: chip-mean of E^2 for every case of one size.

    Resumable: cached per N under a fingerprint of everything that matters (a cache of other settings is ignored)."""
    case_settings = [[c["id"]] + [round(float(c[k]), 14) for k in PARAMETER_NAMES] for c in cases_N]
    fingerprint = shared.fingerprint([int(N), args.seed, args.matrices, args.chips, args.per_type, cfg["INPUT_TYPES"], case_settings])
    cache_file = out_dir / f"cache_N{N}.npz"
    if cache_file.exists():
        cached = np.load(cache_file)
        if str(cached["h"]) == fingerprint:
            print(f"  N={N}: loaded cache ({len(cases_N)} cases)", flush=True)
            return cached["m2"]

    m2 = np.zeros((len(cases_N), args.matrices, len(cfg["INPUT_TYPES"])))
    t0 = time.perf_counter()
    for u in range(args.matrices):
        bundle = sweep_engine.build_matrix(N, cfg, np.random.default_rng([args.seed, 0, N, u]))
        assert bundle.residual < 1e-8, f"error-free mesh does not reproduce U (residual {bundle.residual:.2e}) at N={N}"
        chip_rng = np.random.default_rng([args.seed, 1, N, u])           # one stream per unitary, used by the cases in order
        for ci, case in enumerate(cases_N):
            out = mesh.run_chips(bundle.dec, bundle.X3, args.chips, sigma_rad=float(case["sigma_rad"]), sigma_S=float(case["sigma_S"]),
                                 mu_L=float(case["mu_L"]), sigma_L=0.0, rng=chip_rng, Y_ideal=bundle.Y3, sigma_eff=float(case["sigma_eff"]))
            m2[ci, u] = out["E2_raw"].mean(axis=0)                       # (chips, T) -> (T,)
        print(f"  N={N:3d}  unitary {u + 1:3d}/{args.matrices}  [{time.perf_counter() - t0:7.1f}s]", flush=True)
    np.savez_compressed(cache_file, m2=m2, h=np.array(fingerprint))
    return m2


def summarise_m2(m2, n_boot, seed, case_offset):
    """E_rms, standard error (delta method across unitaries) and bootstrap 95 % interval (resampling unitaries) per case.

    case_offset numbers the cases over all sizes, so that every case has its own bootstrap stream.
    Returns (E, se, lo, hi, per-family E_rms)."""
    n_cases, n_unitaries, _ = m2.shape
    per_unitary = m2.mean(axis=2)                                      # (cases, unitaries): equal weight per input family
    E = np.sqrt(per_unitary.mean(axis=1))
    se = per_unitary.std(axis=1, ddof=1) / (2.0 * np.maximum(E, 1e-300) * math.sqrt(n_unitaries))
    lo, hi = np.zeros(n_cases), np.zeros(n_cases)
    for k in range(n_cases):
        resample = np.random.default_rng([seed, 3, case_offset + k]).integers(0, n_unitaries, size=(n_boot, n_unitaries))
        boot_E = np.sqrt(per_unitary[k][resample].mean(axis=1))
        lo[k], hi[k] = np.percentile(boot_E, [2.5, 97.5])
    per_type = np.sqrt(m2.mean(axis=1))                                # (cases, input families)
    return E, se, lo, hi, per_type


def result_row(case, ci, E, se, lo, hi, per_type, args, cfg):
    """One table row: the case, its simulated E_rms with uncertainty, the formula prediction and the per-family E_rms."""
    row = {k: case[k] for k in ("id", "kind", "role", "parent", "group", "N", "eps", "mixture", "repeat", "scenario") if k in case}
    row.update({k: case[k] for k in ("q_theta", "q_S", "q_L", "q_sigma", "q_theta_req", "q_S_req", "q_L_req", "q_sigma_req") if k in case})
    row.update(sigma_rad=case["sigma_rad"], sigma_S=case["sigma_S"], mu_L=case["mu_L"], sigma_eff=case["sigma_eff"], I_eps=case.get("I_eps", np.nan),
               E_pred=case["E_pred"], E_rms_sim=E[ci], se_E_rms_sim=se[ci], E_ci_lo=lo[ci], E_ci_hi=hi[ci],
               n_unitaries=args.matrices, n_chips=args.chips, n_input_families=len(cfg["INPUT_TYPES"]), seed=args.seed)
    for ti, type_name in enumerate(cfg["INPUT_TYPES"]):
        row[f"E_rms_sim_{type_name}"] = per_type[ci, ti]
    return row


def simulate_all(cases, args, cfg, out_dir):
    """Simulate every case, size by size (the cases of one size share the unitaries).  Returns the table of all cases, one row each."""
    rows, t0, case_offset = [], time.perf_counter(), 0
    for N in sorted({int(c["N"]) for c in cases}):
        cases_N = [c for c in cases if int(c["N"]) == N]
        print(f"N={N}: {len(cases_N)} cases", flush=True)
        m2 = simulate_size(N, cases_N, args, cfg, out_dir)
        E, se, lo, hi, per_type = summarise_m2(m2, args.boot, args.seed, case_offset)
        case_offset += len(cases_N)
        rows += [result_row(case, ci, E, se, lo, hi, per_type, args, cfg) for ci, case in enumerate(cases_N)]
        print(f"  elapsed {time.perf_counter() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


# ======================================================================================
# 6. ANALYSIS
# ======================================================================================

def metrics(y, p, se):
    """Agreement metrics of the simulated values y against the predicted values p (se = Monte Carlo standard error of y)."""
    y, p, se = (np.asarray(v, float) for v in (y, p, se))
    if len(y) == 0:
        return dict(n=0)
    residual = y - p
    relative = np.abs(residual) / p
    slope, intercept = np.polyfit(p, y, 1) if len(y) > 2 and np.ptp(p) > 0 else (np.nan, np.nan)      # calibration line  y = slope p + intercept
    total2, monte_carlo2 = float(np.mean(residual ** 2)), float(np.mean(se ** 2))
    return dict(n=int(len(y)), RMSE=math.sqrt(total2), MAE=float(np.mean(np.abs(residual))), bias_sim_minus_pred=float(np.mean(residual)),
                median_abs_rel=float(np.median(relative)), p90_abs_rel=float(np.percentile(relative, 90)), p95_abs_rel=float(np.percentile(relative, 95)),
                max_abs_err=float(np.max(np.abs(residual))), max_abs_rel=float(np.max(relative)), mc_rms_se=math.sqrt(monte_carlo2),
                excess_rms=math.sqrt(max(total2 - monte_carlo2, 0.0)), frac_within_2se=float(np.mean(np.abs(residual) <= 2 * se)),
                calib_slope=float(slope), calib_intercept=float(intercept))


def grouped(D, by):
    """The metrics for every value of the column `by`."""
    rows = []
    for key, group in D.groupby(by):
        rows.append(dict({by: key}, **metrics(group.E_rms_sim, group.E_pred, group.se_E_rms_sim)))
    return pd.DataFrame(rows)


def metric_tables(B):
    """The metrics tables of the backward cases B: by target, size group, mixture, N and band of N."""
    tables = {"by_eps": grouped(B, "eps"), "by_group": grouped(B, "group"), "by_mixture": grouped(B, "mixture"), "by_N": grouped(B, "N")}
    B["N_band"] = pd.cut(B.N, N_BAND_EDGES, labels=N_BAND_LABELS)
    tables["by_N_band"] = grouped(B, "N_band")
    return tables


def infidelity_with_error(row):
    """(I_ph, its standard error) of one simulated case, from its E_rms and the standard error of E_rms (delta method)."""
    E, se = row.E_rms_sim, row.se_E_rms_sim
    return float(shared.I_of_E(E)), float(E / (1.0 - E * E / 2.0) * se)


def additivity_table(D):
    """Delta I = I_combined - (I_theta + I_S + I_(mu,sigma)) for every parent that has its three single-channel companions."""
    main = D[D.role == "main"].set_index("id")
    rows = []
    for parent_id, parent in main.iterrows():
        companions = D[D.parent == parent_id]
        if len(companions) != 3:
            continue
        I_combined, se_combined = infidelity_with_error(parent)
        parts = [infidelity_with_error(c) for _, c in companions.iterrows()]
        I_sum = sum(I for I, _ in parts)
        delta_I = I_combined - I_sum
        se = math.sqrt(se_combined ** 2 + sum(s ** 2 for _, s in parts))
        rows.append(dict(id=parent_id, N=int(parent.N), eps=parent.eps, mixture=parent.mixture, I_combined_sim=I_combined, I_sum_isolated_sim=I_sum,
                         I_target=parent.I_eps, delta_I=delta_I, se_delta_I=se, delta_I_over_I=delta_I / I_combined, z=delta_I / se))
    return pd.DataFrame(rows)


def threshold_detail(D, scenario_predictions):
    """Formula N_max against the simulated points around it, per scenario and target (one row per simulated size)."""
    scenario_cases = D[D.kind == "scenario"]
    rows = []
    for _, prediction in scenario_predictions.iterrows():
        simulated = scenario_cases[scenario_cases.scenario == prediction.scenario].sort_values("N")
        for _, r in simulated.iterrows():
            near_N_max = abs(r.N - prediction.N_pred) <= 1 or (prediction.N_pred == 0 and r.N in (2, 3))
            if not near_N_max:
                continue
            if r.E_ci_hi <= prediction.eps:
                ci_verdict = "pass"
            elif r.E_ci_lo > prediction.eps:
                ci_verdict = "fail"
            else:
                ci_verdict = "ambiguous"
            rows.append(dict(scenario=prediction.scenario, eps=prediction.eps, N_pred_max=int(prediction.N_pred), N=int(r.N), E_pred=r.E_pred,
                             E_sim=r.E_rms_sim, ci_lo=r.E_ci_lo, ci_hi=r.E_ci_hi, formula_verdict="pass" if r.E_pred <= prediction.eps else "fail",
                             sim_verdict_ci=ci_verdict, sim_pass_point=bool(r.E_rms_sim <= prediction.eps)))
    return pd.DataFrame(rows)


def threshold_summary(detail):
    """Per scenario and target: does the simulation agree with the formula's integer decision (N_max passes, N_max + 1 fails)?"""
    rows = []
    for (scenario, eps), group in detail.groupby(["scenario", "eps"]):
        N_max = int(group.N_pred_max.iloc[0])
        at, next_ = group[group.N == N_max], group[group.N == N_max + 1]
        verdict_at = at.sim_verdict_ci.iloc[0] if len(at) else None
        verdict_next = next_.sim_verdict_ci.iloc[0] if len(next_) else None
        rows.append(dict(scenario=scenario, eps=eps, N_pred_max=N_max,
                         margin_at_Nmax_pct=float((at.E_pred.iloc[0] / eps - 1) * 100) if len(at) else np.nan,
                         margin_at_Nmax_plus1_pct=float((next_.E_pred.iloc[0] / eps - 1) * 100) if len(next_) else np.nan,
                         sim_verdict_at_Nmax=verdict_at, sim_verdict_at_Nmax_plus1=verdict_next,
                         crossing_consistent=(verdict_at != "fail") and (verdict_next != "pass"),      # the simulation does not contradict the formula (95 % CI)
                         crossing_resolved=(verdict_at == "pass") and (verdict_next == "fail")))       # the simulation positively confirms both sides
    return pd.DataFrame(rows)


def md_table(df, float_format="{:.4g}"):
    """DataFrame -> markdown table (no extra dependencies)."""
    if df is None or len(df) == 0:
        return "(empty)\n"
    columns = list(df.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for _, row in df.iterrows():
        cells = [float_format.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ======================================================================================
# 7. FIGURES
# ======================================================================================

def relative_residual_percent(q):
    """(simulated - predicted) / predicted in percent, for a table of cases q."""
    return (q.E_rms_sim - q.E_pred) / q.E_pred * 100


def plot_prediction_vs_simulation(B, out_dir):
    """low_error_pred_vs_sim.pdf: (a) simulated against predicted E_rms, (b) relative residual against N; colour = target eps."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
    targets = sorted(B.eps.unique())
    for i, eps in enumerate(targets):
        q = B[B.eps == eps]
        colour = plt.cm.viridis(i / max(1, len(targets) - 1))
        ax[0].errorbar(q.E_pred, q.E_rms_sim, yerr=[q.E_rms_sim - q.E_ci_lo, q.E_ci_hi - q.E_rms_sim], fmt="o", ms=2.5, lw=0.5, color=colour,
                       label=f"{eps:g}")
        ax[1].errorbar(q.N, relative_residual_percent(q), yerr=[(q.E_rms_sim - q.E_ci_lo) / q.E_pred * 100, (q.E_ci_hi - q.E_rms_sim) / q.E_pred * 100],
                       fmt="o", ms=2.5, lw=0.5, color=colour)
    limits = [0.8 * B.E_pred.min(), 1.2 * B.E_pred.max()]
    ax[0].plot(limits, limits, "k-", lw=0.6)
    ax[0].set(xscale="log", yscale="log", xlabel=r"predicted $E_{\mathrm{rms}}$", ylabel=r"simulated $E_{\mathrm{rms}}$")
    ax[0].legend(title=r"target $\varepsilon$", fontsize=6, ncol=2)
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set(xscale="log", xlabel=r"$N$", ylabel="(sim - pred) / pred  [%]")
    shared.label_panel(ax[0], "a")
    shared.label_panel(ax[1], "b")
    fig.tight_layout()
    fig.savefig(out_dir / "low_error_pred_vs_sim.pdf")
    plt.close(fig)


def plot_residual_by_mixture(B, out_dir):
    """low_error_residual_by_mixture.pdf: box plot of the relative residual for every channel mixture."""
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    mixtures = list(NAMED_MIXTURES) + ["random"]
    residuals = [relative_residual_percent(B[B.mixture == m]).values for m in mixtures]
    ax.boxplot([r for r in residuals if len(r)], tick_labels=[m for m, r in zip(mixtures, residuals) if len(r)], showfliers=True, flierprops=dict(ms=2))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("(sim - pred) / pred  [%]")
    plt.setp(ax.get_xticklabels(), rotation=20, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "low_error_residual_by_mixture.pdf")
    plt.close(fig)


def plot_additivity(add, out_dir):
    """low_error_additivity.pdf: interaction Delta I relative to I_combined against N; colour = target eps."""
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    points = ax.scatter(add.N, add.delta_I / add.I_combined_sim * 100, c=add.eps, s=10, cmap="viridis")
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xscale="log", xlabel=r"$N$", ylabel=r"$\Delta I / I_{\mathrm{comb}}$  [%]")
    fig.colorbar(points, label=r"target $\varepsilon$")
    fig.tight_layout()
    fig.savefig(out_dir / "low_error_additivity.pdf")
    plt.close(fig)


def make_figures(D, add, out_dir):
    """The three figures (the additivity figure only if there are companion cases)."""
    shared.set_paper_style()
    B = D[(D.kind == "backward") & (D.role == "main")]
    if len(B):
        plot_prediction_vs_simulation(B, out_dir)
        plot_residual_by_mixture(B, out_dir)
    if add is not None and len(add):
        plot_additivity(add, out_dir)


# ======================================================================================
# 8. REPORT FILES
# ======================================================================================

def build_summary(args, fit, sizes, B, case_counts, add):
    """summary.json: settings, case counts, overall and held-out metrics, additivity.  Also returns the metrics tables."""
    tables = metric_tables(B)
    heldout = B[B.group == "heldout"]
    summary = dict(settings=dict(vars(args), sizes_used=sizes, fit=fit.as_dict()), counts=case_counts, overall=metrics(B.E_rms_sim, B.E_pred, B.se_E_rms_sim))
    summary["heldout_only"] = metrics(heldout.E_rms_sim, heldout.E_pred, heldout.se_E_rms_sim)
    if add is not None and len(add):
        summary["additivity"] = dict(n=int(len(add)), mean_delta_I_over_I=float(add.delta_I_over_I.mean()),
                                     median_delta_I_over_I=float(add.delta_I_over_I.median()), frac_abs_z_below_2=float((add.z.abs() < 2).mean()))
    return summary, tables


def environment_versions():
    """Versions of Python and of the packages, for run_environment.json."""
    return dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                pandas=pd.__version__, matplotlib=matplotlib.__version__)


THRESHOLD_NOTE = ("(verdicts use the 95 % bootstrap interval of the ensemble-averaged E_rms: pass = upper bound <= eps, fail = lower bound > eps, "
                  "else ambiguous; crossing_consistent = the simulation does not contradict the formula's N_max / N_max+1 decision, crossing_resolved "
                  "= it confirms both; margins are (E_pred/eps - 1) at N_max and N_max+1, the smaller they are the less any simulation can resolve "
                  "the integer; this is an ENSEMBLE-AVERAGE statement, not a per-chip guarantee)\n")
READING_GUIDE = ("\nReading guide: RMSE/MAE/bias are in E_rms units (bias = simulated - predicted). mc_rms_se is the Monte Carlo part, excess_rms the "
                 "remaining formula-vs-simulation discrepancy, frac_within_2se the share of points consistent with zero discrepancy at 2 se.\n")


def write_report(path, args, cfg, fit, summary, tables, add, threshold, case_counts):
    """REPORT.md: the tables of this run in markdown."""
    with open(path, "w") as f:
        f.write("# Low-error validation of the published combined formula\n\n"
                f"Fixed coefficients (not refitted): {fit.as_dict()}\n\nSeed {args.seed}; {args.matrices} Haar unitaries x {args.chips} chips x "
                f"{len(cfg['INPUT_TYPES'])} input families per case; uncertainty: delta method / bootstrap over unitaries.\n\n"
                f"Backward cases accepted {case_counts['backward_accepted']} of {case_counts['backward_attempted']} attempted "
                f"({case_counts['rejected']} rejected, see rejected_cases.csv).\n\n")
        f.write("## Overall (backward cases, all sizes)\n" + md_table(pd.DataFrame([summary["overall"]])))
        f.write("\n## Held-out sizes only\n" + md_table(pd.DataFrame([summary["heldout_only"]])))
        f.write("\n## By target eps\n" + md_table(tables["by_eps"]))
        f.write("\n## By size group\n" + md_table(tables["by_group"]))
        f.write("\n## By channel mixture\n" + md_table(tables["by_mixture"]))
        f.write("\n## By N band\n" + md_table(tables["by_N_band"]))
        if add is not None and len(add):
            f.write("\n## Additivity: Delta I = I_combined - (I_theta + I_S + I_(mu,sigma)), simulated\n" + md_table(pd.DataFrame([summary["additivity"]])))
        if threshold is not None:
            f.write("\n## N_max threshold test\n" + md_table(threshold) + "\n" + THRESHOLD_NOTE)
        f.write(READING_GUIDE)


# ======================================================================================
# 9. SELF-TEST (no simulation)
# ======================================================================================

def check_target_algebra(check):
    """I_eps against independently evaluated reference values, and E_of_I as its inverse."""
    # reference values of -ln(1 - eps^2/2) (note: for eps = 0.075 the exact value is 0.00281646)
    for eps, reference in {0.025: 0.000312551, 0.05: 0.001250782, 0.075: 0.002816462, 0.1: 0.005012542}.items():
        check(f"I_eps(eps={eps}) = -ln(1-eps^2/2)", abs(I_of_eps(eps) - reference) / reference < 1e-5, f"{I_of_eps(eps)} vs {reference}")
    check("E_of_I(I_of_eps(eps)) = eps", all(abs(shared.E_of_I(I_of_eps(e)) - e) < 1e-13 for e in EPS_DEFAULT))


def check_round_trip_and_acceptance(check):
    """forward(inverse(eps)) = eps for every accepted case; the balanced mixture is accepted at the held-out sizes."""
    mixtures = dict(NAMED_MIXTURES, only_phase=(1, 0, 0, 0), only_S=(0, 1, 0, 0), only_L=(0, 0, 1, 0))
    bad = []
    for N in (2, 3, 4, 7, 28, 91, 228, 256):
        for eps in EPS_DEFAULT:
            for name, shares in mixtures.items():
                r = invert(PUBLISHED, N, eps, shares)
                if r["ok"]:
                    E = predict_E(PUBLISHED, N, sigma_rad=r["sigma_rad"], sigma_S=r["sigma_S"], mu_L=r["mu_L"], sigma_eff=r["sigma_eff"])
                    if abs(E - eps) > 1e-10:
                        bad.append((N, eps, name))
    check("round trip: forward(inverse(eps)) = eps for every accepted case", not bad, str(bad[:3]))
    n_ok = sum(invert(PUBLISHED, N, e, NAMED_MIXTURES["balanced"])["ok"] for N in (7, 28, 91, 228) for e in EPS_DEFAULT)
    check("balanced mixture is accepted at the held-out test sizes", n_ok == 28, f"{n_ok}/28")


def check_rejections(check):
    """The special case N = 2 and every reason for which a request is rejected (never clipped)."""
    f = PUBLISHED
    r = invert(f, 2, 0.025, NAMED_MIXTURES["balanced"])
    u_L = u_channels(f, 2, r["sigma_rad"], r["sigma_S"], r["mu_L"], r["sigma_eff"])[2]
    check("N=2: q_L removed, shares renormalised, u_L = 0 although mu_L > 0",
          r["ok"] and r["q_L"] == 0.0 and abs(r["q_theta"] + r["q_S"] + r["q_sigma"] - 1) < 1e-12 and r["mu_L"] > 0 and u_L == 0.0)
    check("N=2: spread is realisable (sigma_eff <= top(mu_L))", r["sigma_eff"] <= float(mesh.sigma_eff_top(r["mu_L"])))
    check("N=2, eps=0.05 with spread share: rejected because sigma_eff would exceed 0.263 dB",
          "sigma_eff" in invert(f, 2, 0.05, NAMED_MIXTURES["balanced"])["reason"])
    r = invert(f, 2, 0.05, (0.0, 0.0, 1.0, 0.0))
    check("N=2: a pure mean-loss target is rejected, with a reason", (not r["ok"]) and "mean loss" in r["reason"])
    r = invert(f, 50, 0.05, (0.0, 0.0, 1e-6, 1.0 - 1e-6))
    check("infeasible spread (tiny baseline mean loss) is rejected, not clipped", (not r["ok"]) and "sigma_eff" in r["reason"], r["reason"])
    r = invert(f, 50, 0.05, (0.0, 0.0, 0.0, 1.0))
    check("N>2 spread without a mean-loss share is rejected", (not r["ok"]) and "baseline" in r["reason"])
    check("phase sigma above 0.25 rad is rejected", not invert(f, 2, 0.5, (1.0, 0.0, 0.0, 0.0))["ok"])
    check("N outside 2..256 is rejected", not invert(f, 300, 0.05, NAMED_MIXTURES["balanced"])["ok"])
    check("shares that do not sum to 1 are rejected", not invert(f, 20, 0.05, (0.5, 0.5, 0.5, 0.0))["ok"])


def check_inverse_and_table5(check):
    """The closed-form mean-loss root against a numerical root, and the N_max scan against Table 5 of the manuscript."""
    from scipy.optimize import brentq
    f = PUBLISHED
    agree = True
    for N in (3, 10, 100, 256):
        for I_k in (1e-5, 1e-3, 0.05):
            mu = invert_mean_loss(I_k, N, f.a_L, f.c_L, f.b_L)
            mu_numerical = brentq(lambda m: shared.u_loss(m, N, f.a_L, f.c_L, f.b_L) ** 2 - I_k, 0.0, 50.0)
            agree &= abs(mu - mu_numerical) < 1e-9 * max(1.0, mu_numerical)
    check("closed-form mean-loss inverse = numerical root", agree)
    expected = {"split_0.01": (50, 13, 4), "split_0.0033": (256, 113, 29), "phase_0.01": (102, 26, 7), "phase_0.05": (5, 2, 0), "meanloss_1dB": (8, 3, 2),
                "phase0.01_split0.01": (34, 9, 3), "phase0.01_split0.0033": (83, 21, 6)}      # N_max at E <= 0.1 / 0.05 / 0.025
    got = {k: tuple(nmax_scan(f, e, **SCENARIOS_DEFAULT[k]) for e in SCENARIO_EPS) for k in expected}
    check("N_max scan reproduces Table 5 of the manuscript (exact thresholds 0.1/0.05/0.025)", got == expected, str(got))


def check_simulator_helpers(check):
    """The loss-spread helpers of 1_mzi_mesh: the realised spread equals the requested one; sigma_eff_top."""
    realised = all(abs(mesh.sigma_eff_trunc(mu, mesh.sigma_nominal_from_eff(mu, se)) - se) < 1e-9 for mu, se in ((0.5, 0.1), (1.0, 0.2), (0.1, 0.03)))
    check("simulator: realised spread of the truncated loss distribution equals the requested sigma_eff", realised)
    check("sigma_eff_top = min(0.95 mu/sqrt3, 0.263)",
          abs(float(mesh.sigma_eff_top(0.5)) - 0.263) < 1e-12 and abs(float(mesh.sigma_eff_top(0.1)) - 0.95 * 0.1 / math.sqrt(3)) < 1e-12)


def check_fit_files(check):
    """The fit_results_*.json files next to the scripts hold the published coefficients."""
    try:
        read_fit()
        check("fit_results_*.json equal the published coefficients", True)
    except SystemExit as e:
        check("fit_results_*.json equal the published coefficients", False, str(e)[:120])


def selftest():
    """Algebra, domain and regression checks.  Prints PASS / FAIL and returns 1 if one failed."""
    failures = []

    def check(name, condition, detail=""):
        print(("PASS  " if condition else "FAIL  ") + name + (f"   {detail}" if detail and not condition else ""))
        if not condition:
            failures.append(name)

    for group_of_checks in (check_target_algebra, check_round_trip_and_acceptance, check_rejections, check_inverse_and_table5,
                            check_simulator_helpers, check_fit_files):
        group_of_checks(check)
    print(f"\n{len(failures)} failure(s)")
    return 1 if failures else 0


# ======================================================================================
# 10. DRIVER
# ======================================================================================

def parse(argv=None):
    """The command line.  --quick shrinks every size of the run to a small pilot."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true", help="algebra / domain checks, no simulation")
    p.add_argument("--dry-run", action="store_true", help="build, count and reject cases and estimate the cost; no simulation")
    p.add_argument("--quick", action="store_true", help="small pilot (3 sizes, 2 targets, 6 unitaries, 20 chips)")
    p.add_argument("--sizes", type=int, nargs="*", default=None, help="mesh sizes of the backward test (default: 16 held-out + calibration sizes)")
    p.add_argument("--eps", type=float, nargs="*", default=list(EPS_DEFAULT), help="target E_rms values")
    p.add_argument("--matrices", type=int, default=40, help="Haar unitaries per case (independent top-level units)")
    p.add_argument("--chips", type=int, default=60, help="chips per unitary per case (>= --per-type)")
    p.add_argument("--per-type", type=int, default=10, help="random probe fields per input family (chip c uses draw c mod per-type)")
    p.add_argument("--random-mixtures", type=int, default=3, help="accepted random Dirichlet mixtures per (N, eps)")
    p.add_argument("--additivity", choices=("balanced", "all", "none"), default="balanced", help="which mixtures get single-channel companions")
    p.add_argument("--skip-scenarios", action="store_true", help="skip the N_max threshold test")
    p.add_argument("--scenarios-json", default=None, help="JSON {name: {sigma_rad, sigma_S, mu_L, sigma_eff}} replacing the Table 5 scenarios")
    p.add_argument("--boot", type=int, default=1000, help="bootstrap resamples (over unitaries)")
    p.add_argument("--seed", type=int, default=SEED_DEFAULT, help="master seed")
    p.add_argument("--out", default=None, help="output folder (default results_low_error_validation[_quick])")
    p.add_argument("--allow-refit", action="store_true",
                   help="accept coefficients that differ from the published ones (then this is not a validation of the published formula)")
    a = p.parse_args(argv)
    if a.quick:
        a.sizes = a.sizes or [7, 28, 91]
        if a.eps == list(EPS_DEFAULT):
            a.eps = [0.05, 0.1]
        a.matrices, a.chips, a.random_mixtures, a.boot = min(a.matrices, 6), min(a.chips, 20), min(a.random_mixtures, 1), min(a.boot, 300)
    if a.chips < a.per_type:
        p.error("--chips must be >= --per-type")
    return a


def cost_estimate(cases, args):
    """Relative cost in MZI-chip evaluations x input families (a rough guide: ~1e8 per second per core is typical)."""
    return sum(args.matrices * args.chips * mesh.n_mzi(int(c["N"])) for c in cases) * len(sweep_engine.ALL_INPUT_TYPES)


def count_cases(cases, rejected, tally):
    """How many cases of every kind: backward (accepted / attempted / rejected), single-channel companions and scenario cases."""
    return dict(backward_accepted=sum(c["role"] == "main" and c["kind"] == "backward" for c in cases),
                backward_attempted=sum(v["attempted"] for v in tally.values()), rejected=len(rejected),
                iso=sum(c["role"] != "main" for c in cases), scenario=sum(c["kind"] == "scenario" for c in cases))


def print_case_overview(args, sizes, cases, case_counts):
    """What will be simulated: sizes, targets, number of cases of every kind and the cost."""
    print(f"sizes ({len(sizes)}): {sizes}\ntargets eps: {args.eps}\nbackward cases accepted: {case_counts['backward_accepted']}  "
          f"(attempted {case_counts['backward_attempted']}, rejected {case_counts['rejected']})  "
          f"single-channel companions: {case_counts['iso']}  scenario cases: {case_counts['scenario']}\n"
          f"unitaries {args.matrices} x chips {args.chips} x {len(sweep_engine.ALL_INPUT_TYPES)} input families;  "
          f"relative cost {cost_estimate(cases, args):.3e} MZI-chip-family evaluations")


def write_case_lists(out_dir, rejected, counts):
    """rejected_cases.csv (with the reason of every rejection) and case_counts.csv."""
    rejected_table = pd.DataFrame(rejected)
    if len(rejected_table):
        columns = ["N", "eps", "mixture", "q_theta_req", "q_S_req", "q_L_req", "q_sigma_req", "reason"]
        rejected_table[columns].to_csv(out_dir / "rejected_cases.csv", index=False)
        print("rejected (reason: count):", rejected_table.reason.str.replace(r"[=<>0-9.eE+-]+", "#", regex=True).value_counts().to_dict())
    pd.DataFrame([dict(N=k[0], eps=k[1], mixture=k[2], **v) for k, v in counts.items()]).to_csv(out_dir / "case_counts.csv", index=False)


def analyse_and_write(D, args, cfg, fit, sizes, case_counts, scenario_predictions, out_dir):
    """Tables, summary, figures and report of a finished simulation."""
    B = D[(D.kind == "backward") & (D.role == "main")].copy()
    B["rel_resid"] = (B.E_rms_sim - B.E_pred) / B.E_pred
    add = additivity_table(D) if case_counts["iso"] else None
    summary, tables = build_summary(args, fit, sizes, B, case_counts, add)
    for name, table in tables.items():
        table.to_csv(out_dir / f"metrics_{name}.csv", index=False)
    if add is not None and len(add):
        add.to_csv(out_dir / "additivity.csv", index=False)

    detail = consistency = None
    if case_counts["scenario"]:
        detail = threshold_detail(D, scenario_predictions)
        consistency = threshold_summary(detail)
        detail.to_csv(out_dir / "threshold_detail.csv", index=False)
        consistency.to_csv(out_dir / "threshold_summary.csv", index=False)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    with open(out_dir / "run_environment.json", "w") as f:
        json.dump(environment_versions(), f, indent=1)
    make_figures(D, add, out_dir)
    write_report(out_dir / "REPORT.md", args, cfg, fit, summary, tables, add, consistency, case_counts)


def main(argv=None):
    """Read the published fit, build the backward / companion / scenario cases, simulate them and compare with the formula."""
    args = parse(argv)
    if args.selftest:
        return selftest()
    fit, folders = read_fit(args.allow_refit)
    tested_N = tested_sizes(folders)
    out_dir = Path(args.out) if args.out else HERE / ("results_low_error_validation_quick" if args.quick else "results_low_error_validation")
    out_dir.mkdir(exist_ok=True)

    cases, rejected, tally, scenario_predictions, sizes = build_cases(args, fit, tested_N)
    case_counts = count_cases(cases, rejected, tally)
    print_case_overview(args, sizes, cases, case_counts)
    write_case_lists(out_dir, rejected, tally)
    if args.dry_run:
        pd.DataFrame(cases).to_csv(out_dir / "cases_dry_run.csv", index=False)
        print(f"dry run: wrote {out_dir / 'cases_dry_run.csv'}, rejected_cases.csv, case_counts.csv")
        return 0

    cfg = dict(CHIPS_PER_MATRIX=args.chips, INPUTS_PER_TYPE=args.per_type, INPUT_TYPES=list(sweep_engine.ALL_INPUT_TYPES))
    D = simulate_all(cases, args, cfg, out_dir)
    D.to_csv(out_dir / "low_error_cases.csv", index=False)
    analyse_and_write(D, args, cfg, fit, sizes, case_counts, scenario_predictions, out_dir)
    print(f"done: results in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
