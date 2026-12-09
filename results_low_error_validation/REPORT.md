# Low-error validation of the published combined formula

Fixed coefficients (not refitted): {'a_phi': 0.9930552861150119, 'a_S': 1.4292742940270269, 'a_L': 0.12454494502323912, 'c_L': 10.50850721697652, 'b_L': 0.00595992147695096, 'a_sigma': 0.11402064172290921}

Seed 20261204; 40 Haar unitaries x 60 chips x 7 input families per case; uncertainty: delta method / bootstrap over unitaries.

Backward cases accepted 1456 of 1879 attempted (423 rejected, see rejected_cases.csv).

## Overall (backward cases, all sizes)
| n | RMSE | MAE | bias_sim_minus_pred | median_abs_rel | p90_abs_rel | p95_abs_rel | max_abs_err | max_abs_rel | mc_rms_se | excess_rms | frac_within_2se | calib_slope | calib_intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1456 | 0.0006036 | 0.0004457 | 0.0002834 | 0.005736 | 0.019 | 0.02662 | 0.003012 | 0.1007 | 0.0004154 | 0.000438 | 0.5014 | 0.9963 | 0.0005117 |

## Held-out sizes only
| n | RMSE | MAE | bias_sim_minus_pred | median_abs_rel | p90_abs_rel | p95_abs_rel | max_abs_err | max_abs_rel | mc_rms_se | excess_rms | frac_within_2se | calib_slope | calib_intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 895 | 0.0005731 | 0.0004287 | 0.000285 | 0.005638 | 0.01702 | 0.02251 | 0.003012 | 0.06441 | 0.0003563 | 0.0004489 | 0.4458 | 0.9982 | 0.0003994 |

## By target eps
| eps | n | RMSE | MAE | bias_sim_minus_pred | median_abs_rel | p90_abs_rel | p95_abs_rel | max_abs_err | max_abs_rel | mc_rms_se | excess_rms | frac_within_2se | calib_slope | calib_intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.025 | 215 | 0.0005281 | 0.0003554 | 0.0003293 | 0.009255 | 0.03404 | 0.04531 | 0.002517 | 0.1007 | 0.000205 | 0.0004867 | 0.2698 | nan | nan |
| 0.035 | 214 | 0.0006234 | 0.0004306 | 0.0003895 | 0.008106 | 0.03 | 0.04106 | 0.002729 | 0.07798 | 0.0002801 | 0.0005569 | 0.3364 | nan | nan |
| 0.05 | 212 | 0.0006482 | 0.000463 | 0.0004025 | 0.006696 | 0.02139 | 0.02694 | 0.002562 | 0.05124 | 0.0004068 | 0.0005046 | 0.4906 | nan | nan |
| 0.065 | 208 | 0.0006006 | 0.0004666 | 0.0003345 | 0.0056 | 0.01606 | 0.01943 | 0.001891 | 0.0291 | 0.0004451 | 0.0004032 | 0.5481 | nan | nan |
| 0.075 | 205 | 0.0005897 | 0.0004644 | 0.0002538 | 0.005214 | 0.01359 | 0.01561 | 0.001954 | 0.02605 | 0.0004601 | 0.0003689 | 0.6244 | nan | nan |
| 0.085 | 204 | 0.0005869 | 0.0004614 | 0.000181 | 0.004525 | 0.01003 | 0.01486 | 0.001958 | 0.02304 | 0.0004915 | 0.0003208 | 0.6373 | nan | nan |
| 0.1 | 198 | 0.0006424 | 0.0004842 | 7.407e-05 | 0.00393 | 0.008899 | 0.01126 | 0.003012 | 0.03012 | 0.0005336 | 0.0003577 | 0.6263 | nan | nan |

## By size group
| group | n | RMSE | MAE | bias_sim_minus_pred | median_abs_rel | p90_abs_rel | p95_abs_rel | max_abs_err | max_abs_rel | mc_rms_se | excess_rms | frac_within_2se | calib_slope | calib_intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| calibration | 561 | 0.0006493 | 0.0004729 | 0.0002809 | 0.005899 | 0.02269 | 0.03204 | 0.002729 | 0.1007 | 0.0004951 | 0.0004201 | 0.59 | 0.9933 | 0.0006884 |
| heldout | 895 | 0.0005731 | 0.0004287 | 0.000285 | 0.005638 | 0.01702 | 0.02251 | 0.003012 | 0.06441 | 0.0003563 | 0.0004489 | 0.4458 | 0.9982 | 0.0003994 |

## By channel mixture
| mixture | n | RMSE | MAE | bias_sim_minus_pred | median_abs_rel | p90_abs_rel | p95_abs_rel | max_abs_err | max_abs_rel | mc_rms_se | excess_rms | frac_within_2se | calib_slope | calib_intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| balanced | 182 | 0.0005049 | 0.0003932 | 0.0003522 | 0.006101 | 0.01532 | 0.02138 | 0.001756 | 0.04736 | 0.0003346 | 0.0003781 | 0.5604 | 0.9987 | 0.0004315 |
| loss_dom | 174 | 0.0009932 | 0.000807 | 0.0004565 | 0.01117 | 0.03489 | 0.04709 | 0.003012 | 0.1007 | 0.0007218 | 0.0006822 | 0.5805 | 0.9868 | 0.001257 |
| phase_dom | 184 | 0.0004989 | 0.0004309 | 0.0004309 | 0.006675 | 0.0114 | 0.01443 | 0.001876 | 0.03752 | 0.0002141 | 0.0004506 | 0.1902 | 1.005 | 0.000153 |
| random | 566 | 0.0006121 | 0.000444 | 0.0003148 | 0.005263 | 0.0195 | 0.02799 | 0.002527 | 0.07713 | 0.0004392 | 0.0004264 | 0.5459 | 0.9965 | 0.0005322 |
| split_dom | 184 | 0.0003443 | 0.0002661 | -0.0001799 | 0.003887 | 0.006847 | 0.00764 | 0.001546 | 0.02519 | 0.0001952 | 0.0002836 | 0.4891 | 0.9942 | 0.0001749 |
| spread_heavy | 166 | 0.0004444 | 0.0003459 | 0.0002696 | 0.005224 | 0.01367 | 0.02139 | 0.001648 | 0.0428 | 0.0003057 | 0.0003225 | 0.5602 | 0.996 | 0.0005091 |

## By N band
| N_band | n | RMSE | MAE | bias_sim_minus_pred | median_abs_rel | p90_abs_rel | p95_abs_rel | max_abs_err | max_abs_rel | mc_rms_se | excess_rms | frac_within_2se | calib_slope | calib_intercept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-6 | 226 | 0.0008802 | 0.0006823 | 0.0004829 | 0.01009 | 0.03529 | 0.0468 | 0.002729 | 0.1007 | 0.0006984 | 0.0005357 | 0.7965 | 0.9897 | 0.001079 |
| 7-20 | 390 | 0.0006964 | 0.0005309 | 0.0003658 | 0.00745 | 0.02312 | 0.03324 | 0.003012 | 0.06441 | 0.0005184 | 0.0004651 | 0.641 | 0.9932 | 0.0007861 |
| 21-60 | 336 | 0.0005486 | 0.0004597 | 0.0003969 | 0.007196 | 0.01633 | 0.02088 | 0.001655 | 0.0377 | 0.0002782 | 0.0004728 | 0.3185 | 1.001 | 0.0003205 |
| 61-150 | 336 | 0.0003749 | 0.0002794 | 0.0001369 | 0.004288 | 0.008484 | 0.01126 | 0.001636 | 0.0261 | 0.0001582 | 0.0003399 | 0.381 | 0.9998 | 0.000151 |
| 151-256 | 168 | 0.0003268 | 0.0002344 | -0.0001101 | 0.003456 | 0.00707 | 0.008906 | 0.001192 | 0.01192 | 0.0001018 | 0.0003105 | 0.3869 | 0.9967 | 9.439e-05 |

## Additivity: Delta I = I_combined - (I_theta + I_S + I_(mu,sigma)), simulated
| n | mean_delta_I_over_I | median_delta_I_over_I | frac_abs_z_below_2 |
|---|---|---|---|
| 182 | -0.001621 | -0.0007235 | 0.989 |

## N_max threshold test
| scenario | eps | N_pred_max | margin_at_Nmax_pct | margin_at_Nmax_plus1_pct | sim_verdict_at_Nmax | sim_verdict_at_Nmax_plus1 | crossing_consistent | crossing_resolved |
|---|---|---|---|---|---|---|---|---|
| meanloss_1dB | 0.025 | 2 | -100 | 74 | pass | fail | True | True |
| meanloss_1dB | 0.05 | 3 | -13 | 20.77 | ambiguous | fail | True | False |
| meanloss_1dB | 0.1 | 8 | -1.816 | 4.612 | pass | ambiguous | True | False |
| phase0.01_split0.0033 | 0.025 | 6 | -1.676 | 7.706 | pass | fail | True | True |
| phase0.01_split0.0033 | 0.05 | 21 | -1.699 | 0.7273 | pass | fail | True | True |
| phase0.01_split0.0033 | 0.1 | 83 | -0.5707 | 0.03225 | ambiguous | fail | True | False |
| phase0.01_split0.01 | 0.025 | 3 | -1.556 | 20.56 | pass | fail | True | True |
| phase0.01_split0.01 | 0.05 | 9 | -1.578 | 4.388 | pass | fail | True | True |
| phase0.01_split0.01 | 0.1 | 34 | -0.1466 | 1.351 | pass | fail | True | True |
| phase_0.01 | 0.025 | 7 | -2.708 | 5.086 | pass | fail | True | True |
| phase_0.01 | 0.05 | 26 | -0.7251 | 1.24 | ambiguous | fail | True | False |
| phase_0.01 | 0.1 | 102 | -0.3233 | 0.1677 | fail | fail | False | False |
| phase_0.05 | 0.025 | 0 | nan | nan | nan | nan | True | False |
| phase_0.05 | 0.05 | 2 | -0.7251 | 40.35 | ambiguous | fail | True | False |
| phase_0.05 | 0.1 | 5 | -0.8168 | 10.86 | fail | fail | False | False |
| split_0.0033 | 0.025 | 29 | -0.1761 | 1.591 | pass | fail | True | True |
| split_0.0033 | 0.05 | 113 | -0.1994 | 0.2449 | pass | pass | False | False |
| split_0.0033 | 0.1 | 256 | -24.74 | nan | pass | nan | True | False |
| split_0.01 | 0.025 | 4 | -0.9846 | 14.33 | pass | fail | True | True |
| split_0.01 | 0.05 | 13 | -1.007 | 3.032 | pass | fail | True | True |
| split_0.01 | 0.1 | 50 | -0.07585 | 0.9361 | pass | ambiguous | True | False |

(verdicts use the 95 % bootstrap interval of the ensemble-averaged E_rms: pass = upper bound <= eps, fail = lower bound > eps, else ambiguous; crossing_consistent = the simulation does not contradict the formula's N_max / N_max+1 decision, crossing_resolved = it confirms both; margins are (E_pred/eps - 1) at N_max and N_max+1, the smaller they are the less any simulation can resolve the integer; this is an ENSEMBLE-AVERAGE statement, not a per-chip guarantee)

Reading guide: RMSE/MAE/bias are in E_rms units (bias = simulated - predicted). mc_rms_se is the Monte Carlo part, excess_rms the remaining formula-vs-simulation discrepancy, frac_within_2se the share of points consistent with zero discrepancy at 2 se.
