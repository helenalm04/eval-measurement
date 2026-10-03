# Measurement model results

Written by `scripts/fit_model.py`; don't edit by hand. The model and every update
in the sampler are explained in `docs/model.md`. Sampler checks on simulated data
are in `results/model_checks.md`.

Data: 19 systems x 165 items = 3135 responses, 300 of them rated by me.

Two versions of the model. 'one factor': my rating and the scorers see the same
quality q. 'with content': my rating also sees a per-system term zeta.

## Sampler

4 chains, 1000 warm-up sweeps and 2000 kept sweeps each.

### one factor

121 s for 12000 sweeps (10.1 ms a sweep, run alongside the other fits). Cutpoint Metropolis acceptance 0.30, 0.25, 0.31, 0.29.

| parameters | how many | max R-hat | min bulk ESS | min tail ESS |
|---|---|---|---|---|
| theta (systems) | 19 | 1.000 | 4229 | 6382 |
| beta (items) | 165 | 1.002 | 2863 | 5141 |
| cutpoints gamma_2..4 | 3 | 1.003 | 968 | 1466 |
| a (scorer intercepts) | 11 | 1.003 | 820 | 1534 |
| lambda (scorer slopes) | 11 | 1.006 | 571 | 1252 |
| psi (Tobit noise sd) | 6 | 1.005 | 720 | 1451 |
| sigma, tau_theta, tau_beta | 3 | 1.005 | 566 | 876 |
| mu_theta and bucket means | 7 | 1.000 | 5489 | 6895 |
| system scores (0-100) | 19 | 1.005 | 842 | 1873 |

### with content

123 s for 12000 sweeps (10.2 ms a sweep, run alongside the other fits). Cutpoint Metropolis acceptance 0.27, 0.29, 0.33, 0.31.

| parameters | how many | max R-hat | min bulk ESS | min tail ESS |
|---|---|---|---|---|
| theta (systems) | 19 | 1.000 | 5920 | 6014 |
| beta (items) | 165 | 1.002 | 3027 | 4718 |
| cutpoints gamma_2..4 | 3 | 1.008 | 823 | 1546 |
| a (scorer intercepts) | 11 | 1.001 | 2841 | 3960 |
| lambda (scorer slopes) | 11 | 1.009 | 504 | 1137 |
| psi (Tobit noise sd) | 6 | 1.009 | 586 | 991 |
| sigma, tau_theta, tau_beta | 3 | 1.011 | 497 | 936 |
| mu_theta and bucket means | 7 | 1.001 | 5386 | 6660 |
| system scores (0-100) | 19 | 1.002 | 2113 | 3913 |
| zeta (rated systems) | 6 | 1.000 | 4210 | 5736 |
| rho, mu_zeta, tau_zeta | 3 | 1.000 | 2850 | 4964 |

## Corrected leaderboard, all systems

Expected rating on my 0-100 scale over all 165 items, posterior mean and 95%
interval. 'harness' is the harness mean x 100 over the same items. 'mine' is my
mean rating on my 50 items, so it's a check, not the same target.

| system | rated | harness | model, one factor | model, with content | mine |
|---|---|---|---|---|---|
| gpt-oss-120b | yes | 90.4 | 58.4 [51.9, 64.9] | 83.8 [76.8, 89.7] | 86.5 |
| salamandra-7b |  | 74.4 | 51.9 [45.5, 58.5] | 60.4 [20.1, 91.5] |  |
| qwen3.8-27b |  | 84.8 | 51.7 [45.4, 58.1] | 59.1 [20.7, 89.6] |  |
| gpt-oss-20b |  | 80.6 | 50.3 [44.0, 56.6] | 57.8 [19.6, 89.5] |  |
| sala-fewshot |  | 70.0 | 40.6 [35.2, 46.2] | 45.9 [13.7, 80.6] |  |
| sala-constraints |  | 68.4 | 39.5 [34.3, 45.0] | 44.4 [12.6, 79.8] |  |
| salamandra-2b | yes | 71.6 | 41.3 [36.2, 46.5] | 40.6 [32.3, 49.3] | 39.5 |
| qwen14b-base |  | 65.8 | 32.1 [27.5, 37.0] | 33.7 [8.5, 69.3] |  |
| sala-mixed | yes | 71.7 | 39.8 [34.9, 45.0] | 31.5 [23.5, 39.8] | 31.5 |
| qwen7b-base |  | 60.2 | 30.1 [25.7, 34.7] | 30.9 [7.1, 66.5] |  |
| qwen3b-base |  | 48.9 | 23.1 [19.4, 27.1] | 21.9 [3.7, 55.6] |  |
| sft-600 |  | 49.2 | 22.6 [18.9, 26.6] | 21.6 [3.6, 55.6] |  |
| base-zeroshot |  | 36.1 | 17.8 [14.5, 21.5] | 15.4 [1.9, 45.8] |  |
| sft05-long |  | 31.4 | 17.0 [13.7, 20.5] | 14.7 [1.7, 43.9] |  |
| base-fewshot | yes | 41.3 | 18.9 [15.6, 22.5] | 14.7 [9.3, 21.0] | 17.0 |
| sft05-3ep |  | 33.5 | 16.4 [13.1, 19.9] | 14.3 [1.7, 44.3] |  |
| sft05-600 |  | 25.4 | 14.9 [11.8, 18.3] | 12.7 [1.4, 41.4] |  |
| sft05-all | yes | 35.5 | 19.3 [15.9, 22.9] | 9.9 [5.8, 15.0] | 11.0 |
| base05-zeroshot | yes | 22.3 | 11.6 [9.0, 14.5] | 7.0 [3.7, 11.6] | 7.5 |

In-sample check on the six rated systems, all on their 50 rated items. The model
columns predict the mean of my ratings there.

| system | harness | mine | model, one factor | model, with content |
|---|---|---|---|---|
| base05-zeroshot | 25.1 | 7.5 | 12.8 [6.5, 20.0] | 8.4 [3.0, 15.5] |
| sft05-all | 40.3 | 11.0 | 20.9 [13.0, 29.5] | 11.8 [5.0, 19.5] |
| base-fewshot | 47.2 | 17.0 | 20.6 [13.0, 28.5] | 16.6 [9.0, 25.5] |
| sala-mixed | 73.2 | 31.5 | 40.0 [30.5, 50.0] | 32.8 [22.0, 44.0] |
| salamandra-2b | 74.9 | 39.5 | 42.0 [32.0, 52.0] | 41.9 [30.5, 54.0] |
| gpt-oss-120b | 89.8 | 86.5 | 58.6 [47.5, 69.0] | 82.9 [73.0, 91.5] |

## Leave one system out

For each rated system I hide its 50 ratings, refit, and predict my mean rating on
those 50 items. Its scorer values stay in, like for a new system. The model's
interval is the 95% predictive interval for the mean of 50 new ratings, so it
includes my rating noise. The baselines have no interval:

- harness: the harness mean on those items, x 100;
- isotonic: an increasing map from harness score to my rating, fitted on the
  other five systems' 250 ratings;
- ridge: the PPI cross-fit predictor (ridge, alpha = 10, on scorer
  features), fitted on the other five systems.

PPI itself can't take part: it needs ratings of the system it estimates.

| system | truth | harness | isotonic | ridge | model, one factor | model, with content |
|---|---|---|---|---|---|---|
| base05-zeroshot | 7.5 | 25.1 | 14.4 | 13.9 | 14.4 [7.5, 22.0] | 11.3 [0.0, 47.5] |
| sft05-all | 11.0 | 40.3 | 23.9 | 22.7 | 24.7 [16.0, 34.0] miss | 23.5 [3.0, 62.5] |
| base-fewshot | 17.0 | 47.2 | 25.2 | 33.5 | 22.1 [14.0, 30.5] | 19.4 [2.0, 56.5] |
| sala-mixed | 31.5 | 73.2 | 40.3 | 42.0 | 43.9 [33.5, 55.0] miss | 51.3 [16.5, 84.5] |
| salamandra-2b | 39.5 | 74.9 | 40.8 | 42.6 | 42.6 [32.5, 53.0] | 50.5 [15.5, 87.5] |
| gpt-oss-120b | 86.5 | 89.8 | 41.6 | 42.9 | 42.4 [31.5, 53.5] miss | 45.7 [13.5, 79.5] miss |

| method | mean abs. error | max abs. error | mean error (bias) | 95% interval covers | mean width |
|---|---|---|---|---|---|
| harness | 26.3 | 41.7 | +26.3 | - | - |
| isotonic | 13.8 | 44.9 | -1.1 | - | - |
| ridge | 15.3 | 43.6 | +0.8 | - | - |
| model, one factor | 14.2 | 44.1 | -0.5 | 3 of 6 | 18.8 |
| model, with content | 15.1 | 40.8 | +1.5 | 5 of 6 | 61.3 |

## Calibration: what a harness score is worth in my ratings

Rows are ranges of the harness score of single responses. The model columns give
E[my rating, 0-100] averaged over all responses in the range (posterior mean and
95% interval). The last two columns use only the responses I rated: the model's
value for those same responses, and my actual mean rating.

| harness | responses | model (one factor) | model (with content) | model (with content), rated only | my ratings (n) |
|---|---|---|---|---|---|
| 0 | 964 | 18.2 [15.2, 21.2] | 18.2 [11.9, 27.4] | 13.3 [11.2, 15.7] | 3.8 (91) |
| (0, 50) | 451 | 17.6 [14.2, 21.4] | 17.2 [10.6, 28.3] | 9.8 [7.3, 12.7] | 5.1 (34) |
| [50, 80) | 97 | 27.4 [23.3, 31.4] | 25.9 [18.1, 37.4] | 33.0 [26.7, 39.3] | 25.0 (12) |
| [80, 90) | 325 | 29.1 [25.5, 33.0] | 30.1 [21.6, 40.4] | 26.7 [22.9, 30.6] | 30.0 (25) |
| [90, 100) | 510 | 36.4 [31.7, 41.6] | 42.1 [29.9, 54.0] | 47.0 [42.2, 51.8] | 54.8 (47) |
| 100 | 826 | 54.0 [48.7, 59.0] | 54.9 [42.3, 66.1] | 53.9 [49.9, 58.0] | 61.3 (93) |

## The content term

zeta is the part of a system's quality that I see and the scorers don't, in units
of my rating noise. Across systems, zeta ~ N(mu_zeta + rho theta, tau_zeta^2).

- rho = 0.8 [-0.2, 1.6]
- mu_zeta = -0.7 [-2.2, 0.7]
- tau_zeta = 0.6 [0.3, 1.1]
- sigma (response-level spread of q) = 0.3 [0.2, 0.4]

| system | theta | zeta |
|---|---|---|
| base05-zeroshot | -0.3 [-1.3, 0.8] | -1.0 [-2.0, -0.0] |
| sft05-all | 0.2 [-0.9, 1.3] | -1.1 [-2.1, -0.2] |
| base-fewshot | 0.1 [-0.9, 1.2] | -0.8 [-1.7, 0.2] |
| sala-mixed | 0.8 [-0.2, 2.0] | -0.7 [-1.7, 0.2] |
| salamandra-2b | 0.8 [-0.2, 2.0] | -0.4 [-1.3, 0.6] |
| gpt-oss-120b | 1.2 [0.2, 2.4] | 1.0 [-0.0, 1.9] |

## Scorer parameters (model with content)

x* = a + lambda q + noise with sd psi. psi is fixed at 1 for the probit scorers.
lambda / psi is the signal-to-noise while the scorer isn't stuck at 0 or 1.
'seen' counts the responses it reports on; the last two columns are the shares
of those at 0 and at 1.

| scorer | type | seen | a | lambda | psi | lambda / psi | at 0 | at 1 |
|---|---|---|---|---|---|---|---|---|
| language | probit | 2479 | 1.86 | 0.99 | 1.00 | 0.99 | 0.04 | 0.96 |
| lexical_purity | Tobit | 1101 | 1.87 | 0.96 | 0.56 | 1.72 | 0.02 | 0.85 |
| lexicon | Tobit | 2494 | 0.75 | 1.03 | 0.55 | 1.90 | 0.12 | 0.56 |
| agreement | Tobit | 2143 | 1.20 | 0.25 | 0.38 | 0.66 | 0.00 | 0.75 |
| complete | probit | 1161 | 1.94 | 1.04 | 1.00 | 1.04 | 0.05 | 0.95 |
| no_loop | probit | 2751 | 1.50 | 1.43 | 1.00 | 1.43 | 0.08 | 0.92 |
| constraints | Tobit | 1501 | 0.75 | 0.77 | 0.93 | 0.82 | 0.15 | 0.56 |
| contains_answer | probit | 627 | -1.95 | 2.03 | 1.00 | 2.03 | 0.57 | 0.43 |
| chrf | Tobit | 665 | 0.26 | 0.49 | 0.15 | 3.18 | 0.00 | 0.14 |
| json_valid | Tobit | 285 | 1.71 | 0.13 | 1.36 | 0.09 | 0.08 | 0.76 |
| non_empty | probit | 3135 | 1.82 | 0.01 | 1.00 | 0.01 | 0.03 | 0.97 |

## Where each scorer is informative

Fisher information about q in one reading of each scorer (posterior median),
at the mean q of three rated systems. q is centred at the mean response; one unit
of q is one sd of my rating noise. For comparison, one of my ratings carries at
most 0.89.

| scorer | base05-zeroshot | sala-mixed | gpt-oss-120b |
|---|---|---|---|
| language | 0.22 | 0.03 | 0.01 |
| lexical_purity | 1.18 | 0.04 | 0.00 |
| lexicon | 3.34 | 1.37 | 0.48 |
| agreement | 0.31 | 0.19 | 0.14 |
| complete | 0.23 | 0.02 | 0.01 |
| no_loop | 0.77 | 0.06 | 0.01 |
| constraints | 0.56 | 0.44 | 0.37 |
| contains_answer | 0.23 | 2.56 | 2.22 |
| chrf | 9.74 | 10.10 | 9.51 |
| json_valid | 0.00 | 0.00 | 0.00 |
| non_empty | 0.00 | 0.00 | 0.00 |
| all scorers, average response | 6.63 | 4.20 | 3.13 |

## Posterior predictive checks

Fake data from the posterior (new q from theta + beta + noise, then new scorer
values and ratings). Each cell is the 95% range of the fake statistic. '!' marks
a real value outside it.

### Share of each scorer's readings at 0 and at 1

| scorer | at 0: seen | one factor | with content | at 1: seen | one factor | with content |
|---|---|---|---|---|---|---|
| language | 0.04 | [0.03, 0.05] | [0.03, 0.05] | 0.96 | [0.95, 0.97] | [0.95, 0.97] |
| lexical_purity | 0.02 | [0.01, 0.02] ! | [0.00, 0.02] | 0.85 | [0.84, 0.89] | [0.84, 0.89] |
| lexicon | 0.12 | [0.10, 0.12] ! | [0.10, 0.12] ! | 0.56 | [0.54, 0.58] | [0.54, 0.58] |
| agreement | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.75 | [0.73, 0.77] | [0.73, 0.77] |
| complete | 0.05 | [0.04, 0.07] | [0.04, 0.07] | 0.95 | [0.93, 0.96] | [0.93, 0.96] |
| no_loop | 0.08 | [0.06, 0.09] | [0.07, 0.09] | 0.92 | [0.91, 0.94] | [0.91, 0.93] |
| constraints | 0.15 | [0.13, 0.17] | [0.12, 0.17] | 0.56 | [0.53, 0.59] | [0.53, 0.60] |
| contains_answer | 0.57 | [0.52, 0.61] | [0.52, 0.61] | 0.43 | [0.39, 0.48] | [0.39, 0.48] |
| chrf | 0.00 | [0.02, 0.05] ! | [0.02, 0.05] ! | 0.14 | [0.08, 0.13] ! | [0.08, 0.13] ! |
| json_valid | 0.08 | [0.04, 0.12] | [0.04, 0.12] | 0.76 | [0.69, 0.83] | [0.69, 0.82] |
| non_empty | 0.03 | [0.02, 0.04] | [0.03, 0.04] | 0.97 | [0.96, 0.98] | [0.96, 0.97] |

### My rating distribution per rated system

Share of the 50 ratings at 1, 2, 3, 4, 5.

| system | model | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| base05-zeroshot | seen | 0.80 | 0.14 | 0.02 | 0.04 | 0.00 |
| | one factor | [0.64, 0.86] | [0.02, 0.20] | [0.00, 0.10] | [0.00, 0.12] | [0.00, 0.10] |
| | with content | [0.68, 0.92] | [0.02, 0.20] | [0.00, 0.08] | [0.00, 0.10] | [0.00, 0.06] |
| sft05-all | seen | 0.76 | 0.12 | 0.04 | 0.08 | 0.00 |
| | one factor | [0.50, 0.74] ! | [0.06, 0.24] | [0.00, 0.12] | [0.02, 0.18] | [0.02, 0.16] ! |
| | with content | [0.62, 0.88] | [0.04, 0.24] | [0.00, 0.12] | [0.00, 0.12] | [0.00, 0.08] |
| base-fewshot | seen | 0.68 | 0.14 | 0.06 | 0.06 | 0.06 |
| | one factor | [0.52, 0.76] | [0.04, 0.24] | [0.00, 0.12] | [0.02, 0.18] | [0.02, 0.16] |
| | with content | [0.54, 0.80] | [0.06, 0.26] | [0.00, 0.12] | [0.00, 0.16] | [0.00, 0.12] |
| sala-mixed | seen | 0.48 | 0.16 | 0.12 | 0.10 | 0.14 |
| | one factor | [0.26, 0.52] | [0.08, 0.30] | [0.00, 0.16] | [0.06, 0.26] | [0.12, 0.32] |
| | with content | [0.28, 0.62] | [0.08, 0.32] | [0.02, 0.16] | [0.04, 0.26] | [0.04, 0.24] |
| salamandra-2b | seen | 0.30 | 0.34 | 0.06 | 0.08 | 0.22 |
| | one factor | [0.26, 0.52] | [0.06, 0.30] ! | [0.00, 0.16] | [0.06, 0.28] | [0.12, 0.34] |
| | with content | [0.20, 0.50] | [0.10, 0.34] | [0.02, 0.20] | [0.06, 0.30] | [0.10, 0.32] |
| gpt-oss-120b | seen | 0.02 | 0.02 | 0.04 | 0.32 | 0.60 |
| | one factor | [0.12, 0.34] ! | [0.06, 0.28] ! | [0.00, 0.16] | [0.06, 0.30] ! | [0.26, 0.50] ! |
| | with content | [0.00, 0.12] | [0.02, 0.16] | [0.00, 0.14] | [0.08, 0.32] | [0.48, 0.80] |

### Harness mean per system (0-100), recomputed from replicated scorer values

| system | seen | one factor | with content |
|---|---|---|---|
| base-fewshot | 41.3 | [27.6, 40.3] ! | [27.3, 40.8] ! |
| base-zeroshot | 36.1 | [26.0, 38.7] | [25.8, 38.3] |
| base05-zeroshot | 22.3 | [14.7, 24.0] | [15.5, 25.3] |
| gpt-oss-120b | 90.4 | [79.3, 90.1] ! | [76.3, 87.8] ! |
| gpt-oss-20b | 80.6 | [72.0, 85.0] | [72.1, 84.3] |
| qwen14b-base | 65.8 | [49.9, 64.1] ! | [50.4, 64.7] ! |
| qwen3.8-27b | 84.8 | [73.4, 85.8] | [73.3, 85.9] |
| qwen3b-base | 48.9 | [34.3, 49.1] | [34.2, 47.8] ! |
| qwen7b-base | 60.2 | [45.7, 60.9] | [44.4, 60.0] ! |
| sala-constraints | 68.4 | [61.0, 74.4] | [61.0, 74.4] |
| sala-fewshot | 70.0 | [61.1, 75.7] | [60.9, 75.9] |
| sala-mixed | 71.7 | [61.3, 75.1] | [61.4, 75.8] |
| salamandra-2b | 71.6 | [62.8, 77.8] | [62.8, 77.2] |
| salamandra-7b | 74.4 | [74.0, 86.0] | [73.9, 86.6] |
| sft-600 | 49.2 | [33.8, 48.4] ! | [34.5, 47.6] ! |
| sft05-3ep | 33.5 | [23.5, 35.5] | [24.2, 36.3] |
| sft05-600 | 25.4 | [20.7, 32.8] | [21.5, 33.0] |
| sft05-all | 35.5 | [29.2, 42.2] | [30.9, 44.2] |
| sft05-long | 31.4 | [24.3, 36.1] | [24.6, 36.8] |
