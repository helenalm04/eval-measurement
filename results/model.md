# Measurement model results

Written by `scripts/fit_model.py`; don't edit by hand. The model and every update
in the sampler are explained in `docs/model.md`. Sampler checks on simulated data
are in `results/model_checks.md`.

Data: 19 systems x 165 items = 3135 responses, 350 of them rated by me.

Two versions of the model. 'one factor': my rating and the scorers see the same
quality q. 'with content': my rating also sees a per-system term zeta.

## Sampler

4 chains, 1000 warm-up sweeps and 2000 kept sweeps each.

### one factor

131 s for 12000 sweeps (10.9 ms a sweep, run alongside the other fits). Cutpoint Metropolis acceptance 0.28, 0.26, 0.30, 0.30.

| parameters | how many | max R-hat | min bulk ESS | min tail ESS |
|---|---|---|---|---|
| theta (systems) | 19 | 1.001 | 3694 | 6508 |
| beta (items) | 165 | 1.002 | 1894 | 4263 |
| cutpoints gamma_2..4 | 3 | 1.002 | 809 | 1144 |
| a (scorer intercepts) | 11 | 1.004 | 943 | 1774 |
| lambda (scorer slopes) | 11 | 1.005 | 439 | 543 |
| psi (Tobit noise sd) | 6 | 1.004 | 631 | 1362 |
| sigma, tau_theta, tau_beta | 3 | 1.006 | 394 | 719 |
| mu_theta and bucket means | 7 | 1.001 | 5079 | 7172 |
| system scores (0-100) | 19 | 1.002 | 819 | 1736 |

### with content

132 s for 12000 sweeps (11.0 ms a sweep, run alongside the other fits). Cutpoint Metropolis acceptance 0.36, 0.31, 0.33, 0.27.

| parameters | how many | max R-hat | min bulk ESS | min tail ESS |
|---|---|---|---|---|
| theta (systems) | 19 | 1.000 | 5849 | 6697 |
| beta (items) | 165 | 1.004 | 2605 | 4565 |
| cutpoints gamma_2..4 | 3 | 1.002 | 896 | 1482 |
| a (scorer intercepts) | 11 | 1.001 | 2747 | 4186 |
| lambda (scorer slopes) | 11 | 1.014 | 389 | 1008 |
| psi (Tobit noise sd) | 6 | 1.005 | 680 | 1194 |
| sigma, tau_theta, tau_beta | 3 | 1.012 | 538 | 1229 |
| mu_theta and bucket means | 7 | 1.000 | 4635 | 6348 |
| system scores (0-100) | 19 | 1.002 | 1685 | 3307 |
| zeta (rated systems) | 7 | 1.001 | 3592 | 6045 |
| rho, mu_zeta, tau_zeta | 3 | 1.001 | 2748 | 4696 |

## Corrected leaderboard, all systems

Expected rating on my 0-100 scale over all 165 items, posterior mean and 95%
interval. 'harness' is the harness mean x 100 over the same items. 'mine' is my
mean rating on my 50 items, so it's a check, not the same target.

| system | rated | harness | model, one factor | model, with content | mine |
|---|---|---|---|---|---|
| gpt-oss-120b | yes | 90.4 | 63.0 [57.2, 68.7] | 84.2 [77.7, 89.8] | 86.5 |
| gpt-oss-20b | yes | 80.6 | 56.7 [51.1, 62.3] | 70.6 [62.5, 78.2] | 69.5 |
| salamandra-7b |  | 74.4 | 56.5 [50.6, 62.5] | 64.1 [29.2, 91.3] |  |
| qwen3.8-27b |  | 84.8 | 56.4 [50.7, 62.3] | 63.4 [27.8, 89.9] |  |
| sala-fewshot |  | 70.0 | 44.7 [39.5, 49.9] | 48.5 [17.0, 81.1] |  |
| sala-constraints |  | 68.4 | 43.5 [38.5, 48.7] | 46.6 [15.3, 79.3] |  |
| salamandra-2b | yes | 71.6 | 45.1 [40.3, 49.9] | 40.9 [32.6, 49.5] | 39.5 |
| qwen14b-base |  | 65.8 | 35.7 [31.2, 40.3] | 35.4 [10.1, 69.6] |  |
| qwen7b-base |  | 60.2 | 33.5 [29.2, 37.9] | 32.1 [8.9, 64.7] |  |
| sala-mixed | yes | 71.7 | 43.4 [38.7, 48.3] | 31.9 [24.1, 40.4] | 31.5 |
| qwen3b-base |  | 48.9 | 25.7 [21.9, 29.7] | 22.2 [4.6, 54.0] |  |
| sft-600 |  | 49.2 | 25.1 [21.2, 29.0] | 21.7 [4.3, 54.5] |  |
| base-zeroshot |  | 36.1 | 19.9 [16.4, 23.6] | 15.1 [2.1, 42.9] |  |
| base-fewshot | yes | 41.3 | 20.9 [17.6, 24.4] | 14.7 [9.5, 20.9] | 17.0 |
| sft05-long |  | 31.4 | 18.8 [15.2, 22.4] | 14.4 [2.1, 42.9] |  |
| sft05-3ep |  | 33.5 | 18.1 [14.7, 21.7] | 13.7 [1.8, 41.5] |  |
| sft05-600 |  | 25.4 | 16.5 [13.2, 20.0] | 11.9 [1.4, 37.7] |  |
| sft05-all | yes | 35.5 | 21.2 [17.5, 24.9] | 9.9 [5.9, 15.1] | 11.0 |
| base05-zeroshot | yes | 22.3 | 12.7 [9.9, 15.7] | 6.9 [3.6, 11.5] | 7.5 |

In-sample check on the rated systems, all on their 50 rated items. The model
columns predict the mean of my ratings there.

| system | harness | mine | model, one factor | model, with content |
|---|---|---|---|---|
| base05-zeroshot | 25.1 | 7.5 | 13.7 [7.5, 21.0] | 8.3 [2.5, 15.5] |
| sft05-all | 40.3 | 11.0 | 22.4 [14.5, 31.0] | 12.0 [5.5, 20.0] |
| base-fewshot | 47.2 | 17.0 | 22.3 [14.5, 30.5] | 16.8 [9.0, 26.0] |
| sala-mixed | 73.2 | 31.5 | 43.1 [33.5, 53.0] | 33.2 [22.5, 44.5] |
| salamandra-2b | 74.9 | 39.5 | 45.2 [35.5, 55.5] | 42.0 [30.5, 54.0] |
| gpt-oss-20b | 79.4 | 69.5 | 56.0 [46.0, 66.0] | 69.5 [58.0, 80.0] |
| gpt-oss-120b | 89.8 | 86.5 | 62.9 [52.5, 73.0] | 83.3 [73.5, 91.5] |

## Leave one system out

For each rated system I hide its 50 ratings, refit, and predict my mean rating on
those 50 items. Its scorer values stay in, like for a new system. The model's
interval is the 95% predictive interval for the mean of 50 new ratings, so it
includes my rating noise. The baselines have no interval:

- harness: the harness mean on those items, x 100;
- isotonic: an increasing map from harness score to my rating, fitted on the
  other rated systems' ratings;
- ridge: the PPI cross-fit predictor (ridge, alpha = 10, on scorer
  features), fitted on the other rated systems.

PPI itself can't take part: it needs ratings of the system it estimates.

| system | truth | harness | isotonic | ridge | model, one factor | model, with content |
|---|---|---|---|---|---|---|
| base05-zeroshot | 7.5 | 25.1 | 17.0 | 16.3 | 16.0 [9.0, 23.5] miss | 9.3 [0.0, 36.5] |
| sft05-all | 11.0 | 40.3 | 27.1 | 26.5 | 26.9 [18.0, 36.0] miss | 23.3 [4.0, 58.5] |
| base-fewshot | 17.0 | 47.2 | 28.7 | 36.5 | 24.4 [16.0, 33.0] | 19.4 [2.0, 53.5] |
| sala-mixed | 31.5 | 73.2 | 45.4 | 44.9 | 47.8 [37.5, 58.5] miss | 53.0 [22.5, 84.0] |
| salamandra-2b | 39.5 | 74.9 | 45.4 | 45.9 | 47.1 [36.5, 57.5] | 52.9 [19.0, 85.0] |
| gpt-oss-20b | 69.5 | 79.4 | 43.7 | 49.6 | 49.4 [38.5, 60.5] miss | 57.1 [20.0, 89.0] |
| gpt-oss-120b | 86.5 | 89.8 | 50.6 | 50.8 | 50.9 [40.5, 61.5] miss | 58.4 [24.5, 88.0] |

| method | mean abs. error | max abs. error | mean error (bias) | 95% interval covers | mean width |
|---|---|---|---|---|---|
| harness | 23.9 | 41.7 | +23.9 | - | - |
| isotonic | 17.0 | 35.9 | -0.6 | - | - |
| ridge | 17.0 | 35.7 | +1.1 | - | - |
| model, one factor | 15.9 | 35.6 | +0.0 | 2 of 7 | 19.2 |
| model, with content | 13.1 | 28.1 | +1.6 | 7 of 7 | 57.5 |

## Calibration: what a harness score is worth in my ratings

Rows are ranges of the harness score of single responses. The model columns give
E[my rating, 0-100] averaged over all responses in the range (posterior mean and
95% interval). The last two columns use only the responses I rated: the model's
value for those same responses, and my actual mean rating.

| harness | responses | model (one factor) | model (with content) | model (with content), rated only | my ratings (n) |
|---|---|---|---|---|---|
| 0 | 964 | 20.1 [17.1, 23.2] | 18.8 [13.2, 27.2] | 16.4 [14.3, 18.9] | 5.8 (99) |
| (0, 50) | 450 | 19.7 [16.0, 23.4] | 17.6 [11.0, 27.4] | 10.6 [8.2, 13.4] | 6.4 (35) |
| [50, 80) | 88 | 31.5 [27.4, 35.4] | 28.3 [20.7, 38.1] | 33.8 [27.2, 40.1] | 18.2 (11) |
| [80, 90) | 297 | 28.2 [24.5, 31.8] | 27.2 [19.6, 36.8] | 28.9 [25.3, 33.1] | 33.0 (28) |
| [90, 100) | 510 | 40.7 [36.3, 44.9] | 44.8 [35.7, 54.2] | 52.4 [48.1, 56.6] | 58.5 (62) |
| 100 | 826 | 58.4 [53.9, 62.8] | 57.6 [48.2, 65.9] | 59.2 [56.0, 62.5] | 65.9 (115) |

## The content term

zeta is the part of a system's quality that I see and the scorers don't, in units
of my rating noise. Across systems, zeta ~ N(mu_zeta + rho theta, tau_zeta^2).

- rho = 0.9 [0.0, 1.7]
- mu_zeta = -0.7 [-2.2, 0.8]
- tau_zeta = 0.6 [0.3, 1.0]
- sigma (response-level spread of q) = 0.3 [0.2, 0.4]

| system | theta | zeta |
|---|---|---|
| base05-zeroshot | -0.3 [-1.3, 0.7] | -1.0 [-1.9, -0.0] |
| sft05-all | 0.1 [-0.9, 1.2] | -1.1 [-2.0, -0.2] |
| base-fewshot | 0.0 [-0.9, 1.1] | -0.7 [-1.7, 0.2] |
| sala-mixed | 0.8 [-0.2, 1.9] | -0.6 [-1.6, 0.3] |
| salamandra-2b | 0.8 [-0.2, 1.9] | -0.3 [-1.3, 0.6] |
| gpt-oss-20b | 1.1 [0.1, 2.1] | 0.5 [-0.4, 1.4] |
| gpt-oss-120b | 1.2 [0.2, 2.3] | 1.0 [0.0, 2.0] |

## Scorer parameters (model with content)

x* = a + lambda q + noise with sd psi. psi is fixed at 1 for the probit scorers.
lambda / psi is the signal-to-noise while the scorer isn't stuck at 0 or 1.
'seen' counts the responses it reports on; the last two columns are the shares
of those at 0 and at 1.

| scorer | type | seen | a | lambda | psi | lambda / psi | at 0 | at 1 |
|---|---|---|---|---|---|---|---|---|
| language | probit | 2479 | 1.90 | 0.96 | 1.00 | 0.96 | 0.04 | 0.96 |
| lexical_purity | Tobit | 1101 | 1.91 | 0.92 | 0.55 | 1.67 | 0.02 | 0.85 |
| lexicon | Tobit | 2494 | 0.80 | 1.00 | 0.55 | 1.83 | 0.12 | 0.56 |
| agreement | Tobit | 2143 | 1.21 | 0.24 | 0.38 | 0.64 | 0.00 | 0.75 |
| complete | probit | 1161 | 1.98 | 1.00 | 1.00 | 1.00 | 0.05 | 0.95 |
| no_loop | probit | 2751 | 1.56 | 1.39 | 1.00 | 1.39 | 0.08 | 0.92 |
| constraints | Tobit | 1501 | 0.78 | 0.75 | 0.93 | 0.80 | 0.15 | 0.56 |
| contains_answer | probit | 627 | -1.92 | 2.02 | 1.00 | 2.02 | 0.57 | 0.43 |
| chrf | Tobit | 665 | 0.28 | 0.47 | 0.15 | 3.11 | 0.00 | 0.14 |
| json_valid | Tobit | 285 | 1.71 | 0.13 | 1.36 | 0.09 | 0.08 | 0.76 |
| non_empty | probit | 3135 | 1.82 | 0.01 | 1.00 | 0.01 | 0.03 | 0.97 |

## Where each scorer is informative

Fisher information about q in one reading of each scorer (posterior median),
at the mean q of four rated systems. q is centred at the mean response; one unit
of q is one sd of my rating noise. For comparison, one of my ratings carries at
most 0.90.

| scorer | base05-zeroshot | sala-mixed | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|
| language | 0.21 | 0.03 | 0.01 | 0.01 |
| lexical_purity | 1.13 | 0.03 | 0.01 | 0.00 |
| lexicon | 3.08 | 1.29 | 0.70 | 0.46 |
| agreement | 0.29 | 0.18 | 0.15 | 0.13 |
| complete | 0.20 | 0.02 | 0.01 | 0.01 |
| no_loop | 0.73 | 0.05 | 0.02 | 0.01 |
| constraints | 0.54 | 0.43 | 0.38 | 0.35 |
| contains_answer | 0.21 | 2.51 | 2.43 | 2.16 |
| chrf | 9.25 | 9.55 | 9.36 | 9.08 |
| json_valid | 0.00 | 0.00 | 0.00 | 0.00 |
| non_empty | 0.00 | 0.00 | 0.00 | 0.00 |
| all scorers, average response | 6.23 | 3.98 | 3.37 | 3.01 |

## Posterior predictive checks

Fake data from the posterior (new q from theta + beta + noise, then new scorer
values and ratings). Each cell is the 95% range of the fake statistic. '!' marks
a real value outside it.

### Share of each scorer's readings at 0 and at 1

| scorer | at 0: seen | one factor | with content | at 1: seen | one factor | with content |
|---|---|---|---|---|---|---|
| language | 0.04 | [0.03, 0.05] | [0.03, 0.05] | 0.96 | [0.95, 0.97] | [0.95, 0.97] |
| lexical_purity | 0.02 | [0.00, 0.02] | [0.00, 0.02] | 0.85 | [0.83, 0.89] | [0.84, 0.89] |
| lexicon | 0.12 | [0.09, 0.12] ! | [0.10, 0.12] ! | 0.56 | [0.54, 0.58] | [0.54, 0.58] |
| agreement | 0.00 | [0.00, 0.00] | [0.00, 0.00] | 0.75 | [0.72, 0.77] | [0.72, 0.78] |
| complete | 0.05 | [0.04, 0.07] | [0.03, 0.07] | 0.95 | [0.93, 0.96] | [0.93, 0.97] |
| no_loop | 0.08 | [0.06, 0.09] | [0.07, 0.09] | 0.92 | [0.91, 0.94] | [0.91, 0.93] |
| constraints | 0.15 | [0.12, 0.17] | [0.13, 0.17] | 0.56 | [0.53, 0.59] | [0.53, 0.60] |
| contains_answer | 0.57 | [0.52, 0.60] | [0.52, 0.60] | 0.43 | [0.40, 0.48] | [0.40, 0.48] |
| chrf | 0.00 | [0.02, 0.05] ! | [0.02, 0.05] ! | 0.14 | [0.08, 0.12] ! | [0.08, 0.13] ! |
| json_valid | 0.08 | [0.04, 0.12] | [0.04, 0.12] | 0.76 | [0.68, 0.82] | [0.69, 0.82] |
| non_empty | 0.03 | [0.03, 0.04] | [0.03, 0.04] | 0.97 | [0.96, 0.97] | [0.96, 0.97] |

### My rating distribution per rated system

Share of the 50 ratings at 1, 2, 3, 4, 5.

| system | model | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| base05-zeroshot | seen | 0.80 | 0.14 | 0.02 | 0.04 | 0.00 |
| | one factor | [0.64, 0.86] | [0.02, 0.20] | [0.00, 0.12] | [0.00, 0.14] | [0.00, 0.10] |
| | with content | [0.68, 0.92] | [0.02, 0.18] | [0.00, 0.10] | [0.00, 0.10] | [0.00, 0.06] |
| sft05-all | seen | 0.76 | 0.12 | 0.04 | 0.08 | 0.00 |
| | one factor | [0.48, 0.72] ! | [0.06, 0.22] | [0.00, 0.14] | [0.02, 0.18] | [0.02, 0.18] ! |
| | with content | [0.62, 0.88] | [0.04, 0.22] | [0.00, 0.12] | [0.00, 0.12] | [0.00, 0.08] |
| base-fewshot | seen | 0.68 | 0.14 | 0.06 | 0.06 | 0.06 |
| | one factor | [0.52, 0.76] | [0.04, 0.24] | [0.00, 0.14] | [0.02, 0.16] | [0.02, 0.16] |
| | with content | [0.50, 0.84] | [0.04, 0.26] | [0.00, 0.14] | [0.00, 0.14] | [0.00, 0.12] |
| sala-mixed | seen | 0.48 | 0.16 | 0.12 | 0.10 | 0.14 |
| | one factor | [0.24, 0.48] | [0.06, 0.28] | [0.02, 0.18] | [0.06, 0.26] | [0.14, 0.36] |
| | with content | [0.28, 0.58] | [0.08, 0.32] | [0.02, 0.20] | [0.04, 0.24] | [0.04, 0.22] |
| salamandra-2b | seen | 0.30 | 0.34 | 0.06 | 0.08 | 0.22 |
| | one factor | [0.24, 0.48] | [0.06, 0.26] ! | [0.02, 0.18] | [0.06, 0.26] | [0.14, 0.36] |
| | with content | [0.20, 0.48] | [0.08, 0.30] ! | [0.04, 0.22] | [0.06, 0.28] | [0.08, 0.30] |
| gpt-oss-20b | seen | 0.10 | 0.08 | 0.20 | 0.18 | 0.44 |
| | one factor | [0.12, 0.36] ! | [0.06, 0.26] | [0.02, 0.20] | [0.06, 0.28] | [0.22, 0.48] |
| | with content | [0.02, 0.18] | [0.04, 0.22] | [0.02, 0.22] | [0.10, 0.34] | [0.32, 0.60] |
| gpt-oss-120b | seen | 0.02 | 0.02 | 0.04 | 0.32 | 0.60 |
| | one factor | [0.10, 0.30] ! | [0.04, 0.24] ! | [0.02, 0.18] | [0.08, 0.30] ! | [0.28, 0.56] ! |
| | with content | [0.00, 0.10] | [0.00, 0.14] | [0.02, 0.16] | [0.08, 0.30] ! | [0.46, 0.80] |

### Harness mean per system (0-100), recomputed from replicated scorer values

| system | seen | one factor | with content |
|---|---|---|---|
| base-fewshot | 41.3 | [27.3, 40.1] ! | [28.3, 41.0] ! |
| base-zeroshot | 36.1 | [24.9, 38.2] | [25.5, 38.0] |
| base05-zeroshot | 22.3 | [13.9, 24.4] | [15.6, 24.5] |
| gpt-oss-120b | 90.4 | [79.5, 89.8] ! | [76.4, 87.6] ! |
| gpt-oss-20b | 80.6 | [73.9, 86.1] | [70.9, 84.9] |
| qwen14b-base | 65.8 | [50.6, 64.9] ! | [50.0, 63.9] ! |
| qwen3.8-27b | 84.8 | [73.8, 85.9] | [72.9, 85.5] |
| qwen3b-base | 48.9 | [34.6, 48.0] ! | [34.8, 48.0] ! |
| qwen7b-base | 60.2 | [46.9, 60.6] | [45.6, 60.4] |
| sala-constraints | 68.4 | [60.9, 75.2] | [60.7, 74.7] |
| sala-fewshot | 70.0 | [62.6, 75.9] | [60.6, 75.2] |
| sala-mixed | 71.7 | [60.8, 74.8] | [61.4, 75.6] |
| salamandra-2b | 71.6 | [62.6, 76.1] | [63.1, 75.9] |
| salamandra-7b | 74.4 | [74.1, 85.7] | [73.9, 85.6] |
| sft-600 | 49.2 | [33.4, 48.2] ! | [34.0, 48.3] ! |
| sft05-3ep | 33.5 | [23.3, 35.8] | [23.9, 36.2] |
| sft05-600 | 25.4 | [20.9, 31.9] | [21.6, 32.2] |
| sft05-all | 35.5 | [28.6, 41.7] | [30.4, 43.5] |
| sft05-long | 31.4 | [24.4, 36.7] | [24.4, 37.4] |
