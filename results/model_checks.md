# Sampler checks

Written by `scripts/check_model.py`; don't edit by hand. Both checks use the
model with content, which has every update the other version has and more.

## Parameter recovery on data shaped like mine

I set every parameter to its posterior mean from a quick fit to my data, drew a
new q, and simulated ratings and scorer values with the same missing pattern as
my data. Then I fitted the model (4 chains, 1000 + 1000 sweeps). I did this for
3 simulated data sets. The counts add up over all of them. About
50% and 90% of true values should land inside the 50% and 90% intervals.
z is (posterior mean - truth) / posterior sd.

| parameters | values | inside 50% | inside 90% | mean z | mean abs. z | max R-hat |
|---|---|---|---|---|---|---|
| theta (systems) | 57 | 57 (100%) | 57 (100%) | +0.13 | 0.24 | 1.004 |
| beta (items) | 495 | 410 (83%) | 492 (99%) | -0.12 | 0.39 | 1.007 |
| cutpoints gamma_2..4 | 9 | 5 (56%) | 7 (78%) | +0.54 | 0.77 | 1.021 |
| a (scorer intercepts) | 33 | 27 (82%) | 32 (97%) | +0.16 | 0.37 | 1.003 |
| lambda (scorer slopes) | 33 | 3 (9%) | 13 (39%) | -1.82 | 2.09 | 1.050 |
| psi (Tobit scorers) | 18 | 7 (39%) | 15 (83%) | -0.13 | 1.16 | 1.024 |
| sigma | 3 | 0 (0%) | 0 (0%) | +2.13 | 2.13 | 1.031 |
| lambda x sigma (no overall scale) | 33 | 16 (48%) | 32 (97%) | +0.09 | 0.62 | 1.050 |
| zeta (rated systems) | 18 | 16 (89%) | 18 (100%) | -0.24 | 0.39 | 1.003 |
| system scores (0-100) | 57 | 44 (77%) | 51 (89%) | -0.14 | 0.45 | 1.007 |

System scores in the first data set (true, then posterior mean and 90% interval):

| system | rated | true | model |
|---|---|---|---|
| base-fewshot | yes | 14.3 | 10.8 [7.1, 15.0] |
| base-zeroshot |  | 13.5 | 16.6 [3.7, 38.7] |
| base05-zeroshot | yes | 5.9 | 10.3 [6.5, 14.8] |
| gpt-oss-120b | yes | 85.2 | 74.7 [67.9, 80.9] |
| gpt-oss-20b |  | 59.2 | 52.2 [22.1, 82.3] |
| qwen14b-base |  | 32.3 | 32.5 [10.9, 60.6] |
| qwen3.8-27b |  | 60.3 | 56.8 [25.9, 85.3] |
| qwen3b-base |  | 20.2 | 22.2 [5.6, 46.8] |
| qwen7b-base |  | 29.5 | 30.5 [10.2, 58.1] |
| sala-constraints |  | 42.5 | 43.8 [16.3, 72.9] |
| sala-fewshot |  | 45.2 | 43.1 [15.5, 72.2] |
| sala-mixed | yes | 31.8 | 31.5 [24.7, 38.5] |
| salamandra-2b | yes | 40.2 | 47.8 [40.5, 55.2] |
| salamandra-7b |  | 61.3 | 54.6 [23.6, 83.5] |
| sft-600 |  | 19.1 | 20.5 [4.9, 44.6] |
| sft05-3ep |  | 12.1 | 13.9 [2.5, 34.6] |
| sft05-600 |  | 9.9 | 12.0 [1.9, 31.0] |
| sft05-all | yes | 9.6 | 8.1 [4.8, 12.1] |
| sft05-long |  | 12.3 | 13.8 [2.6, 34.7] |

Worst ESS among the system scores in the recovery fit: 1042.

## Simulation-based calibration

Talts et al. (2018). 400 times: draw every parameter from the prior, simulate
a small data set (8 systems x 20 items, 4 systems rated on 10 items, 2 Tobit and
2 probit scorers, about 20% of scorer values missing), fit one chain (500
warm-up, 2000 draws, every 20th kept, so 100 draws), and
record how many draws fall below the true value. If the sampler draws from the
right posterior that rank is uniform on 0..100. The p-value is a chi-square
test of uniformity over 10 bins. With 16 tests, one p under 0.05 is
expected by chance.

Mean time per fit: 2.79 s.

| quantity | chi-square p | mean rank / 100 |
|---|---|---|
| mu_theta | 0.509 | 0.521 |
| tau_theta | 0.319 | 0.501 |
| sigma | 0.745 | 0.498 |
| tau_beta | 0.087 | 0.474 |
| theta, rated system | 0.534 | 0.522 |
| theta, unrated system | 0.891 | 0.525 |
| beta, first item | 0.960 | 0.495 |
| gamma_2 | 0.616 | 0.491 |
| gamma_4 | 0.415 | 0.500 |
| a, Tobit scorer | 0.674 | 0.500 |
| lambda, Tobit scorer | 0.663 | 0.516 |
| psi, Tobit scorer | 0.272 | 0.523 |
| lambda, probit scorer | 0.410 | 0.513 |
| rho | 0.663 | 0.491 |
| tau_zeta | 0.243 | 0.475 |
| score, unrated system | 0.249 | 0.533 |
