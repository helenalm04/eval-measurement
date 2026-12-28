# Sampler checks

Written by `scripts/check_model.py`; don't edit by hand. The recovery check and
the first SBC use the model with content, which has every update the one-factor
version has and more. The second SBC is for the GP over systems.

## Parameter recovery on data shaped like mine

I set every parameter to its posterior mean from a quick fit to my data, drew a
new q, and simulated ratings and scorer values with the same missing pattern as
my data. Then I fitted the model (4 chains, 1000 + 1000 sweeps). I did this for
3 simulated data sets. The counts add up over all of them. About
50% and 90% of true values should land inside the 50% and 90% intervals.
z is (posterior mean - truth) / posterior sd.

| parameters | values | inside 50% | inside 90% | mean z | mean abs. z | max R-hat |
|---|---|---|---|---|---|---|
| theta (systems) | 57 | 55 (96%) | 57 (100%) | +0.05 | 0.25 | 1.003 |
| beta (items) | 495 | 418 (84%) | 494 (100%) | -0.11 | 0.37 | 1.004 |
| cutpoints gamma_2..4 | 9 | 1 (11%) | 7 (78%) | +1.11 | 1.26 | 1.010 |
| a (scorer intercepts) | 33 | 30 (91%) | 33 (100%) | +0.10 | 0.37 | 1.001 |
| lambda (scorer slopes) | 33 | 3 (9%) | 11 (33%) | -2.15 | 2.45 | 1.023 |
| psi (Tobit scorers) | 18 | 10 (56%) | 18 (100%) | -0.19 | 0.59 | 1.016 |
| sigma | 3 | 0 (0%) | 0 (0%) | +2.68 | 2.68 | 1.022 |
| lambda x sigma (no overall scale) | 33 | 16 (48%) | 30 (91%) | +0.29 | 0.75 | 1.023 |
| zeta (rated systems) | 21 | 19 (90%) | 21 (100%) | -0.10 | 0.39 | 1.002 |
| system scores (0-100) | 57 | 38 (67%) | 52 (91%) | -0.21 | 0.58 | 1.008 |

System scores in the first data set (true, then posterior mean and 90% interval):

| system | rated | true | model |
|---|---|---|---|
| base-fewshot | yes | 14.5 | 10.3 [6.7, 14.2] |
| base-zeroshot |  | 13.2 | 12.4 [4.0, 25.2] |
| base05-zeroshot | yes | 6.0 | 3.8 [1.8, 6.2] |
| gpt-oss-120b | yes | 85.7 | 76.4 [70.5, 81.9] |
| gpt-oss-20b | yes | 70.6 | 67.4 [60.9, 73.5] |
| qwen14b-base |  | 34.1 | 30.9 [15.1, 50.3] |
| qwen3.8-27b |  | 63.6 | 61.8 [40.1, 80.6] |
| qwen3b-base |  | 20.0 | 18.8 [7.4, 33.8] |
| qwen7b-base |  | 31.3 | 33.8 [17.3, 53.4] |
| sala-constraints |  | 45.5 | 44.5 [25.4, 64.3] |
| sala-fewshot |  | 47.5 | 46.0 [27.2, 65.4] |
| sala-mixed | yes | 32.3 | 39.1 [32.6, 45.6] |
| salamandra-2b | yes | 40.2 | 44.8 [37.9, 51.5] |
| salamandra-7b |  | 64.8 | 59.9 [38.9, 78.6] |
| sft-600 |  | 19.8 | 17.1 [6.7, 32.2] |
| sft05-3ep |  | 12.0 | 9.7 [2.7, 21.1] |
| sft05-600 |  | 9.8 | 7.1 [1.8, 16.2] |
| sft05-all | yes | 9.6 | 11.9 [8.2, 16.1] |
| sft05-long |  | 12.2 | 9.6 [2.8, 21.0] |

Worst ESS among the system scores in the recovery fit: 588.

## Simulation-based calibration

Talts et al. (2018). 400 times: draw every parameter from the prior, simulate
a small data set (8 systems x 20 items, 4 systems rated on 10 items, 2 Tobit and
2 probit scorers, about 20% of scorer values missing), fit one chain (500
warm-up, 2000 draws, every 20th kept, so 100 draws), and
record how many draws fall below the true value. If the sampler draws from the
right posterior that rank is uniform on 0..100. The p-value is a chi-square
test of uniformity over 10 bins. With 16 tests, one p under 0.05 is
expected by chance.

Mean time per fit: 6.03 s.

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

## Simulation-based calibration, GP over systems

The same design for the model with a kernel over systems (docs/gp.md). Its
8 systems come in three families; systems 6 and 7 are unrated copies of the
rated 0 and 1, and 4 and 5 are a family with nothing rated. Every parameter,
eps and ell included, is drawn from its prior.

Talts et al. (2018). 400 times: draw every parameter from the prior, simulate
a small data set (8 systems x 20 items, 4 systems rated on 10 items, 2 Tobit and
2 probit scorers, about 20% of scorer values missing), fit one chain (500
warm-up, 2000 draws, every 20th kept, so 100 draws), and
record how many draws fall below the true value. If the sampler draws from the
right posterior that rank is uniform on 0..100. The p-value is a chi-square
test of uniformity over 10 bins. With 16 tests, one p under 0.05 is
expected by chance.

Mean time per fit: 5.85 s.

| quantity | chi-square p | mean rank / 100 |
|---|---|---|
| mu_theta | 0.789 | 0.478 |
| tau_theta | 0.363 | 0.516 |
| sigma | 0.011 | 0.496 |
| theta, rated system | 0.375 | 0.490 |
| theta, unrated system | 0.068 | 0.484 |
| gamma_2 | 0.954 | 0.499 |
| lambda, Tobit scorer | 0.338 | 0.517 |
| rho | 0.868 | 0.493 |
| mu_zeta | 0.534 | 0.492 |
| tau_zeta | 0.053 | 0.485 |
| eps | 0.704 | 0.513 |
| ell | 0.684 | 0.480 |
| zeta, rated system | 0.154 | 0.502 |
| score, rated system | 0.205 | 0.498 |
| score, unrated copy of a rated one | 0.202 | 0.502 |
| score, unrated, no rated relative | 0.901 | 0.500 |
