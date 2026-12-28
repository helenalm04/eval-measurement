# GP over systems: results

Written by `scripts/fit_gp.py`; don't edit by hand. The model and its sampler
are in `docs/gp.md`. 'with content' is the model of `docs/model.md`, fitted
with the same seeds as in `results/model.md`, so its numbers are the same.

## Sampler

4 chains, 1000 warm-up sweeps and 2000 kept sweeps each; 78 s for 12000 sweeps, run alongside the other fits.

| parameters | how many | max R-hat | min bulk ESS | min tail ESS |
|---|---|---|---|---|
| theta (systems) | 19 | 1.002 | 3793 | 5063 |
| beta (items) | 165 | 1.002 | 2163 | 4380 |
| cutpoints gamma_2..4 | 3 | 1.006 | 724 | 1312 |
| a (scorer intercepts) | 11 | 1.001 | 2821 | 3971 |
| lambda (scorer slopes) | 11 | 1.014 | 459 | 754 |
| psi (Tobit noise sd) | 6 | 1.011 | 620 | 1165 |
| sigma, tau_theta, tau_beta | 3 | 1.010 | 509 | 982 |
| mu_theta and bucket means | 7 | 1.001 | 4580 | 5454 |
| system scores (0-100) | 19 | 1.003 | 1926 | 3505 |
| zeta (rated systems) | 7 | 1.003 | 3145 | 4820 |
| rho, mu_zeta, tau_zeta | 3 | 1.005 | 1705 | 3785 |
| eps, ell (kernel) | 2 | 1.018 | 480 | 983 |
| zeta (unrated systems) | 12 | 1.003 | 3324 | 4799 |

## The kernel

Posterior mean and 95% interval.

| parameter | prior | posterior |
|---|---|---|
| eps | Beta(1, 1): 0.5 [0.03, 0.98] | 0.4 [0.0, 0.9] |
| ell | log ell ~ N(0, 0.5^2): 1.1 [0.4, 2.7] | 1.3 [0.4, 2.9] |
| tau_zeta | IG(2, 0.5) on its square | 0.6 [0.3, 1.0] |
| rho | N(0, 1) | 0.7 [-0.3, 1.6] |
| mu_zeta | N(0, 1) | -0.6 [-2.1, 0.8] |

For comparison, the content model has tau_zeta = 0.6 [0.3, 1.0] and rho = 0.9 [0.0, 1.7].

What that kernel means for pairs of systems: the prior correlation of their
content terms.

| pair | sizes | correlation |
|---|---|---|
| base05-zeroshot, sft05-all | 0.5B, 0.5B | 0.6 [0.1, 1.0] |
| salamandra-2b, sala-mixed | 2B, 2B | 0.6 [0.1, 1.0] |
| base05-zeroshot, base-fewshot | 0.5B, 1.5B | 0.4 [0.0, 0.8] |
| base-fewshot, qwen7b-base | 1.5B, 7B | 0.3 [0.0, 0.7] |
| salamandra-2b, salamandra-7b | 2B, 7B | 0.3 [0.0, 0.8] |
| gpt-oss-20b, gpt-oss-120b | 21B, 117B | 0.2 [0.0, 0.7] |

## Leaderboard

Expected rating on my 0-100 scale over all 165 items, posterior mean and 95%
interval, and the interval's width. 'mine' is my mean rating on my 50 items.
'rated relatives' are the rated systems in the same family; '(variant)' marks
one with the same base model.

| system | harness | with content | width | GP over systems | width | mine | rated relatives |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 90.4 | 84.2 [77.7, 89.8] | 12.1 | 84.4 [77.9, 89.8] | 11.9 | 86.5 | rated |
| gpt-oss-20b | 80.6 | 70.6 [62.5, 78.2] | 15.7 | 71.0 [62.9, 78.3] | 15.4 | 69.5 | rated |
| qwen3.8-27b | 84.8 | 63.4 [27.8, 89.9] | 62.1 | 62.3 [23.5, 91.3] | 67.8 |  | - |
| salamandra-7b | 74.4 | 64.1 [29.2, 91.3] | 62.1 | 59.0 [24.8, 89.0] | 64.1 |  | sala-mixed, salamandra-2b |
| sala-fewshot | 70.0 | 48.5 [17.0, 81.1] | 64.1 | 39.6 [18.9, 68.0] | 49.1 |  | sala-mixed (variant), salamandra-2b (variant) |
| salamandra-2b | 71.6 | 40.9 [32.6, 49.5] | 16.9 | 39.5 [31.6, 47.9] | 16.3 | 39.5 | rated |
| sala-constraints | 68.4 | 46.6 [15.3, 79.3] | 64.0 | 38.1 [17.4, 65.5] | 48.1 |  | sala-mixed (variant), salamandra-2b (variant) |
| qwen14b-base | 65.8 | 35.4 [10.1, 69.6] | 59.5 | 37.2 [10.2, 72.1] | 62.0 |  | base05-zeroshot, sft05-all, base-fewshot |
| qwen7b-base | 60.2 | 32.1 [8.9, 64.7] | 55.8 | 33.5 [9.0, 68.5] | 59.5 |  | base05-zeroshot, sft05-all, base-fewshot |
| sala-mixed | 71.7 | 31.9 [24.1, 40.4] | 16.2 | 32.2 [24.5, 40.2] | 15.8 | 31.5 | rated |
| qwen3b-base | 48.9 | 22.2 [4.6, 54.0] | 49.4 | 22.4 [5.9, 49.9] | 44.0 |  | base05-zeroshot, sft05-all, base-fewshot |
| sft-600 | 49.2 | 21.7 [4.3, 54.5] | 50.2 | 20.0 [6.5, 41.8] | 35.3 |  | base05-zeroshot, sft05-all, base-fewshot (variant) |
| base-fewshot | 41.3 | 14.7 [9.5, 20.9] | 11.4 | 14.6 [9.5, 20.8] | 11.3 | 17.0 | rated |
| base-zeroshot | 36.1 | 15.1 [2.1, 42.9] | 40.8 | 14.4 [3.7, 34.2] | 30.5 |  | base05-zeroshot, sft05-all, base-fewshot (variant) |
| sft05-long | 31.4 | 14.4 [2.1, 42.9] | 40.8 | 11.9 [3.2, 29.3] | 26.0 |  | base05-zeroshot (variant), sft05-all (variant), base-fewshot |
| sft05-3ep | 33.5 | 13.7 [1.8, 41.5] | 39.7 | 11.2 [3.0, 28.1] | 25.1 |  | base05-zeroshot (variant), sft05-all (variant), base-fewshot |
| sft05-all | 35.5 | 9.9 [5.9, 15.1] | 9.2 | 10.5 [6.2, 15.7] | 9.4 | 11.0 | rated |
| sft05-600 | 25.4 | 11.9 [1.4, 37.7] | 36.3 | 9.8 [2.5, 24.6] | 22.1 |  | base05-zeroshot (variant), sft05-all (variant), base-fewshot |
| base05-zeroshot | 22.3 | 6.9 [3.6, 11.5] | 7.8 | 6.6 [3.5, 11.0] | 7.5 | 7.5 | rated |

Mean width over the unrated systems: 52.1 with content, 44.5 with the GP. Over the 7 that are variants of a rated base model: 48.0 and 33.8.

## Leave one system out

For each rated system I hide its 50 ratings, refit, and predict my mean rating
on those 50 items: the 95% predictive interval for the mean of 50 new ratings,
as in results/model.md. The content model's column is the same as there.

| system | mine | harness | with content | GP over systems |
|---|---|---|---|---|
| base05-zeroshot | 7.5 | 25.1 | 9.3 [0.0, 36.5] | 6.8 [0.0, 24.0] |
| sft05-all | 11.0 | 40.3 | 23.3 [4.0, 58.5] | 21.3 [6.0, 45.5] |
| base-fewshot | 17.0 | 47.2 | 19.4 [2.0, 53.5] | 19.2 [2.5, 51.0] |
| sala-mixed | 31.5 | 73.2 | 53.0 [22.5, 84.0] | 47.3 [21.0, 76.5] |
| salamandra-2b | 39.5 | 74.9 | 52.9 [19.0, 85.0] | 42.6 [17.0, 74.5] |
| gpt-oss-20b | 69.5 | 79.4 | 57.1 [20.0, 89.0] | 62.2 [22.5, 92.0] |
| gpt-oss-120b | 86.5 | 89.8 | 58.4 [24.5, 88.0] | 60.1 [24.5, 89.5] |

| model | mean abs. error | max abs. error | mean error | 95% interval covers | mean width |
|---|---|---|---|---|---|
| with content | 13.1 | 28.1 | +1.6 | 7 of 7 | 57.5 |
| GP over systems | 9.4 | 26.4 | -0.4 | 7 of 7 | 51.4 |

## Leave a whole group out

In leave-one-system-out the GP can lean on a held-out system's rated relatives.
Here I hide a whole group at once: both rated variants of one base model, or
both gpt-oss systems. The last column repeats the GP's leave-one-system-out
prediction for comparison.

| group | system | mine | with content | GP over systems | GP, only this one out |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | base05-zeroshot | 7.5 | 14.7 [0.0, 52.5] | 13.7 [0.5, 47.5] | 6.8 [0.0, 24.0] |
| Qwen2.5-0.5B | sft05-all | 11.0 | 25.5 [3.5, 66.5] | 24.5 [4.0, 58.5] | 21.3 [6.0, 45.5] |
| salamandra-2b | salamandra-2b | 39.5 | 59.2 [27.5, 87.0] | 58.2 [21.5, 89.5] | 42.6 [17.0, 74.5] |
| salamandra-2b | sala-mixed | 31.5 | 58.0 [25.5, 86.0] | 57.4 [21.0, 89.5] | 47.3 [21.0, 76.5] |
| gpt-oss | gpt-oss-20b | 69.5 | 41.9 [13.0, 75.5] | 39.8 [9.5, 77.5] | 62.2 [22.5, 92.0] |
| gpt-oss | gpt-oss-120b | 86.5 | 46.1 [14.0, 80.5] miss | 43.6 [10.5, 82.0] miss | 60.1 [24.5, 89.5] |
