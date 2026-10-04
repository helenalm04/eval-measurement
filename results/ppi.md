# PPI results

Written by `scripts/run_ppi.py`; don't edit by hand. Everything is on the 0-100
human scale (rating 1 = 0, 5 = 100; harness x 100). Methods are in `docs/ppi.md`.
Cross-fit predictor: ridge (alpha = 10) on scorer features, 10 folds
split by item, fitted on all 7 rated systems together.

## How well each predictor tracks my ratings

On the 50 rated items of each system. sd(Y) is what the classical estimate pays;
sd(Y - f) is what plain PPI pays. 'within' is the correlation inside buckets,
which is what the stratified estimators can use. Cross-fit means each prediction
comes from a model that never saw that item's ratings.

| system | mean Y | sd(Y) | harness: corr / within / sd(Y - f) | cross-fit: corr / within / sd(Y - f) |
|---|---|---|---|---|
| base05-zeroshot | 7.5 | 17.7 | 0.64 / 0.53 / 29.9 | 0.67 / 0.56 / 17.1 |
| sft05-all | 11.0 | 22.7 | 0.66 / 0.57 / 34.3 | 0.65 / 0.57 / 19.6 |
| base-fewshot | 17.0 | 30.1 | 0.61 / 0.54 / 34.9 | 0.73 / 0.62 / 20.9 |
| sala-mixed | 31.5 | 37.4 | 0.46 / 0.57 / 39.7 | 0.71 / 0.71 / 26.3 |
| salamandra-2b | 39.5 | 38.5 | 0.41 / 0.52 / 40.9 | 0.61 / 0.59 / 30.4 |
| gpt-oss-20b | 69.5 | 34.0 | 0.56 / 0.52 / 33.1 | 0.64 / 0.63 / 26.7 |
| gpt-oss-120b | 86.5 | 21.0 | 0.55 / 0.49 / 23.4 | 0.54 / 0.40 / 20.9 |

## Target (a): the 67 v1 items, design-based with FPC

Estimate and 95% interval, with the interval width under it. lambda is the PPI++ weight on f.

| system | classical | naive (harness) | PPI (harness) | PPI++ (harness) | PPI++ (cross-fit) |
|---|---|---|---|---|---|
| base05-zeroshot | 6.5 [5.1, 7.9]<br>w 2.8 | 24.3 [24.3, 24.3]<br>w 0.0 | 6.6 [3.1, 10.1]<br>w 7.0 | 6.5 [5.4, 7.7]<br>w 2.3, lambda 0.20 | 6.7 [5.6, 7.7]<br>w 2.1, lambda 0.31 |
| sft05-all | 10.2 [7.3, 13.2]<br>w 5.9 | 37.1 [37.1, 37.1]<br>w 0.0 | 8.9 [4.7, 13.1]<br>w 8.4 | 9.8 [7.6, 11.9]<br>w 4.3, lambda 0.36 | 9.6 [7.3, 11.9]<br>w 4.6, lambda 0.56 |
| base-fewshot | 16.0 [12.4, 19.6]<br>w 7.1 | 44.3 [44.3, 44.3]<br>w 0.0 | 13.2 [8.4, 18.0]<br>w 9.7 | 15.0 [12.1, 17.9]<br>w 5.8, lambda 0.35 | 15.5 [13.0, 18.0]<br>w 5.1, lambda 0.63 |
| sala-mixed | 31.9 [26.3, 37.5]<br>w 11.2 | 72.5 [72.5, 72.5]<br>w 0.0 | 32.1 [27.1, 37.0]<br>w 9.9 | 32.0 [27.6, 36.4]<br>w 8.8, lambda 0.61 | 33.3 [30.1, 36.5]<br>w 6.4, lambda 1.08 |
| salamandra-2b | 40.3 [34.4, 46.3]<br>w 11.9 | 72.1 [72.1, 72.1]<br>w 0.0 | 37.8 [32.7, 43.0]<br>w 10.4 | 38.7 [33.9, 43.6]<br>w 9.7, lambda 0.65 | 40.2 [36.1, 44.4]<br>w 8.3, lambda 1.08 |
| gpt-oss-20b | 69.3 [63.9, 74.7]<br>w 10.8 | 82.1 [82.1, 82.1]<br>w 0.0 | 72.0 [67.6, 76.4]<br>w 8.7 | 71.2 [67.1, 75.2]<br>w 8.2, lambda 0.70 | 72.1 [68.4, 75.8]<br>w 7.4, lambda 0.97 |
| gpt-oss-120b | 87.5 [85.6, 89.4]<br>w 3.8 | 90.8 [90.8, 90.8]<br>w 0.0 | 88.0 [84.9, 91.0]<br>w 6.1 | 87.6 [85.8, 89.4]<br>w 3.6, lambda 0.20 | 88.1 [86.3, 89.9]<br>w 3.6, lambda 0.22 |

## Target (b): items like the 165 v3 items (superpopulation)

Estimate and 95% interval, with the interval width under it. lambda is the PPI++ weight on f.

| system | classical | naive (harness) | PPI (harness) | PPI++ (harness) | PPI++ (cross-fit) |
|---|---|---|---|---|---|
| base05-zeroshot | 5.9 [2.5, 9.3]<br>w 6.9 | 22.3 [17.7, 26.8]<br>w 9.1 | 5.9 [-2.9, 14.6]<br>w 17.4 | 5.9 [2.9, 8.9]<br>w 6.1, lambda 0.16 | 6.2 [3.3, 9.2]<br>w 5.8, lambda 0.26 |
| sft05-all | 9.9 [3.9, 15.9]<br>w 12.0 | 35.5 [30.4, 40.6]<br>w 10.2 | 7.4 [-3.5, 18.2]<br>w 21.7 | 9.2 [4.3, 14.1]<br>w 9.8, lambda 0.26 | 9.4 [4.5, 14.4]<br>w 9.9, lambda 0.46 |
| base-fewshot | 15.9 [8.4, 23.5]<br>w 15.1 | 41.3 [35.5, 47.0]<br>w 11.4 | 9.2 [-2.2, 20.6]<br>w 22.8 | 13.9 [7.6, 20.2]<br>w 12.7, lambda 0.30 | 12.8 [7.1, 18.6]<br>w 11.5, lambda 0.55 |
| sala-mixed | 32.9 [21.9, 44.0]<br>w 22.1 | 71.7 [66.0, 77.4]<br>w 11.5 | 33.2 [21.7, 44.8]<br>w 23.1 | 33.1 [24.2, 42.0]<br>w 17.8, lambda 0.47 | 33.8 [26.3, 41.4]<br>w 15.1, lambda 0.84 |
| salamandra-2b | 41.4 [30.0, 52.9]<br>w 22.9 | 71.6 [65.9, 77.2]<br>w 11.3 | 40.5 [28.7, 52.3]<br>w 23.7 | 41.0 [31.5, 50.5]<br>w 19.0, lambda 0.48 | 41.9 [33.1, 50.8]<br>w 17.7, lambda 0.80 |
| gpt-oss-20b | 68.7 [58.3, 79.1]<br>w 20.8 | 80.6 [75.7, 85.5]<br>w 9.8 | 69.3 [59.7, 78.9]<br>w 19.1 | 69.0 [61.0, 77.0]<br>w 16.0, lambda 0.56 | 69.7 [62.1, 77.3]<br>w 15.2, lambda 0.78 |
| gpt-oss-120b | 87.9 [82.9, 92.8]<br>w 9.9 | 90.4 [86.9, 93.9]<br>w 7.0 | 86.6 [79.3, 94.0]<br>w 14.7 | 87.5 [83.1, 91.9]<br>w 8.7, lambda 0.28 | 88.5 [83.9, 93.1]<br>w 9.2, lambda 0.28 |

### What the harness is worth in human ratings

Extra ratings = n (Var_classical / Var - 1) with n = 50. A negative number means
that estimator is worse than just using the 50 ratings.

| system | PPI (harness) | PPI++ (harness) | PPI++ (cross-fit) |
|---|---|---|---|
| base05-zeroshot | -42 | +14 | +19 |
| sft05-all | -35 | +25 | +24 |
| base-fewshot | -28 | +21 | +36 |
| sala-mixed | -4 | +27 | +57 |
| salamandra-2b | -3 | +22 | +34 |
| gpt-oss-20b | +9 | +35 | +43 |
| gpt-oss-120b | -27 | +15 | +8 |

### Where the variance is

Target (b). Each cell: the bucket's share of the classical variance, then the
correlation between my ratings and the cross-fit f inside that bucket.
PPI++ gains most when the buckets carrying the variance are ones where f works.

| system | factual_qa | instruction_following | language_fidelity | structured_output | summarisation | translation |
|---|---|---|---|---|---|---|
| base05-zeroshot | 14% (0.99) | 21% (0.97) | 3% (0.76) | 39% (0.56) | 8% (0.39) | 14% (0.25) |
| sft05-all | 19% (1.00) | 61% (0.64) | 1% (0.79) | 11% (0.46) | 3% (0.50) | 5% (0.59) |
| base-fewshot | 80% (0.91) | 2% (0.04) | 1% (0.65) | 9% (0.33) | 2% (0.76) | 5% (0.08) |
| sala-mixed | 51% (0.99) | 6% (0.40) | 5% (-0.08) | 5% (0.50) | 9% (0.87) | 25% (0.79) |
| salamandra-2b | 44% (0.99) | 15% (-0.15) | 7% (-0.19) | 4% (0.27) | 7% (0.95) | 24% (0.82) |
| gpt-oss-20b | 41% (0.99) | 32% (0.66) | 3% (-0.63) | 0% (nan) | 7% (0.90) | 16% (0.59) |
| gpt-oss-120b | 12% (0.68) | 13% (0.13) | 9% (0.17) | 0% (nan) | 54% (0.89) | 12% (0.28) |

### Cross-fit: how much the fold split matters

Target (b), PPI++ with the cross-fit predictor, refitted with 20 different fold seeds.

| system | estimate range | width range |
|---|---|---|
| base05-zeroshot | 6.1 to 6.3 | 5.8 to 5.9 |
| sft05-all | 9.1 to 9.5 | 9.7 to 10.0 |
| base-fewshot | 12.5 to 13.0 | 11.4 to 12.0 |
| sala-mixed | 33.5 to 34.5 | 14.9 to 15.6 |
| salamandra-2b | 41.4 to 42.2 | 17.3 to 18.2 |
| gpt-oss-20b | 69.4 to 70.3 | 14.8 to 15.4 |
| gpt-oss-120b | 88.2 to 88.5 | 9.2 to 9.3 |

## Paired comparisons (first minus second, same items)

| pair | target | classical | naive (harness) | PPI++ (harness) | PPI++ (cross-fit) |
|---|---|---|---|---|---|
| sft05-all - base05-zeroshot | (a) v1 | 3.7 [0.7, 6.7] | 12.8 [12.8, 12.8] | 3.2 [1.0, 5.4] | 2.5 [0.2, 4.7] |
| sft05-all - base05-zeroshot | (b) v3 | 4.0 [-2.0, 9.9] | 13.2 [7.2, 19.2] | 3.3 [-1.5, 8.2] | 2.8 [-2.2, 7.9] |
| salamandra-2b - sala-mixed | (a) v1 | 8.4 [3.7, 13.1] | -0.3 [-0.3, -0.3] | 7.5 [3.2, 11.9] | 7.5 [3.3, 11.6] |
| salamandra-2b - sala-mixed | (b) v3 | 8.5 [-0.7, 17.6] | -0.1 [-5.6, 5.4] | 8.2 [-0.3, 16.7] | 8.3 [0.0, 16.5] |
| gpt-oss-120b - salamandra-2b | (a) v1 | 47.2 [41.1, 53.3] | 18.6 [18.6, 18.6] | 48.5 [42.8, 54.1] | 49.4 [44.4, 54.4] |
| gpt-oss-120b - salamandra-2b | (b) v3 | 46.4 [33.9, 59.0] | 18.8 [12.3, 25.4] | 46.3 [35.1, 57.5] | 47.5 [37.1, 58.0] |

## Exchangeability check: v1 items against the 98 items added in v3

Statistic: bucket-weighted mean harness score (0-100) on new items minus v1 items.
p-value from 9,999 within-bucket permutations of the new/v1 label. The same
permutations are used for every system, because the item is what gets shuffled.

| system | empty answers (of 165) | new - v1 | p |
|---|---|---|---|
| base-fewshot (rated) | 0 | -3.6 | 0.555 |
| base-zeroshot | 0 | -1.8 | 0.753 |
| base05-zeroshot (rated) | 0 | -0.5 | 0.912 |
| gpt-oss-120b (rated) | 2 | -2.7 | 0.478 |
| gpt-oss-20b (rated) | 8 | -3.6 | 0.502 |
| qwen14b-base | 0 | -4.9 | 0.440 |
| qwen3.8-27b | 0 | -3.2 | 0.475 |
| qwen3b-base | 0 | +6.7 | 0.264 |
| qwen7b-base | 0 | -5.7 | 0.393 |
| sala-constraints | 0 | -1.1 | 0.869 |
| sala-fewshot | 0 | +4.1 | 0.522 |
| sala-mixed (rated) | 0 | -0.0 | 0.997 |
| salamandra-2b (rated) | 0 | +2.7 | 0.653 |
| salamandra-7b | 0 | +2.3 | 0.695 |
| sft-600 | 0 | -4.0 | 0.508 |
| sft05-3ep | 0 | -0.7 | 0.896 |
| sft05-600 | 0 | -5.4 | 0.277 |
| sft05-all (rated) | 0 | +0.0 | 0.995 |
| sft05-long | 0 | -6.5 | 0.207 |
| mean of all 19 systems | | -1.5 | 0.559 |

0 of the 19 systems have p < 0.05 (about 1 expected by chance if nothing differs).

Per bucket, using the mean harness per item over all the systems:

| bucket | v1 items | new items | new - v1 | p |
|---|---|---|---|---|
| factual_qa | 12 | 23 | -3.8 | 0.620 |
| instruction_following | 15 | 25 | +10.1 | 0.051 |
| language_fidelity | 12 | 8 | -14.2 | 0.018 |
| structured_output | 8 | 7 | -5.4 | 0.516 |
| summarisation | 6 | 14 | +6.8 | 0.258 |
| translation | 14 | 21 | -8.1 | 0.057 |

Design sanity check: inside v1, rated minus unrated items (mean harness over the
systems, only buckets that have unrated items):
+2.5, p = 0.628.

## Interval width against the number of rated items

Target (b). Mean 95% width over 200 stratified subsamples of the 50 rated items
(the cross-fit predictor is refitted on each subsample's labels). Columns are
classical / PPI++ harness / PPI++ cross-fit.

| items rated | base05-zeroshot | sft05-all | base-fewshot | sala-mixed | salamandra-2b | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|
| 12 | 12.3 / 9.5 / 10.2 | 23.4 / 16.5 / 19.0 | 27.7 / 19.8 / 19.9 | 41.2 / 29.1 / 30.0 | 44.5 / 32.4 / 36.3 | 40.6 / 27.1 / 28.9 | 17.4 / 14.4 / 15.7 |
| 19 | 10.8 / 9.2 / 9.1 | 17.9 / 13.4 / 14.5 | 23.2 / 18.0 / 16.8 | 35.2 / 25.8 / 23.5 | 36.3 / 27.8 / 27.0 | 32.9 / 22.8 / 22.6 | 15.9 / 12.7 / 14.4 |
| 27 | 9.6 / 8.1 / 8.0 | 15.9 / 12.2 / 12.7 | 21.1 / 16.8 / 15.5 | 30.6 / 22.9 / 19.6 | 31.7 / 24.4 / 22.9 | 28.5 / 19.9 / 19.4 | 13.4 / 11.0 / 12.2 |
| 36 | 8.0 / 6.9 / 6.7 | 14.1 / 11.1 / 11.4 | 17.5 / 14.4 / 13.2 | 25.7 / 20.1 / 17.0 | 26.5 / 21.5 / 20.2 | 24.2 / 18.0 / 17.3 | 11.6 / 9.9 / 10.8 |
| 42 | 7.4 / 6.5 / 6.3 | 13.2 / 10.6 / 10.9 | 16.2 / 13.5 / 12.4 | 23.7 / 18.9 / 16.0 | 24.7 / 20.4 / 19.1 | 22.6 / 17.0 / 16.4 | 10.8 / 9.4 / 10.0 |
| 50 | 6.9 / 6.1 / 5.9 | 12.0 / 9.8 / 9.8 | 15.1 / 12.7 / 11.7 | 22.1 / 17.8 / 15.2 | 22.9 / 19.0 / 17.6 | 20.8 / 16.0 / 15.2 | 9.9 / 8.7 / 9.3 |

## Coverage check (semi-synthetic)

My 50 rated items stand in for the truth, so each system's true mean is known.
2000 draws per setting, nominal level 95%. 'finite' settings subsample the 50
without replacement and target their mean (with FPC). The 'superpopulation' setting
draws 50 rated and 115 unrated items with replacement from each bucket's rated
items, the same counts as the real target (b). 'in-sample fit' is the same ridge
as cross-fit but fitted on all of the draw's labels and then used to rectify those
same labels.

### finite, 25 of 50 rated

Coverage (mean width in brackets).

| method | base05-zeroshot | sft05-all | base-fewshot | sala-mixed | salamandra-2b | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|
| classical | 0.895 (8.7) | 0.917 (11.6) | 0.920 (13.7) | 0.944 (20.2) | 0.942 (21.0) | 0.941 (17.4) | 0.908 (9.7) |
| naive | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) |
| PPI | 0.942 (14.4) | 0.939 (18.1) | 0.940 (16.9) | 0.928 (19.1) | 0.940 (19.9) | 0.925 (18.0) | 0.897 (12.7) |
| PPI++ | 0.860 (7.2) | 0.898 (9.4) | 0.912 (11.4) | 0.912 (16.4) | 0.928 (17.6) | 0.901 (14.5) | 0.849 (8.0) |
| PPI++ cross-fit | 0.863 (7.3) | 0.911 (9.8) | 0.911 (11.0) | 0.925 (14.9) | 0.943 (17.4) | 0.906 (13.6) | 0.894 (8.9) |
| PPI++ in-sample fit | 0.844 (6.9) | 0.875 (9.0) | 0.899 (10.2) | 0.911 (13.4) | 0.925 (15.5) | 0.890 (11.8) | 0.864 (8.2) |

### finite, 12 of 50 rated

Coverage (mean width in brackets).

| method | base05-zeroshot | sft05-all | base-fewshot | sala-mixed | salamandra-2b | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|
| classical | 0.782 (14.3) | 0.790 (19.6) | 0.834 (22.8) | 0.887 (34.6) | 0.887 (36.3) | 0.878 (30.6) | 0.858 (15.7) |
| naive | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) | 0.000 (0.0) |
| PPI | 0.871 (25.0) | 0.882 (31.3) | 0.862 (30.2) | 0.874 (34.8) | 0.868 (35.6) | 0.808 (32.1) | 0.849 (22.3) |
| PPI++ | 0.636 (10.2) | 0.695 (14.1) | 0.749 (17.8) | 0.781 (27.0) | 0.807 (29.3) | 0.681 (22.1) | 0.649 (12.0) |
| PPI++ cross-fit | 0.679 (11.0) | 0.709 (16.1) | 0.740 (18.6) | 0.826 (28.3) | 0.819 (31.5) | 0.768 (23.2) | 0.778 (13.9) |
| PPI++ in-sample fit | 0.650 (9.9) | 0.634 (13.1) | 0.759 (15.9) | 0.803 (22.6) | 0.786 (25.5) | 0.716 (18.4) | 0.707 (12.7) |

### superpopulation, 50 rated + 115 unrated

Coverage (mean width in brackets).

| method | base05-zeroshot | sft05-all | base-fewshot | sala-mixed | salamandra-2b | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|
| classical | 0.929 (6.4) | 0.916 (11.1) | 0.918 (14.1) | 0.939 (20.6) | 0.938 (21.3) | 0.936 (19.3) | 0.925 (9.1) |
| naive | 0.000 (8.3) | 0.000 (11.4) | 0.000 (11.1) | 0.000 (11.4) | 0.000 (10.9) | 0.019 (10.2) | 0.634 (7.2) |
| PPI | 0.943 (16.5) | 0.944 (21.6) | 0.944 (21.6) | 0.945 (21.7) | 0.949 (22.2) | 0.945 (18.9) | 0.939 (14.2) |
| PPI++ | 0.913 (5.6) | 0.915 (9.2) | 0.916 (11.8) | 0.934 (16.6) | 0.930 (17.7) | 0.929 (15.1) | 0.909 (8.0) |
| PPI++ cross-fit | 0.903 (5.5) | 0.898 (9.5) | 0.906 (11.1) | 0.935 (14.5) | 0.928 (16.8) | 0.931 (14.5) | 0.918 (8.5) |
| PPI++ in-sample fit | 0.917 (5.4) | 0.904 (9.0) | 0.915 (10.6) | 0.945 (13.6) | 0.932 (15.4) | 0.936 (13.4) | 0.912 (8.3) |

## What this can't tell you

Nothing here says anything about the 13 systems I didn't rate. PPI needs human
ratings of the system being estimated to correct f; without them all that is left
is the naive harness mean and its bias is unknown. That needs a model across
systems.
