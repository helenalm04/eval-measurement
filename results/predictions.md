# Predictions for the systems I haven't rated

Written by `scripts/predict_unrated.py` on 2026-10-04, before I
rated any of these systems. Each number is a prediction of my mean rating (0-100)
on the same 50 items I rated for the other six systems.

- harness: the harness mean on those items, x 100;
- isotonic and ridge: the two baselines from the leave-one-system-out test, now
  fitted on all 300 ratings;
- model: 95% predictive interval for the mean of 50 ratings, so it includes my
  rating noise.

The leave-one-system-out test suggests every method will be too low for a strong
system, because only one of the six systems I rated is strong.

| system | harness | isotonic | ridge | model, one factor | model, with content |
|---|---|---|---|---|---|
| qwen3.8-27b | 81.7 | 50.2 | 51.3 | 50.9 [40.0, 61.5] | 58.7 [20.5, 89.5] |
| gpt-oss-20b | 79.4 | 43.7 | 49.6 | 49.4 [39.0, 60.5] | 57.4 [19.5, 89.5] |
| sala-constraints | 71.9 | 37.3 | 38.2 | 40.0 [30.0, 50.5] | 45.2 [13.5, 81.0] |
| salamandra-7b | 71.5 | 39.7 | 42.2 | 51.0 [40.0, 61.5] | 60.0 [20.5, 91.0] |
| sala-fewshot | 70.0 | 37.9 | 39.5 | 41.1 [31.0, 51.5] | 46.6 [14.5, 81.0] |
| qwen14b-base | 68.1 | 36.7 | 40.7 | 33.5 [24.0, 43.0] | 35.2 [9.5, 70.5] |
| qwen7b-base | 62.7 | 36.7 | 38.2 | 30.7 [21.5, 40.5] | 31.9 [7.5, 67.0] |
| sft-600 | 53.0 | 26.3 | 26.3 | 24.3 [16.0, 33.5] | 23.4 [4.0, 57.5] |
| qwen3b-base | 45.2 | 22.7 | 25.0 | 23.9 [15.5, 32.5] | 23.0 [4.0, 57.0] |
| sft05-long | 40.4 | 19.2 | 19.7 | 18.8 [11.5, 27.0] | 16.5 [2.0, 46.5] |
| base-zeroshot | 40.4 | 21.9 | 23.7 | 20.0 [12.5, 28.5] | 17.2 [2.0, 49.0] |
| sft05-3ep | 38.6 | 21.1 | 19.9 | 18.0 [10.5, 26.0] | 15.9 [1.5, 46.5] |
| sft05-600 | 34.6 | 18.2 | 17.6 | 16.9 [9.5, 25.0] | 14.4 [1.0, 44.0] |
