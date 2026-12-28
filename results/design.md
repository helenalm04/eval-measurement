# Which responses to rate: replaying my ratings

Written by `scripts/run_design.py`; don't edit by hand. Method in
`docs/design.md`.

Each run starts from the same 2 random ratings for each of my
7 rated systems (14 ratings), then reveals 14 more of my real ratings at a time:

- uniform: at random from the ones left;
- balanced: at random, but going round the systems so each has the same number;
- active: the batch that most reduces the model's (linearised) variance of the
  rated systems' scores, chosen from the fit after the previous batch.

After each batch the model is refitted (2 chains, 400 + 400 sweeps)
and predicts my mean rating on each system's 50 items: the revealed ratings as
they are, the others simulated from the posterior. The truth is my actual mean.
4 replicates, each with its own first ratings and random orders; within a
replicate every strategy shares the first ratings and the fit seeds.

## Mean absolute error over the 7 systems (0-100)

Mean over replicates, with the range over replicates in brackets. Columns are the
number of ratings revealed so far.

| strategy, model | 14 | 28 | 42 | 56 | 70 | 84 | 98 |
|---|---|---|---|---|---|---|---|
| uniform, GP | 10.3 (7.5-12.4) | 8.6 (6.1-11.5) | 6.5 (4.9-10.0) | 6.7 (5.4-8.3) | 5.2 (4.1-6.8) | 4.4 (3.1-5.7) | 4.5 (3.8-5.3) |
| balanced, GP | 10.3 (7.5-12.4) | 9.6 (7.6-11.0) | 7.5 (6.0-8.5) | 6.6 (5.0-8.4) | 6.4 (4.0-8.3) | 5.1 (4.5-5.7) | 5.1 (3.6-6.0) |
| active, GP | 10.3 (7.5-12.4) | 7.9 (6.4-9.3) | 8.5 (8.0-8.9) | 7.3 (6.4-8.5) | 6.2 (5.1-7.1) | 5.6 (5.2-6.4) | 4.9 (4.1-5.6) |
| balanced, with content | 10.8 (8.5-12.4) | 10.2 (8.8-11.3) | 7.7 (6.0-9.1) | 6.7 (5.4-8.6) | 6.4 (3.9-8.5) | 5.4 (4.6-6.1) | 5.2 (3.8-6.1) |
| active, with content | 10.8 (8.5-12.4) | 8.3 (7.7-9.3) | 8.4 (7.8-8.9) | 7.2 (6.1-8.2) | 5.7 (4.4-7.5) | 5.2 (4.3-6.5) | 4.8 (4.1-5.4) |

## Mean width of the 95% intervals

| strategy, model | 14 | 28 | 42 | 56 | 70 | 84 | 98 |
|---|---|---|---|---|---|---|---|
| uniform, GP | 42.3 | 30.2 | 26.3 | 22.9 | 21.2 | 19.8 | 18.1 |
| balanced, GP | 42.3 | 32.2 | 27.7 | 23.8 | 21.9 | 20.2 | 18.5 |
| active, GP | 42.3 | 28.0 | 23.3 | 19.6 | 17.9 | 15.8 | 13.9 |
| balanced, with content | 43.1 | 32.5 | 28.4 | 24.3 | 21.2 | 19.8 | 18.7 |
| active, with content | 43.1 | 29.3 | 24.1 | 20.6 | 17.9 | 15.7 | 14.9 |

## Intervals that contain my mean (systems x replicates)

| strategy, model | 14 | 28 | 42 | 56 | 70 | 84 | 98 |
|---|---|---|---|---|---|---|---|
| uniform, GP | 26/28 | 21/28 | 27/28 | 25/28 | 24/28 | 25/28 | 25/28 |
| balanced, GP | 26/28 | 23/28 | 24/28 | 24/28 | 23/28 | 25/28 | 25/28 |
| active, GP | 26/28 | 26/28 | 21/28 | 19/28 | 21/28 | 19/28 | 18/28 |
| balanced, with content | 25/28 | 23/28 | 23/28 | 24/28 | 24/28 | 25/28 | 25/28 |
| active, with content | 25/28 | 26/28 | 23/28 | 22/28 | 24/28 | 22/28 | 20/28 |

## Where the active designs put their 98 ratings

Mean number of ratings per system at the end, over replicates. 'balanced' has
14 each.

| strategy, model | base05-zeroshot | sft05-all | base-fewshot | sala-mixed | salamandra-2b | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|
| active, GP | 5.2 | 7.8 | 11.2 | 19.2 | 20.5 | 19.5 | 14.5 |
| active, with content | 5.5 | 7.2 | 10.5 | 19.8 | 21.2 | 19.2 | 14.5 |

## Error per system at the end

Mean absolute error of each system's prediction at 98 ratings, over
replicates.

| strategy, model | base05-zeroshot | sft05-all | base-fewshot | sala-mixed | salamandra-2b | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|
| uniform, GP | 2.6 | 4.5 | 2.9 | 2.2 | 8.3 | 8.5 | 2.7 |
| balanced, GP | 2.5 | 3.4 | 2.1 | 5.0 | 11.4 | 5.4 | 5.7 |
| active, GP | 1.4 | 4.3 | 6.6 | 9.5 | 8.4 | 3.8 | 0.6 |
| balanced, with content | 2.8 | 3.2 | 2.3 | 4.9 | 12.1 | 5.4 | 5.4 |
| active, with content | 1.6 | 1.9 | 4.8 | 10.9 | 9.5 | 4.2 | 0.7 |

The same errors with their sign (prediction minus my mean), averaged over
replicates. If the errors were noise these would be near 0 and change sign
between strategies.

| strategy, model | base05-zeroshot | sft05-all | base-fewshot | sala-mixed | salamandra-2b | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|
| uniform, GP | +1.3 | +0.9 | -0.8 | -2.2 | +8.3 | -6.0 | -2.6 |
| balanced, GP | +0.9 | +3.2 | +1.6 | +2.6 | +6.4 | +0.4 | -5.7 |
| active, GP | +0.0 | +4.3 | +6.6 | +9.5 | +8.4 | -1.3 | -0.0 |
| balanced, with content | +1.2 | +2.8 | +1.9 | +2.5 | +7.3 | -0.1 | -5.4 |
| active, with content | +0.4 | +1.9 | +4.8 | +10.9 | +9.5 | -4.2 | -0.1 |
