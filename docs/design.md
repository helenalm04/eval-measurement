# Which responses to rate

[`docs/ppi.md`](ppi.md) asks how many ratings I need. This page asks which ones. A
rating is worth more for some responses than others: an answer the model already knows
I'd give a 1 tells it little, and so does a fifth rating of a system it has pinned down
while its sibling is still a guess. With the kernel over systems from
[`docs/gp.md`](gp.md), that second effect gets larger, because one system's ratings now
inform its relatives.

The design is greedy and Bayesian: approximate the posterior by a Gaussian, ask which
rating would shrink the leaderboard's variance most, and repeat. I test it by replaying
my own ratings: start from a few, reveal more of the 350 I actually made in the order
each strategy asks for, and see how fast each one gets close to my real means.

Code: `src/evalmeasure/active.py`; the replay is `scripts/run_design.py`, which writes
[`results/design.md`](../results/design.md).

## 1. A Gaussian picture of the posterior

The leaderboard number of system $s$ is its expected rating over the items,
$S_s = \frac{1}{|I|}\sum_i 25\sum_j \Phi(q_{si} + \zeta_s - \gamma_j)$. Write
$\psi_s = \theta_s + \zeta_s$ for the system's level on my scale and
$c_{si} = q_{si} - \theta_s$ for the response's offset from it, so the latent rating is
$y^* = \psi_s + c_{si} + \eta$.

From the posterior draws of a fit I take:

- **the covariance $\Sigma$ of $\psi$** across all systems. With the kernel, this has
  off-diagonal terms between relatives; for unrated systems it's mostly the
  $\tau_\zeta$ uncertainty.
- **a weight $w_r$ for each response**, the precision with which one rating of it would
  measure $\psi_s$. A rating has Fisher information $I_r$ about its latent mean
  (section 5 of `docs/model.md`), averaged over the posterior; the offset $c_r$ is
  uncertain too, with variance $V_r$. Treating both as Gaussian noise,
  $w_r = 1 / (1/I_r + V_r)$. $I_r$ is large when $q_r + \zeta_s$ sits among the
  cutpoints and small when the rating is sure to be a 1 or a 5.
- **a slope $J_s = \partial S_s / \partial \psi_s$**, averaged the same way. It is
  small for a system near the floor or the ceiling, where moving $\psi$ barely moves
  the score.

## 2. The greedy design

Linearised, the leaderboard's variance is $\sum_s t_s J_s^2 \Sigma_{ss}$, where $t_s$
says which systems I care about. One rating of response $r$, of system $s$, is a
Gaussian reading of $\psi_s$ with precision $w_r$, so the covariance after it is a
rank-one update,

$$\Sigma' = \Sigma - \frac{w_r\, \Sigma_{\cdot s}\Sigma_{s \cdot}}{1 + w_r \Sigma_{ss}},
\qquad \text{reduction} = \frac{w_r \sum_t t_t J_t^2 \Sigma_{ts}^2}{1 + w_r\Sigma_{ss}}.$$

The reduction counts every system $t$ that is correlated with $s$, which is how rating
one variant of a base model pays off for the others. I pick the response with the
largest reduction, update $\Sigma$, and repeat for the whole batch. In a linear Gaussian
model the posterior covariance doesn't depend on the values observed, so a batch can be
planned before any of it is rated. Between batches I refit the real model, and that is
where the actual ratings come in. This is A-optimal design (minimising the trace of a
weighted covariance) done greedily.

What it leaves out: a rating also tells the model about the cutpoints, the item's
difficulty and the scorers, and the Gaussian picture ignores that. It also ignores
that $c_r$ is shared between systems through the item. Both make the design a little
myopic. The refit after each batch corrects the posterior, not the choice already made.

## 3. Replaying my ratings

I can only check a design against ratings I actually have, so the replay picks from my
350: 50 items for each of 7 systems. Every run starts from the same 2 random ratings per
system (14 in total) and then reveals 14 more at a time, up to 98:

- **uniform**: at random from the ones not yet revealed;
- **balanced**: at random, but going round the systems, so each has the same number,
  which is what PPI assumes and what I did by hand;
- **active**: the greedy batch, from the fit after the previous batch, with $t_s = 1$
  for the seven rated systems and 0 for the others (those are the ones I can check).

After each batch I refit (2 chains, 400 + 400 sweeps) and predict my mean rating on
each system's 50 items: the ratings revealed so far as they are, the rest simulated
from the posterior. The truth is my actual mean over all 50. I run each strategy with
the GP model and the active and balanced ones with the content model too, to separate
what the kernel does from what the choice does. There are 4 replicates, each with its
own first ratings and random orders; inside a replicate every strategy gets the same
first ratings and the same MCMC seeds, so differences between strategies aren't MCMC
noise.

## 4. Results

From [`results/design.md`](../results/design.md).

![replay](../figures/design_replay.png)

Mean absolute error of the predicted 50-item means over the 7 systems, averaged over
the 4 replicates (0–100 scale):

| ratings revealed | 14 | 28 | 42 | 56 | 70 | 84 | 98 |
|---|---|---|---|---|---|---|---|
| uniform, GP | 10.3 | 8.6 | 6.5 | 6.7 | 5.2 | 4.4 | 4.5 |
| balanced, GP | 10.3 | 9.6 | 7.5 | 6.6 | 6.4 | 5.1 | 5.1 |
| active, GP | 10.3 | 7.9 | 8.5 | 7.3 | 6.2 | 5.6 | 4.9 |
| balanced, with content | 10.8 | 10.2 | 7.7 | 6.7 | 6.4 | 5.4 | 5.2 |
| active, with content | 10.8 | 8.3 | 8.4 | 7.2 | 5.7 | 5.2 | 4.8 |

And at 98 ratings, how wide the intervals are and how often they contain my mean:

| | mean width | intervals that contain my mean |
|---|---|---|
| uniform, GP | 18.1 | 25 of 28 |
| balanced, GP | 18.5 | 25 of 28 |
| active, GP | 13.9 | 18 of 28 |
| balanced, with content | 18.7 | 25 of 28 |
| active, with content | 14.9 | 20 of 28 |

**The active design does what it was built for, and that isn't what I wanted.** It
shrinks the model's own uncertainty fastest: at 98 ratings its intervals are a quarter
narrower than with random choices. But it isn't closer to my real means. It is a little
better after the first batch (7.9 against 8.6 and 9.6), then no better than uniform
random choice, and the ranges over replicates overlap throughout. And its intervals
stop covering: 18 of 28 at the end, where the random designs keep 25.

**Why.** The design rates what the model is unsure about and skips what it is sure
about. It spent its ratings on the middle of the leaderboard (about 20 each for
sala-mixed, salamandra-2b and gpt-oss-20b, 5 to 8 for the two 0.5B systems at the
floor) and, within a system, on items whose rating could go either way. What it left
unrated is what the model was confident about, and that is where the model is wrong in
a consistent direction: `docs/model.md` (section 8) shows its response-level calibration
is too flat, and a harness-100 answer can still be a 1 from me. The errors have a sign
to match:

| prediction minus my mean, at 98 ratings | base-fewshot | sala-mixed | salamandra-2b |
|---|---|---|---|
| uniform, GP | −0.8 | −2.2 | +8.3 |
| balanced, GP | +1.6 | +2.6 | +6.4 |
| active, GP | +6.6 | +9.5 | +8.4 |
| active, with content | +4.8 | +10.9 | +9.5 |

For the three mid-range systems it rated most, the active design over-predicts what it
left unrated, with both models. Random choices leave a representative remainder, so the
model's mistakes partly cancel. salamandra-2b is over-predicted by every strategy: the
model thinks its content is better than it is, however the ratings are chosen.

**The kernel hardly matters here.** Balanced with the GP and balanced with the content
model end within 0.1 points of each other. In this replay every system gets rated, so
there's no unrated relative for the kernel to help. Its gains in `docs/gp.md` are for
systems with no ratings at all, which a replay of my own ratings can't test.

## 5. What I take from it

Choosing ratings by the model's uncertainty is only as good as the model, and its
intervals inherit the model's mistakes. For estimating a system's score, random choices
are safer, and PPI (`docs/ppi.md`) is built on them for that reason. Where the model
helps is in deciding *how many* ratings each system needs (more for the middle of the
leaderboard, fewer at the floor), not in choosing *which* answers.

The way to combine the two is in the literature: active statistical inference (Zrnic
and Candès, 2024) samples each response with a probability that follows the model's
uncertainty but never reaches 0, and weights each rating by one over that probability.
The estimate is then unbiased whatever the model gets wrong, and the model only affects
the variance. Li, Zrnic and Candès (2025) mix that with uniform sampling according to
how good the uncertainty scores turn out to be, which is exactly the failure above.
That is the next thing to try: the greedy scores from section 2 as sampling
probabilities, with the PPI estimators made inverse-probability weighted.

## 6. Limits of this test

- It can only choose among the 350 ratings I made, all on the same 50 items of 7
  systems, so it says nothing about choosing which *systems* to rate.
- 4 replicates. The error curves cross and their ranges overlap; the coverage gap
  (18 against 25 of 28) is the clearest result.
- The fits after each batch are short (2 chains, 400 + 400 sweeps), so some of the
  difference between neighbouring points is MCMC noise, shared between strategies
  within a replicate.
- The design's objective is the 165-item score, while the check is the 50-item mean;
  both move together with $\psi_s$, but they aren't the same number.

## References

- Chaloner, K. and Verdinelli, I. (1995). Bayesian experimental design: a review.
  *Statistical Science* 10.
- Zrnic, T. and Candès, E. J. (2024). Active statistical inference. *ICML*.
- Li, P., Zrnic, T. and Candès, E. J. (2025). Robust sampling for active statistical
  inference. *NeurIPS*.
