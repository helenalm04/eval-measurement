# Prediction-powered inference for system means

My harness gives every answer a score for free. My ratings cost time, and I only have
350 of them (50 items × 7 systems). The harness is also biased: on the weaker systems
it is about 30 points more generous than I am. So the question here is:

> Given 50 ratings per system and a cheap, biased score on every item, what is the
> best interval I can give for each system's mean human score? And how many ratings
> is the harness actually worth?

Prediction-powered inference (PPI) is designed for this. This page works through
everything I use from the start. The numbers come from `scripts/run_ppi.py`, and the full
tables are in [`results/ppi.md`](../results/ppi.md). The data and the harness are
described in [`data/README.md`](../data/README.md) (the harness code itself isn't public
yet).

Everything is on the human scale, 0 to 100: a rating of 1 is 0 and 5 is 100
(`rating_to_100`), and the harness score is multiplied by 100.

## 1. Setup

For one system, item $i$ has a human score $Y_i$ (only known if I rated it) and a
prediction $f_i$ (known for every item). The prediction can be the raw harness score or
something fitted from the scorers (section 7).

Items fall into six buckets $h$. In bucket $h$ I have $n_h$ rated items, with
$\bar y_h$, $\bar f_h$ their means, and $m_h$ unrated items with mean prediction
$\tilde f_h$. Bucket weights $w_h$ add up to 1.

## 2. Two targets

First I need to be clear about what I'm estimating, because the two choices give
different intervals and need different assumptions.

**(a) The 67 v1 items, as a fixed finite population.** The target is

$$\theta^{(a)} = \sum_h W_h \bar Y_{U_h}, \qquad W_h = N_h/67,$$

the mean human score over the actual v1 items $U_h$. This is design-based: the only
randomness is which items got rated, and `data/README.md` shows that inside each bucket that
was a simple random sample without replacement (SRSWOR) of known size. So nothing is
assumed about the items. The price is that the answer only covers those 67 items. Since
I rated 50 of 67, most of the uncertainty is already gone, and two buckets
(structured_output, summarisation) are complete, so they contribute no sampling error
at all.

**(b) "Items like these", a superpopulation per bucket.** Here each bucket has a
distribution $P_h$ of items, and the target is

$$\theta^{(b)} = \sum_h w_h\, \mathbb E_{P_h}[Y], \qquad w_h = M_h/165,$$

with $M_h$ the v3 bucket sizes, so the bucket mix is that of the full 165-item
benchmark. The rated items are treated as i.i.d. draws from $P_h$, and the unrated pool
is all the other v3 items in the bucket (17 unrated v1 items plus 98 items I wrote
later, 115 in total). This needs an assumption: inside a bucket, the items added in v3
are exchangeable with the v1 items. Section 8 tests the part of that which can be
tested.

Note that the classical estimate of (b) needs this assumption too, not only PPI. My
ratings are all on v1 items, so they only say something about v3 items if the two are
alike.

## 3. Classical and naive estimators

**Classical** ignores $f$:

$$\hat\theta_{\text{cl}} = \sum_h w_h \bar y_h.$$

Under (a), each $\bar y_h$ is the mean of an SRSWOR, so it is unbiased and

$$\operatorname{Var}(\hat\theta_{\text{cl}}) = \sum_h W_h^2 \Big(1 - \frac{n_h}{N_h}\Big)\frac{S_{y,h}^2}{n_h},$$

where $S^2_{y,h}$ is the variance of $Y$ over all $N_h$ items in the bucket (divisor
$N_h - 1$). The sample variance $s^2_{y,h}$ is unbiased for it under SRSWOR, so I plug
that in. The factor $1 - n_h/N_h$ is the finite-population correction (FPC). When I
rated a whole bucket, $n_h = N_h$ and that bucket adds zero variance, which is right:
I know its mean exactly.

Under (b) it's the same with no FPC, $\sum_h w_h^2 s^2_{y,h}/n_h$, because the items
themselves are random draws.

**Naive** uses only the harness: $\hat\theta_{\text{naive}} = \sum_h w_h \cdot
(\text{mean of } f \text{ over all target items in } h)$. Under (a) this is a known
number, so its standard error is zero. It has no noise at all, but it is off by the
harness's bias, which is the whole problem. Under (b) its standard error is just the
noise from having finitely many items.

## 4. PPI

Take one bucket and drop the $h$. Under (b), the labelled and unlabelled items are
independent samples from the same distribution. The PPI estimator (Angelopoulos et al.,
2023) is

$$\hat\theta_{\text{PPI}} = \underbrace{\tilde f}_{\text{prediction, many items}} + \underbrace{\frac1n\sum_{i=1}^n (Y_i - f_i)}_{\text{rectifier, rated items}}.$$

**Why it's unbiased.** $\mathbb E[\tilde f] = \mathbb E[f]$ and
$\mathbb E[\bar y - \bar f] = \mathbb E[Y] - \mathbb E[f]$, so the sum has mean
$\mathbb E[Y]$. Nothing about $f$ being good was used. The only condition is that $f$
is a fixed function, not fitted on these same labels (section 7), and that labelled and
unlabelled items come from the same distribution (section 8).

**Its variance.** The two parts use different items, so they are independent:

$$\operatorname{Var}(\hat\theta_{\text{PPI}}) = \frac{\sigma_f^2}{m} + \frac{\sigma^2_{Y-f}}{n}.$$

Compare with $\sigma_Y^2/n$ for classical. PPI wins when the rectifier $Y - f$ varies
less than $Y$ does, and $m$ is big. It is not automatically better. With my raw harness
it is worse for every system but one (gpt-oss-20b), because the harness is on a different
scale from my ratings: on base05-zeroshot $\operatorname{sd}(Y) = 17.7$ but
$\operatorname{sd}(Y - f) = 29.9$. The bias of the harness doesn't matter (the rectifier
removes it) but its extra spread does.

**Stratified.** Do this in each bucket and add up with the weights:
$\hat\theta = \sum_h w_h \hat\theta_h$, $\operatorname{Var} = \sum_h w_h^2
\operatorname{Var}(\hat\theta_h)$, since buckets are sampled independently.

**Under target (a).** Now the unrated v1 items are not random; they're the fixed rest of
the population and $f$ is known on all of them. Predicting each unrated item by $f_i$
and correcting by the mean rectifier gives, in bucket $h$,

$$\hat\theta_h = \frac1{N}\Big(\sum_{s} Y_i + \sum_{U\setminus s} f_i + (N-n)\,(\bar y - \bar f)\Big) = \bar y + (\bar F_U - \bar f),$$

where $\bar F_U$ is the mean of $f$ over all $N$ items. This is the difference
estimator from survey sampling. Writing $e_i = Y_i - f_i$, it equals $\bar e +
\bar F_U$, and $\bar F_U$ is a constant, so it's unbiased and its variance is the
SRSWOR variance of a mean of $e$:

$$\operatorname{Var}(\hat\theta_h) = \Big(1 - \frac nN\Big)\frac{S_e^2}{n}.$$

## 5. PPI++: tuning how much to trust f

Angelopoulos, Duchi and Zrnic (2023) add a weight $\lambda$:

$$\hat\theta_\lambda = \bar y + \lambda(\tilde f - \bar f) \quad\text{(b)}, \qquad \hat\theta_\lambda = \bar y + \lambda(\bar F_U - \bar f) \quad\text{(a)}.$$

$\lambda = 0$ is classical and $\lambda = 1$ is PPI. For any fixed $\lambda$ the
correction term has mean zero, so $\hat\theta_\lambda$ is unbiased for every $\lambda$.
That means I'm free to pick the $\lambda$ with the smallest variance.

**Optimal λ, one bucket, target (b).** With $\bar y, \bar f$ from the same $n$ items
and $\tilde f$ independent:

$$V(\lambda) = \frac{\sigma_Y^2}{n} - 2\lambda\frac{\sigma_{Yf}}{n} + \lambda^2\sigma_f^2\Big(\frac1n + \frac1m\Big).$$

It's a quadratic in $\lambda$, so setting $V'(\lambda) = 0$:

$$\lambda^\star = \frac{\sigma_{Yf}}{\sigma_f^2}\cdot\frac{m}{n+m}, \qquad V(\lambda^\star) = \frac{\sigma_Y^2}{n}\Big(1 - \rho^2\,\frac{m}{n+m}\Big),$$

with $\rho = \operatorname{corr}(Y, f)$. Since $\rho^2 \cdot m/(n+m) \ge 0$, this is never
worse than classical, whatever $f$ is. If $f$ is useless, $\lambda^\star \approx 0$
and I get the classical answer back.

**This is control variates.** In Monte Carlo, to estimate $\mathbb E[Y]$ when I also
simulate some $f$ whose mean $\mu_f$ I know, I use $\bar y - c(\bar f - \mu_f)$, and
the best $c$ is $\operatorname{Cov}(Y,f)/\operatorname{Var}(f)$, the regression slope
of $Y$ on $f$. The variance drops by the factor $1 - \rho^2$. PPI++ is the same thing,
except that $\mu_f$ isn't known exactly but estimated from the $m$ unrated items. The
noise in that estimate is where the $m/(n+m)$ comes from. Under target (a), $\bar F_U$
is known exactly, so it really is the textbook control variate (with an FPC on top),
and the optimal $\lambda$ is the plain slope.

**Stratified, one shared λ.** Summing over buckets, the variance is still a quadratic,
$V(\lambda) = A - 2\lambda B + \lambda^2 C$, with

| | target (a) | target (b) |
|---|---|---|
| $A$ | $\sum_h g_h S^2_{Y,h}$ | $\sum_h w_h^2 s^2_{Y,h}/n_h$ |
| $B$ | $\sum_h g_h S_{Yf,h}$ | $\sum_h w_h^2 s_{Yf,h}/n_h$ |
| $C$ | $\sum_h g_h S^2_{f,h}$ | $\sum_h w_h^2 (s^2_{f,h}/n_h + \tilde s^2_{f,h}/m_h)$ |

where $g_h = W_h^2(1 - n_h/N_h)/n_h$. So $\lambda^\star = B/C$ and
$V(\lambda^\star) = A - B^2/C \le A$. In the code (`ppi._terms`) these three numbers are
all that's needed: $A$ alone gives the classical variance, $\lambda = 1$ gives PPI, and
$B/C$ gives PPI++. A census bucket has $g_h = 0$ and drops out.

I use one $\lambda$ for all buckets. A separate $\lambda_h$ per bucket could do better
(see gpt-oss-120b in section 9), but it would rest on a covariance from 6 to 10 items,
which is too noisy. I also don't clip $\lambda$ to $[0, 1]$; it is just a regression
slope and can be above 1 when $f$ is compressed relative to $Y$.

Plugging in an estimated $\lambda$ makes the estimator slightly biased (order $1/n$)
and the variance estimate slightly optimistic, because $\lambda$ was chosen to make that
same estimate small. This is fine asymptotically, but I have 6 to 10 items per bucket,
and the coverage check in section 9 shows it.

## 6. Paired differences

To compare systems $a$ and $b$ on the same items, I apply everything above to
$D_i = Y_{a,i} - Y_{b,i}$ with prediction $f_{a,i} - f_{b,i}$. The rectifier is per item
($D_i - (f_{a,i} - f_{b,i})$), so anything that makes an item hard for both systems
cancels before any variance is computed.

## 7. A better f, and why it has to be cross-fitted

**The model.** PPI only gains if $f$ tracks $Y$ inside each bucket. The raw harness
does so only partly, because of its gate rule (any scorer under 0.5 caps the item) and
because its weights were set by hand. So I fit $f$: a ridge regression from these
features to $Y$:

- the harness and ungated harness scores,
- each of the 11 scorers, with NaN set to 0, plus a 0/1 column for "this scorer
  abstained", so an abstention gets its own level instead of looking like a score of 0,
- bucket indicators.

That's 29 columns for 350 ratings, so I standardise them and use a fixed ridge penalty
($\alpha = 10$) to keep the coefficients stable. Predictions are clipped to [0, 100].
I fixed $\alpha$ before looking at the PPI results; tuning it on the same labels would
reuse them. A quick look at $\alpha$ from 1 to 30 gave nearly the same out-of-fold
errors. I also tried isotonic regression on the harness alone. It fixes the overall
level but can't separate answers with the same harness score, which is what the
mid-strength systems need. The individual scorers can (for example, `contains_answer`
in factual QA).

The model is fitted on all seven rated systems pooled. A model per system would only have
50 points. Pooling assumes the scorer-to-rating link is roughly the same across systems,
and when it isn't, PPI stays valid; it just gains less. You can see this for
gpt-oss-120b: the pooled $f$ mostly learned from weaker systems and predicts it about
30 points too low (57.6 against my 86.5), which the rectifier fixes, but it tracks its
ratings less well than the raw harness does. It is the same for gpt-oss-20b, about 17
points too low.

**Why cross-fitting.** Section 4 needed $f$ to be fixed independently of the labels. If
I fit $f$ on my 350 ratings and then rectify with the same ratings, $f$ has partly
memorised them. The residuals $Y_i - f(X_i)$ on the training items are smaller than they
would be on new items, so the rectifier is biased toward zero and its variance is
underestimated. The intervals end up too narrow.

Cross-prediction-powered inference (Zrnic and Candès, 2024) fixes this. Split the rated
items into $K$ folds, fit $f^{(-k)}$ on all folds but $k$, and use it on fold $k$:

$$\hat\theta = \lambda\,\frac1m\sum_{j\,\text{unrated}} \bar f(X_j) + \frac1n\sum_{i\,\text{rated}} \big(Y_i - \lambda f^{(-k_i)}(X_i)\big),\qquad \bar f = \frac1K\sum_k f^{(-k)}.$$

Every rectifier term now uses a model that never saw that rating. I use $K = 10$.

**Folds by item, not by row.** The same item was rated for all seven systems, and the
item is what was sampled. If one system's rating of an item were in the training set
while another system's rating of the same item were being rectified, the model would
know something about that item (e.g. that I was harsh on it). So all ratings of an item
go in the same fold.

**What about leaving the system out?** Fitting $f$ without the target system's ratings
is not enough on its own: the other systems were rated on the same 50 items, so $f$
would still depend on the sample of items. Including the target system's ratings on
*other* items is fine; with item folds, that is still independent of the held-out
fold. Leaving the system out as well would tell me how the calibration transfers to
unrated systems, which is a separate question (see the end).

The fold split changes the answer a little. Over 20 fold seeds, the cross-fit PPI++
estimates move by at most about 1 point and the widths by under 1 point.

## 8. Is target (b) believable? The exchangeability check

Target (b) needs, inside each bucket, the 98 new items to look like a draw from the same
distribution as the v1 items. For PPI that means two things:

1. $\mathbb E[f]$ is the same on new and v1 items, so that $\tilde f$ estimates the
   right thing. This can be checked, since $f$ is known on every item.
2. $\mathbb E[Y - \lambda f]$ is the same, so that a rectifier learned on v1 carries
   over. This can't be checked at all: I have no ratings on any new item. If I
   wrote the new items in a way that the harness gets wrong differently, nothing in this
   data would show it.

For (1) I ran a stratified permutation test on the harness: the statistic is the
bucket-weighted difference in mean harness score between new and v1 items, and I
shuffle the new/v1 label inside each bucket (9,999 times). The item is what gets
shuffled, so I use the same shuffles for all systems.

Results:

- For all 19 systems the overall difference is small: none has p < 0.05 (the
  differences range from about −6.5 to +6.7 points), and for the mean over the 19
  systems it is −1.5 points, p = 0.56. For the seven rated systems, between −3.6 and +2.7.
- Per bucket it is less clean. New items score lower in language_fidelity (−14.2,
  p = 0.018) and translation (−8.1, p = 0.057), and higher in instruction_following
  (+10.1, p = 0.051). With six buckets tested, only language_fidelity would come close to
  surviving a multiple-testing correction, but these shifts add up to roughly zero
  overall, which is partly luck.
- As a check on the design, rated vs unrated items inside v1: +2.5, p = 0.63, as you'd
  expect from a random sample.

So the harness doesn't contradict exchangeability overall, but the new
language_fidelity items look harder (or at least scored lower), and nothing can tell
me whether my ratings would agree. I'd read target (b) as "what the results would be
on more items written the way I wrote the v1 items", and target (a) as the claim I can
fully defend.

## 9. Results

Full tables are in `results/ppi.md`. Figures: `figures/ppi_estimates.png`,
`figures/ppi_width_vs_n.png`, `figures/ppi_coverage.png`.

### System means, target (b)

95% intervals (width in brackets):

| system | classical | naive (harness) | PPI (harness) | PPI++ (harness) | PPI++ (cross-fit) |
|---|---|---|---|---|---|
| base05-zeroshot | 5.9 [2.5, 9.3] (6.9) | 22.3 | 5.9 (17.4) | 5.9 [2.9, 8.9] (6.1) | 6.2 [3.3, 9.2] (5.8) |
| sft05-all | 9.9 [3.9, 15.9] (12.0) | 35.5 | 7.4 (21.7) | 9.2 [4.3, 14.1] (9.8) | 9.4 [4.5, 14.4] (9.9) |
| base-fewshot | 15.9 [8.4, 23.5] (15.1) | 41.3 | 9.2 (22.8) | 13.9 [7.6, 20.2] (12.7) | 12.8 [7.1, 18.6] (11.5) |
| sala-mixed | 32.9 [21.9, 44.0] (22.1) | 71.7 | 33.2 (23.1) | 33.1 [24.2, 42.0] (17.8) | 33.8 [26.3, 41.4] (15.1) |
| salamandra-2b | 41.4 [30.0, 52.9] (22.9) | 71.6 | 40.5 (23.7) | 41.0 [31.5, 50.5] (19.0) | 41.9 [33.1, 50.8] (17.7) |
| gpt-oss-20b | 68.7 [58.3, 79.1] (20.8) | 80.6 | 69.3 (19.1) | 69.0 [61.0, 77.0] (16.0) | 69.7 [62.1, 77.3] (15.2) |
| gpt-oss-120b | 87.9 [82.9, 92.8] (9.9) | 90.4 | 86.6 (14.7) | 87.5 [83.1, 91.9] (8.7) | 88.5 [83.9, 93.1] (9.2) |

The naive harness is 16 to 39 points too high on the five weaker systems, 12 points too
high on gpt-oss-20b and 2.5 on gpt-oss-120b. Its intervals don't come near the others.
Every other method agrees on the point estimates to within a few points.

Under target (a) the intervals are much narrower because of the FPC. For example,
sala-mixed goes from 31.9 [26.3, 37.5] (classical) to 33.3 [30.1, 36.5] (cross-fit
PPI++), and gpt-oss-120b is 87.5 [85.6, 89.4] classical.

### What the harness is worth in ratings

If the variance goes like $1/n$, an estimator with variance $V$ is worth as much as
classical with $n\,V_{\text{cl}}/V$ ratings. So the 165 harness scores are worth
$n(V_{\text{cl}}/V - 1)$ extra ratings, with $n = 50$ (target (b); under (a) the FPC
breaks the $1/n$ scaling):

| system | PPI (harness) | PPI++ (harness) | PPI++ (cross-fit) |
|---|---|---|---|
| base05-zeroshot | −42 | +14 | +19 |
| sft05-all | −35 | +25 | +24 |
| base-fewshot | −28 | +21 | +36 |
| sala-mixed | −4 | +27 | +57 |
| salamandra-2b | −3 | +22 | +34 |
| gpt-oss-20b | +9 | +35 | +43 |
| gpt-oss-120b | −27 | +15 | +8 |

These are themselves estimates from 50 items, so I'd only trust the rough size.

**Why it differs so much between systems.** From section 5, the gain depends on the
correlation between $Y$ and $f$ inside the buckets that carry the variance:
$V_{\text{PPI++}}/V_{\text{cl}} \approx 1 - \rho^2\, m/(n+m)$ with $m/(n+m) = 0.7$ here.
For example $\rho = 0.5$ gives about 11 extra ratings and $\rho = 0.7$ about 26.

- Plain PPI with the raw harness is worse than ignoring the harness for every system
  except gpt-oss-20b, and worst for the weakest ones. On base05-zeroshot I gave a 1 to
  40 of the 50 answers, so $\operatorname{sd}(Y)$ is only 17.7, but the harness still
  spreads those answers over a wide range, so $\operatorname{sd}(Y - f) = 29.9$. PPI++
  handles this by shrinking $\lambda$ to 0.16.
- The middle systems gain the most once $f$ is calibrated. Their ratings use the whole
  scale, so there is real variance to explain, and it sits where the scorers can see
  it. Half of sala-mixed's classical variance is in factual_qa, where the cross-fit $f$
  correlates 0.99 with my ratings (the answer either contains the fact or not). Hence
  +57.
- gpt-oss-20b is the one system where even plain PPI helps (+9). My ratings of it are
  spread out ($\operatorname{sd}(Y) = 34.0$) and the raw harness follows them a bit, so
  $\operatorname{sd}(Y - f) = 33.1$ is slightly smaller. 41% of its variance is in
  factual_qa (correlation 0.99 again) and 32% in instruction_following (0.66), so the
  cross-fit $f$ is worth +43.
- The strongest system gains least. gpt-oss-120b's ratings are mostly 4s and 5s, and the
  few failures are things the scorers don't catch. The pooled calibration also tracks
  it worse than the raw harness (within-bucket correlation 0.40 vs 0.49). 54% of its
  variance is in summarisation, where the cross-fit $f$ does correlate 0.89, but the
  shared $\lambda$ (0.28) is pulled down by the buckets where $f$ is noise. That is the
  case where a per-bucket $\lambda$ would help.

### Width against number of ratings

Subsampling my rated items (stratified, 200 repeats, target (b)), the mean 95% width,
as classical / PPI++ harness / PPI++ cross-fit:

| rated items | sala-mixed | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|
| 12 | 41.2 / 29.1 / 30.0 | 40.6 / 27.1 / 28.9 | 17.4 / 14.4 / 15.7 |
| 27 | 30.6 / 22.9 / 19.6 | 28.5 / 19.9 / 19.4 | 13.4 / 11.0 / 12.2 |
| 50 | 22.1 / 17.8 / 15.2 | 20.8 / 16.0 / 15.2 | 9.9 / 8.7 / 9.3 |

For sala-mixed and gpt-oss-20b, cross-fit PPI++ with 27 ratings is already narrower than
classical with 50. With very few ratings (12), the calibrated $f$ is fitted on too
little and the raw harness does a bit better.

### Coverage

The true means are unknown, so I used my own ratings as the truth (semi-synthetic).
Two versions:

- finite: the 50 rated items are the population; subsample 25 (or 12) without
  replacement, hide the rest, interval for the mean of the 50 with FPC;
- superpopulation: draw 50 "rated" and 115 "unrated" items with replacement from each
  bucket's rated items, the same counts as target (b).

Each with 2,000 draws; the calibrated $f$ is refitted on each draw's labels. Average
coverage over the seven systems at nominal 95%:

| method | finite, 25 rated | finite, 12 rated | superpopulation, 50 rated |
|---|---|---|---|
| classical | 0.92 | 0.85 | 0.93 |
| naive | 0.00 | 0.00 | 0.09 |
| PPI | 0.93 | 0.86 | 0.94 |
| PPI++ (harness) | 0.89 | 0.71 | 0.92 |
| PPI++ (cross-fit) | 0.91 | 0.76 | 0.92 |
| PPI++ (in-sample fit) | 0.89 | 0.72 | 0.92 |

What I take from this:

- The naive harness interval essentially never covers. That is the 30-point bias. The
  one exception is gpt-oss-120b (0.63), where the bias is small.
- At my real sample size (superpopulation column) everything except naive is close to
  95%, but a bit under: 0.90 to 0.95 per system.
- With few items per bucket all the normal intervals undercover, PPI++ most. The
  variance estimates are unbiased (I checked: the average estimated variance matches the
  simulated one), but with 2 to 5 skewed ratings per bucket they are often far too
  small. For base05-zeroshot, a bucket where all sampled answers got a 1 has an
  estimated variance of zero. Choosing $\lambda$ from the same noisy estimates makes
  PPI++ a bit more optimistic again.
- Cross-fitting vs fitting in-sample makes only a small difference here (0.91 vs 0.89 at
  25 items, about the same at 50). A ridge with 29 coefficients on 175 to 350 ratings
  doesn't overfit much. It would matter much more for a flexible model, and
  cross-fitting costs almost nothing, so I keep it.

If I wanted the small-sample intervals to be safer, the simplest fix would be a
$t$ quantile with about $n - H$ degrees of freedom instead of 1.96.

### Paired comparisons

| pair | target | classical | naive (harness) | PPI++ (cross-fit) |
|---|---|---|---|---|
| sft05-all − base05-zeroshot | (a) | 3.7 [0.7, 6.7] | 12.8 | 2.5 [0.2, 4.7] |
| | (b) | 4.0 [−2.0, 9.9] | 13.2 [7.2, 19.2] | 2.8 [−2.2, 7.9] |
| salamandra-2b − sala-mixed | (a) | 8.4 [3.7, 13.1] | −0.3 | 7.5 [3.3, 11.6] |
| | (b) | 8.5 [−0.7, 17.6] | −0.1 [−5.6, 5.4] | 8.3 [0.0, 16.5] |
| gpt-oss-120b − salamandra-2b | (a) | 47.2 [41.1, 53.3] | 18.6 | 49.4 [44.4, 54.4] |
| | (b) | 46.4 [33.9, 59.0] | 18.8 [12.3, 25.4] | 47.5 [37.1, 58.0] |

- **The fine-tune.** The harness says sft05-all beats its base by 13 points over the
  165 items. My ratings say 2 to 4 points. On the 50 rated items alone, unweighted, the
  harness says +15.1 and my ratings +3.5, the numbers in catalan-posttraining. Whether that small gain is "real" depends on the target: on the
  67 v1 items the classical and cross-fit PPI++ intervals just exclude 0, but for items
  in general neither does. The harness overstates the gain by about a factor of four
  either way.
- **Fine-tuning salamandra.** The harness sees no difference between salamandra-2b and
  my fine-tune of it (−0.3), but I rate the fine-tune about 8 points lower. That is
  clear on the v1 items and borderline beyond them.
- **The strong vs mid model.** The harness puts the gap at 19 points. It's 46 to 49
  on the human scale. The harness compresses the top of the range.

## 10. What PPI can't do

- **It says nothing about the 12 systems I didn't rate.** The rectifier is learned from
  the system's own ratings. Without them all that's left is the naive harness mean,
  and the gpt-oss-120b vs sala-mixed contrast shows its bias ranges from 3 to 40 points
  depending on the system. Getting at unrated systems needs a model of how the bias
  varies across systems.
- Target (b) rests on the exchangeability assumption, half of which can't be checked.
- The intervals are normal approximations with 6 to 10 items per bucket, and they run a
  bit short (section 9).

The first point is why PPI matters more now than when I started. I built that model
(`docs/model.md`), and it shows the harness's error is specific to each system and
doesn't carry over to a new one. salamandra-2b and gpt-oss-20b get almost the same
harness score on my items (74.9 and 79.4), but I rated them 39.5 and 69.5. So for any
system I care about, I need to rate some of its answers. PPI++ tells me how few: with
the cross-fit predictor the harness is worth 8 to 57 extra ratings per system, and for
sala-mixed 27 ratings already give a narrower interval than 50 ratings on their own.

## References

- A. N. Angelopoulos, S. Bates, C. Fannjiang, M. I. Jordan, T. Zrnic. Prediction-powered
  inference. *Science* 382 (2023).
- A. N. Angelopoulos, J. C. Duchi, T. Zrnic. PPI++: Efficient prediction-powered
  inference. arXiv:2311.01453 (2023).
- T. Zrnic, E. J. Candès. Cross-prediction-powered inference. *PNAS* 121 (2024).
- W. G. Cochran. *Sampling Techniques*, 3rd ed. Wiley (1977). Stratified SRS and the
  difference estimator.
