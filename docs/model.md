# A measurement model for the harness

My harness scores every answer automatically. On the seven systems I rated, it is about
right for gpt-oss-120b (3 points high), 10 points too generous for gpt-oss-20b and 18 to
42 points too generous for the five weak ones. My explanation was that the scorers are
necessary but not sufficient: a weak model can write fluent, correct Catalan that says
nothing useful, and pass every check.

PPI (`docs/ppi.md`) fixes the bias for a system I rated, but it needs ratings of that
system. 12 of my 19 systems have none. To say anything about them I need a model of how
the scorers and my ratings relate to some underlying quality, fitted on the systems I
rated and carried over to the ones I didn't. This page is that model, the Gibbs sampler
I wrote for it, and what came out, including a prediction I committed before rating a
seventh system.

Numbers come from `scripts/fit_model.py` ([`results/model.md`](../results/model.md)) and
the sampler checks from `scripts/check_model.py`
([`results/model_checks.md`](../results/model_checks.md)). The data and the scorers are
described in [`data/README.md`](../data/README.md); the harness code itself isn't public
yet. Code: `src/evalmeasure/model.py` (model and sampler), `mcmc.py` (truncated normal,
R-hat, ESS), `simulate.py` (fake data).

## 1. The model

Response $r$ is system $s(r)$ answering item $i(r)$. It has a quality $q_r$ that nobody
observes. The harness scorers and my rating are both noisy readings of it.

### Structure

$$q_r = \theta_s + \beta_i + \varepsilon_r, \qquad \varepsilon_r \sim N(0, \sigma^2)$$

with $\theta_s \sim N(\mu_\theta, \tau_\theta^2)$ for systems and
$\beta_i \sim N(m_{b(i)}, \tau_\beta^2)$ for items, where $m_b$ is the mean of item
bucket $b$ (factual QA, translation, ...). So an item's difficulty is shrunk towards
the other items of its kind.

### My rating: ordered probit

$$y^*_r = q_r + \zeta_s + \eta_r, \qquad \eta_r \sim N(0, 1), \qquad
y_r = k \iff \gamma_{k-1} < y^*_r \le \gamma_k$$

with $\gamma_0 = -\infty$, $\gamma_5 = \infty$ and cutpoints
$\gamma_1 < \gamma_2 < \gamma_3 < \gamma_4$. This is the Albert and Chib (1993) set-up:
the rating is a continuous latent score cut into five bins.

$\zeta_s$ is a per-system "content" term. It is the part of quality that I see and the
scorers don't. There are two versions of the model:

- **one factor**: $\zeta_s = 0$. The scorers and I see the same thing.
- **with content**: $\zeta_s \sim N(\mu_\zeta + \rho\,\theta_s, \tau_\zeta^2)$. A system's
  content can go with its form (through $\rho$) but can also differ from it, by an
  amount of size $\tau_\zeta$ that is learnt from the seven systems I rated.

I started with the one-factor model, as planned. Section 7 shows why I added the content
term: the one-factor model can't reproduce my ratings of gpt-oss-120b even when it has
them, and in leave-one-system-out its intervals miss 5 times out of 7.

### The scorers: censored regressions

For scorer $k$ on response $r$ (only where it reported a value),

$$x^*_{rk} = a_k + \lambda_k q_r + \nu_{rk}, \qquad \nu_{rk} \sim N(0, \psi_k^2).$$

- **Tobit scorers** (lexical_purity, lexicon, agreement, constraints, chrf, json_valid)
  report $x_{rk} = \min(1, \max(0, x^*_{rk}))$. A value strictly between 0 and 1 tells
  me $x^*$ exactly; a 0 only says $x^* \le 0$; a 1 only says $x^* \ge 1$.
- **Probit scorers** (language, complete, contains_answer, non_empty, no_loop) only say
  pass ($x^* > 0$) or fail. Their scale isn't identified, so $\psi_k = 1$. no_loop is
  here because its only values besides 1 are 0.2 and 0.6 (a count of repeats), and as a
  Tobit its $\lambda$ and $\psi$ couldn't be told apart.
- $\lambda_k > 0$: every scorer goes up with quality. This fixes the sign of $q$.

### Why censoring is "necessary but not sufficient"

This is the main point of the model. Say a scorer passes ($x = 1$). The likelihood of
that is

$$P(x^* \ge 1 \mid q) = \Phi\!\left(\frac{a_k + \lambda_k q - 1}{\psi_k}\right).$$

As $q$ grows this goes to 1 and stays there. So a pass rules out low $q$, but it says
almost nothing about how far above the threshold $q$ is: a fluent answer that says
nothing and a perfect answer both just "pass". The harness turns that pass into a 1
anyway and averages it in, which is exactly how it overrates weak systems. In the model
a pass is only a lower bound. Section 5 makes this exact with the Fisher information,
which drops to zero once a scorer is saturated.

### Abstaining scorers

Two scorers (agreement, no_loop) abstain unless they find a problem. Treating those
abstentions as missing at random would keep every failure and throw away every pass, so
the model would think these scorers mostly fail. I fill them in as a pass (1) when the
response isn't empty and the scorer applies to the item: for no_loop, every non-JSON
item; for agreement, every item where it fired for at least one system (a crude test
for "the item expects Catalan prose"). This is an approximation, because agreement also
abstains on answers too short to parse. All the other missing values are skipped.

### Priors

| parameter | prior |
|---|---|
| $\mu_\theta$ | $N(0, 2^2)$ |
| $m_b$ (bucket means) | $N(0, 1)$ |
| $\tau_\theta^2,\ \tau_\beta^2,\ \sigma^2$ | inverse-gamma (2, 1), (2, 0.5), (2, 0.5) |
| $\delta_j = \log(\gamma_{j+1} - \gamma_j)$, $j = 1, 2, 3$ | $N(0, 1)$; $\gamma_1 = 0$ |
| $a_k$ | $N(0, 2^2)$ |
| $\lambda_k$ | $N(0, 1)$ cut to $\lambda_k > 0$ |
| $\psi_k^2$ (Tobit) | inverse-gamma (2, 0.1) |
| $\mu_\zeta,\ \rho$ | $N(0, 1)$ each |
| $\tau_\zeta^2$ | inverse-gamma (2, 0.5) |

Inverse-gamma $(\alpha, \beta)$ means density $\propto v^{-\alpha-1} e^{-\beta/v}$. They
are weakly informative on a scale where one unit is the sd of my rating noise.

## 2. What is identified

Several transformations change the parameters without changing the distribution of
the data. Each needs fixing, or the sampler wanders along it.

- **Scale.** Multiply $q$, $\theta$, $\beta$, $\sigma$, $\tau$ by $g$ and divide every
  $\lambda_k$ by $g$: the scorers can't tell. My ratings can, because $\mathrm{Var}(\eta)
  = 1$ is fixed. So one unit of $q$ is one sd of my rating noise. Only 350 of 3,135
  responses are rated, so this scale is pinned down, but weakly (section 6).
- **Location.** Add $c$ to all $q$ and subtract $\lambda_k c$ from every $a_k$: the
  scorers can't tell. My ratings can, because $\gamma_1 = 0$ is fixed.
- **Systems against items.** Add $c$ to every $\theta_s$ and subtract it from every
  $\beta_i$: nothing in the data changes. Only the priors on $\mu_\theta$ and the $m_b$
  decide this.
- **Form against content.** Add $c$ to all $q$ and subtract it from every $\zeta_s$:
  my ratings only see $q + \zeta$ and the scorers absorb it in $a_k$. Again only the
  priors decide.
- **Sign.** $\lambda_k > 0$.
- **Probit scale.** $\psi_k = 1$ for the pass/fail scorers.

So the raw values of $\theta_s$, $\beta_i$, $\zeta_s$ and $a_k$ mean little on their
own. What is identified, and what I report, is on my rating scale: the expected rating
of a response,

$$E[\text{rating}_{0\text{-}100} \mid q, \zeta] = 25 \sum_{j=1}^{4} \Phi(q + \zeta - \gamma_j),$$

(because $E[y] = 1 + \sum_j P(y > j)$), averaged over a system's 165 items. That is
the leaderboard number. Also identified: the cutpoint gaps, $\lambda_k/\psi_k$ for the
Tobit scorers, $\sigma$ and $\tau_\zeta$ in units of my rating noise.

## 3. The sampler

Almost everything is conditionally Gaussian once I add the latent variables $y^*_r$ and
$x^*_{rk}$ (data augmentation). I write $\mathrm{TN}(\mu, s^2; [l, u])$ for a normal cut
to $[l, u]$. One sweep does the steps below in this order. I derive each from the joint
density, keeping only the terms with the variable being updated.

The joint density is

$$\prod_r N(q_r;\, \theta_s + \beta_i, \sigma^2)
\prod_{r\ \text{rated}} N(y^*_r;\, q_r + \zeta_s, 1)\, 1[\gamma_{y_r - 1} < y^*_r \le \gamma_{y_r}]
\prod_{(r,k)\ \text{seen}} N(x^*_{rk};\, a_k + \lambda_k q_r, \psi_k^2)\, 1[x^*_{rk} \text{ agrees with } x_{rk}]$$

times the system, item, content and scorer priors.

### 3.1 Scorer parameters with $x^*$ integrated out (Metropolis)

Plain Gibbs for $(a_k, \lambda_k, \psi_k)$ given $x^*$ (section 3.10) is exact but slow
when most of a scorer's values are censored. The imputed $x^*$ are drawn using the
current $(a_k, \lambda_k, \psi_k)$, and then pin those same parameters down, so each
step moves very little. In simulation-based calibration this showed up clearly: the
Tobit scorer parameters failed the uniformity test (p < 0.005) until I added this step.

The fix is to update the scorer parameters with the censored $x^*$ integrated out. The
Tobit log likelihood given $q$ is, with $\mu_{rk} = a_k + \lambda_k q_r$,

$$\ell_k = \sum_{\text{inside}} \left[ -\tfrac12 \left(\tfrac{x_{rk} - \mu_{rk}}{\psi_k}\right)^2 - \log \psi_k \right]
+ \sum_{x = 0} \log \Phi\!\left(\tfrac{0 - \mu_{rk}}{\psi_k}\right)
+ \sum_{x = 1} \log \Phi\!\left(\tfrac{\mu_{rk} - u_k}{\psi_k}\right)$$

with $u_k = 1$ for Tobit and $u_k = 0$ for probit scorers. I do random-walk Metropolis
on $u = (a_k + \lambda_k \bar q_k,\ \log\lambda_k,\ \log\psi_k)$, where $\bar q_k$ is the
mean $q$ over that scorer's responses. Centring the intercept takes out most of the
correlation between $a_k$ and $\lambda_k$, and the logs keep $\lambda, \psi > 0$. The
target in $u$ is the prior on $(a_k, \lambda_k, \psi_k^2)$ times $e^{\ell_k}$ times the
Jacobian $|\partial(a, \lambda, \psi^2)/\partial u| = 2\lambda_k \psi_k^2$. The proposal
covariance for each scorer is learnt from its own draws in warm-up and then fixed, and
its scale is tuned for about 30% acceptance. Since $\bar q_k$ only depends on $q$, which
this step doesn't change, the reparametrisation is fixed during the step.

Right after this step the $x^*$ are drawn fresh (3.2). That matters: integrating a
variable out and then drawing it straight away is a valid "partially collapsed" Gibbs
sampler (van Dyk and Park, 2008), but only if nothing in between uses the stale value.

### 3.2 Censored scorer values $x^*$

Only the $x^*$ term mentions $x^*_{rk}$, so for a censored entry

$$x^*_{rk} \sim \mathrm{TN}(a_k + \lambda_k q_r,\ \psi_k^2;\ (-\infty, 0]) \text{ if } x = 0,
\qquad \mathrm{TN}(\cdot;\ [u_k, \infty)) \text{ if } x = 1.$$

Inside values are data and stay fixed.

### 3.3 Cutpoints (Metropolis, Cowles 1996)

Albert and Chib's Gibbs step draws $\gamma_k$ uniformly between the largest $y^*$ with
rating $k$ and the smallest $y^*$ with rating $k + 1$. With 350 ratings that gap is
tiny, so $\gamma_k$ moves tiny amounts per sweep and the $y^*$ follow it just as
slowly. Cowles (1996) fixes this by updating the cutpoints with $y^*$ integrated out,
using Metropolis–Hastings. The marginal likelihood is

$$p(y \mid \gamma, q, \zeta) = \prod_{r\ \text{rated}} \left[ \Phi(\gamma_{y_r} - q_r - \zeta_s) - \Phi(\gamma_{y_r - 1} - q_r - \zeta_s) \right].$$

I propose on the log gaps $\delta_j$ with a Gaussian random walk (so the cutpoints stay
in order without any truncation), accept with probability
$\min\{1, p(y \mid \gamma')\pi(\delta') / p(y \mid \gamma)\pi(\delta)\}$, and tune the step
for about 30% acceptance in warm-up. The differences of $\Phi$ are computed on the log
scale (`log_diff_ndtr`) so they don't round to 0 in the tails. Then $y^*$ is drawn
fresh.

### 3.4 Latent ratings $y^*$

$$y^*_r \sim \mathrm{TN}(q_r + \zeta_s,\ 1;\ (\gamma_{y_r - 1}, \gamma_{y_r}]).$$

### 3.5 What the measurements say about $q_r$

Everything except the structure prior that mentions $q_r$ is

$$-\tfrac12 (y^*_r - \zeta_s - q_r)^2 - \sum_k \frac{(x^*_{rk} - a_k - \lambda_k q_r)^2}{2\psi_k^2}
= -\tfrac12 P_r q_r^2 + D_r q_r + \text{const},$$

$$P_r = 1[r \text{ rated}] + \sum_k \frac{\lambda_k^2}{\psi_k^2}, \qquad
D_r = 1[r \text{ rated}](y^*_r - \zeta_s) + \sum_k \frac{\lambda_k (x^*_{rk} - a_k)}{\psi_k^2}.$$

So as a function of $q_r$ the measurements are a Gaussian likelihood
$N(\hat q_r;\ q_r,\ 1/P_r)$ with $\hat q_r = D_r / P_r$. The next three steps all use this.

### 3.6 $\sigma^2$ with $q$ integrated out (Metropolis)

Integrating $q_r$ out of $N(q_r; \theta_s + \beta_i, \sigma^2)\, N(\hat q_r; q_r, 1/P_r)$
gives

$$\hat q_r \mid \theta, \beta, \sigma^2 \sim N(\theta_s + \beta_i,\ \sigma^2 + 1/P_r).$$

This isn't conjugate in $\sigma^2$, so I do random-walk Metropolis on $h = \log \sigma^2$
with target $\prod_r N(\hat q_r; \theta_s + \beta_i, e^h + 1/P_r) \cdot \pi(\sigma^2) \cdot e^h$
(the last factor is the Jacobian). The plain Gibbs step for $\sigma^2$ given $q$ (3.10)
is still there, but alone it mixed slowly: $\sigma$ and the spread of the $q_r$ around
$\theta + \beta$ hold each other in place.

### 3.7 $\theta$, $\beta$, $\mu_\theta$, $m_b$ with $q$ integrated out

Same marginal. With weight $w_r = 1/(\sigma^2 + 1/P_r) = P_r / (1 + \sigma^2 P_r)$, the
terms in $\theta_s$ are

$$-\frac{(\theta_s - \mu_\theta)^2}{2\tau_\theta^2} - \sum_{r \in s} \frac{w_r}{2} (\hat q_r - \beta_i - \theta_s)^2
- \frac{(\zeta_s - \mu_\zeta - \rho\theta_s)^2}{2\tau_\zeta^2}\,1[s\ \text{rated}],$$

so $\theta_s$ is normal with

$$\text{precision} = \frac{1}{\tau_\theta^2} + \sum_{r \in s} w_r + \frac{\rho^2}{\tau_\zeta^2}1[s\ \text{rated}], \qquad
\text{precision} \times \text{mean} = \frac{\mu_\theta}{\tau_\theta^2} + \sum_{r \in s} w_r (\hat q_r - \beta_i) + \frac{\rho(\zeta_s - \mu_\zeta)}{\tau_\zeta^2}1[s\ \text{rated}].$$

$\beta_i$ is the same with the roles swapped and prior mean $m_{b(i)}$. Then the
hyperparameter means are plain normal–normal updates:
$\mu_\theta \sim N\big(\frac{\mu_0/s_0^2 + \sum_s \theta_s/\tau_\theta^2}{1/s_0^2 + S/\tau_\theta^2},\ \frac{1}{1/s_0^2 + S/\tau_\theta^2}\big)$
and the same for each $m_b$ over the items in bucket $b$.

Why integrate $q$ out? Given $q$, $\theta_s$ is pinned by 165 values of $q_r$ that were
themselves drawn given the old $\theta_s$. With $q$ integrated out, $\theta_s$ sees the
measurements directly. For systems I never rated this made a large difference.

Last, the "systems against items" direction: add $c$ to every $\theta_s$ and $\mu_\theta$,
subtract $c$ from every $\beta_i$ and $m_b$ (and $\rho c$ from $\mu_\zeta$, so
$\mu_\zeta + \rho\theta$ doesn't move). Only the priors on $\mu_\theta$, $m_b$ and
$\mu_\zeta$ change, and they are quadratic in $c$, so I draw $c$ exactly from

$$c \sim N\!\left(\frac{(\mu_0 - \mu_\theta)/s_0^2 + \sum_b m_b + \rho\mu_\zeta}{1/s_0^2 + B + \rho^2},\ \frac{1}{1/s_0^2 + B + \rho^2}\right)$$

(with the $N(0, 1)$ priors on $m_b$ and $\mu_\zeta$ written in).

### 3.8 Quality $q_r$

Prior $N(\theta_s + \beta_i, \sigma^2)$ times the measurement likelihood from 3.5:

$$q_r \sim N\!\left(\frac{(\theta_s + \beta_i)/\sigma^2 + D_r}{1/\sigma^2 + P_r},\ \frac{1}{1/\sigma^2 + P_r}\right).$$

This is the step that is like a heat-bath update in my thesis: each $q_r$ is redrawn from
its exact conditional given its neighbours, here the system, the item and its own
measurements. Unlike an RBM's units the $q_r$ don't talk to each other directly, only
through $\theta$ and $\beta$, so they can all be drawn at once.

### 3.9 Content $\zeta$, $\mu_\zeta$, $\rho$, $\tau_\zeta$

For a rated system, the terms in $\zeta_s$ are its prior and its ratings:

$$\zeta_s \sim N\!\left(\frac{(\mu_\zeta + \rho\theta_s)/\tau_\zeta^2 + \sum_{r \in s} (y^*_r - q_r)}{1/\tau_\zeta^2 + n_s},\ \frac{1}{1/\tau_\zeta^2 + n_s}\right),$$

with $n_s = 50$ rated responses. $(\mu_\zeta, \rho)$ is a Bayesian linear regression of
the seven $\zeta_s$ on $(1, \theta_s)$ with known noise $\tau_\zeta^2$: precision
$\Lambda = \mathrm{diag}(1, 1) + X^\top X/\tau_\zeta^2$, mean $\Lambda^{-1} X^\top \zeta / \tau_\zeta^2$.
Then $\tau_\zeta^2 \sim \mathrm{IG}(2 + 7/2,\ 0.5 + \tfrac12 \sum_s (\zeta_s - \mu_\zeta - \rho\theta_s)^2)$.

A system I never rated has no data on its $\zeta_s$, so its conditional is just the
prior $N(\mu_\zeta + \rho\theta_s, \tau_\zeta^2)$. I leave it out of the state (it
integrates to 1) and draw it fresh only when recording each draw. Keeping it in the
state would make 12 extra prior draws feed back into $\tau_\zeta$ for no reason.

### 3.10 The rest, given $q$ and $x^*$

- $\sigma^2 \sim \mathrm{IG}(2 + n/2,\ 0.5 + \tfrac12\sum_r (q_r - \theta_s - \beta_i)^2)$, and likewise
  $\tau_\theta^2$ from the $\theta_s - \mu_\theta$ and $\tau_\beta^2$ from the $\beta_i - m_b$.
  These are the usual conjugate updates: an inverse-gamma prior times a Gaussian
  likelihood in the variance gives an inverse-gamma.
- $(a_k, \lambda_k)$: given $x^*$ and $q$ this is linear regression of $x^*_{\cdot k}$ on
  $(1, q)$ with known noise $\psi_k^2$. The posterior precision is
  $H = \mathrm{diag}(1/2^2, 1) + X^\top X / \psi_k^2$ and the mean $H^{-1} X^\top x^* / \psi_k^2$,
  cut to $\lambda_k > 0$. A bivariate normal cut on one coordinate can be drawn exactly:
  $\lambda_k$ from its truncated normal marginal, then $a_k$ from its normal conditional
  given $\lambda_k$.
- $\psi_k^2 \sim \mathrm{IG}(2 + n_k/2,\ 0.1 + \tfrac12 \sum_r (x^*_{rk} - a_k - \lambda_k q_r)^2)$ for Tobit scorers.

### 3.11 Moves along the weak directions

The plain conditionals above can only move one block at a time, so they crawl along the
directions of section 2. Each of these moves shifts many blocks together along one of
them. For each, I write the joint density after the move as a function of the move size
and draw from that exactly where I can. All four are tested against a brute-force
evaluation of the full joint density in `tests/test_model.py`.

**Probit rescaling (Liu and Wu, 1999).** For a probit scorer, multiply its $x^*$, $a_k$
and $\lambda_k$ by $g > 0$. The signs of $x^*$ don't change, so the data can't see it.
The density after the move, times the Jacobian $g^{n_k + 2}$, with respect to the
group's invariant measure $dg/g$, is proportional to

$$g^{n_k + 1} \exp\!\left(-\tfrac{g^2}{2}\Big[\textstyle\sum_r (x^*_{rk} - a_k - \lambda_k q_r)^2 + a_k^2/4 + \lambda_k^2\Big]\right),$$

so $g^2 \sim \mathrm{Gamma}(n_k/2 + 1,\ R_k)$ with $R_k$ half the bracket. Exact draw.

**Location shift.** Add $c$ to all $q_r$, $\theta_s$, $\mu_\theta$; subtract $\lambda_k c$
from each $a_k$ and $\rho c$ from $\mu_\zeta$. Scorers, structure and content are all
unchanged. What changes: my ratings, through $e_r = y^*_r - q_r - \zeta_s$, and three
priors. So

$$\log p(c) = -\tfrac12 \sum_{\text{rated}} (e_r - c)^2 - \frac{(\mu_\theta + c - \mu_0)^2}{2 s_0^2}
- \sum_k \frac{(a_k - \lambda_k c)^2}{2\cdot 2^2} - \frac{(\mu_\zeta - \rho c)^2}{2} + \text{const},$$

which is Gaussian in $c$. Translations have Jacobian 1.

**Content shift.** Add $c$ to all $q_r$, $\theta_s$, $\mu_\theta$; subtract $c$ from every
rated $\zeta_s$, $\lambda_k c$ from $a_k$, and $(1 + \rho)c$ from $\mu_\zeta$. Now my
ratings don't change either, and only the priors on $\mu_\theta$, $a_k$ and $\mu_\zeta$
do. Again Gaussian in $c$.

**Stretch.** Multiply $q$, $\theta$, $\mu_\theta$, $\beta$, $m$ by $g$, the variances
$\sigma^2, \tau_\theta^2, \tau_\beta^2$ by $g^2$, and divide every $\lambda_k$ and $\rho$
by $g$. The scorers, the structure and the content link are unchanged. Writing
$h = \log g$ and $e_r = y^*_r - \zeta_s$, the log density of the move (including the
Jacobian) is

$$-\tfrac12\Big(g^2 \sum q_r^2 - 2g \sum e_r q_r\Big) - \frac{(g\mu_\theta - \mu_0)^2}{2s_0^2} - \frac{g^2 \sum m_b^2}{2}
- \sum_{v} \Big(2\alpha_v h + \frac{\beta_v}{g^2 v}\Big) - \frac{\sum\lambda_k^2 + \rho^2}{2g^2} + (1 + B - K - 1)h$$

where $v$ runs over the three variances with priors $\mathrm{IG}(\alpha_v, \beta_v)$, $B = 6$
buckets and $K = 11$ scorers. The $h$ terms come from counting: $q, \theta, \beta$ each
gain $g$ per coordinate from the Jacobian and lose it again in their normal densities;
$\mu_\theta$ and the $m_b$ gain $g$ each; the variances gain $g^2$ from the Jacobian and
lose $g^{2(\alpha+1)}$ in their priors; $\lambda_k$ and $\rho$ lose $g$ each. This isn't
a standard density, so I use random-walk Metropolis on $h$ starting from $h = 0$, tuned
in warm-up.

This was the single biggest improvement. Before the location and stretch moves, the
first real-data runs had R-hat around 2 for the scorer slopes and effective sample
sizes of about 5 from 2,000 draws.

### 3.12 Order of the sweep

1. scorer parameters with $x^*$ integrated out (3.1), 2. $x^*$ (3.2),
3. cutpoints (3.3), 4. $y^*$ (3.4), 5. $\sigma^2$ with $q$ out (3.6),
6. $\theta, \beta, \mu_\theta, m$ with $q$ out (3.7), 7. $q$ (3.8), 8. $\zeta$ and its
hyperparameters (3.9), 9. location shift, content shift, stretch (3.11), 10. variances
given $q$, $(a, \lambda, \psi)$ given $x^*$, probit rescaling (3.10, 3.11).

The collapsed steps are each followed by a fresh draw of what they integrated out before
anything else uses it ($x^*$ in step 2, $y^*$ in step 4, $q$ in step 7). That's the
condition for a partially collapsed sampler to keep the right stationary distribution.
Each other step leaves the posterior unchanged on its own, so the whole sweep does.

One sweep takes about 10 ms on my laptop (with the other fits running at the same time)
for 3,135 responses and 22,000 scorer values, all vectorised with numpy (`np.bincount`
does every per-system, per-item and per-scorer sum).

### Truncated normal draws

`mcmc.truncnorm` uses the inverse CDF: $z = \Phi^{-1}(\Phi(a) + u(\Phi(b) - \Phi(a)))$ in
standard units. Done naively this breaks in the tails: for $a = 9$, $\Phi(a)$ rounds to
1 and the draw is `inf`. So I flip any interval in the upper tail to the lower one
($z \to -z$), where $\Phi$ is tiny but stored accurately, and do the whole thing on the
log scale with `log_ndtr` and its inverse `ndtri_exp`. It is tested against scipy's
moments and still gives finite draws 30 sd out.

## 4. Checking convergence

I run 4 chains from spread-out starting points and report, for every parameter, the
rank-normalised split R-hat and the bulk and tail effective sample sizes of Vehtari et
al. (2021), all written in `mcmc.py`.

- **Split R-hat.** Cut each chain in half (a chain that drifts then looks like two that
  disagree). With $W$ the mean within-chain variance and $B/n$ the variance of the
  chain means, $\hat R = \sqrt{((n-1)W/n + B/n)/W}$. Rank-normalising (replace draws by
  normal scores of their pooled ranks) makes it work for heavy tails; doing it again on
  $|x - \text{median}|$ catches chains that agree on the centre but not the spread. I
  report the larger of the two. Under 1.01 is the usual target.
- **ESS.** Autocorrelations from the FFT, combined across chains as in Stan, summed in
  pairs until a pair goes negative (Geyer's initial monotone sequence):
  $\text{ESS} = mn / (-1 + 2\sum_k P_k)$. Bulk ESS is this on the rank-normalised draws;
  tail ESS is the smaller of the ESS of the indicators $1[x \le q_{0.05}]$ and
  $1[x \le q_{0.95}]$.

Both are tested on iid draws and on an AR(1) series, where the true ESS is
$N(1 - \phi)/(1 + \phi)$.

Convergence checks only say the chains agree with each other. They don't say the
sampler targets the right distribution. For that:

- **Simulation-based calibration** (Talts et al., 2018). Draw parameters from the
  prior, simulate data, fit, and record the rank of the true value among the posterior
  draws. If the sampler is right the rank is uniform, whatever the data. This tests the
  whole chain of derivations above at once. It caught a real problem (3.1).
- **Recovery** on data simulated with the same shape and missing pattern as mine.
- **Unit tests** that compare single updates with brute force: the $q_r$ conditional
  against a grid, the collapsed $\theta_s$ conditional against a Schur complement of the
  joint precision matrix, the collapsed $\sigma^2$ density against numerical
  integration over $q$, and each move against the full joint density.

## 5. Fisher information of a censored scorer

How much does one reading of scorer $k$ say about $q$? With $\mu = a_k + \lambda_k q$,
$\alpha = (0 - \mu)/\psi_k$ and $b = (u_k - \mu)/\psi_k$, the score
$\partial \log p / \partial \mu$ is

- $(x - \mu)/\psi^2$ for a value inside,
- $-\phi(\alpha) / (\psi\,\Phi(\alpha))$ for a 0,
- $\phi(b) / (\psi\,(1 - \Phi(b)))$ for a 1.

Its expected square is the information about $\mu$:

$$I(\mu) = \frac{1}{\psi^2}\left[\frac{\phi(\alpha)^2}{\Phi(\alpha)} + \frac{\phi(b)^2}{1 - \Phi(b)} + \int_\alpha^b z^2 \phi(z)\,dz\right],
\qquad \int_\alpha^b z^2\phi(z)\,dz = \Phi(b) - \Phi(\alpha) - b\phi(b) + \alpha\phi(\alpha),$$

(the last by parts, since $\frac{d}{dz}(-z\phi(z)) = z^2\phi(z) - \phi(z)$), and
$I(q) = \lambda_k^2 I(\mu)$. For a probit scorer $\alpha = b$ and the integral is 0.
When $\mu$ is far above $u_k$ the scorer almost always says 1, $b \to -\infty$ and
every term goes to 0: a saturated scorer carries no information. That is "necessary but
not sufficient" as a number.

For my ratings the same idea gives $I(q) = \sum_k (\partial_q P_k)^2 / P_k$ with
$P_k = \Phi(\gamma_k - q) - \Phi(\gamma_{k-1} - q)$, which stays positive over the whole
range the cutpoints cover.

## 6. Does the sampler work?

From [`results/model_checks.md`](../results/model_checks.md) and the real fits.

**On my data.** 4 chains × (1,000 warm-up + 2,000 kept) sweeps. Every one of the ~250
parameters has R-hat ≤ 1.014 in both versions of the model. The lowest bulk ESS is 389
(a scorer slope $\lambda$, out of 8,000 draws), and the system scores have at least 819.
Each fit takes about 2 minutes, about 10 ms a sweep with the fits running side by side.
Trace plots are in `figures/model_trace.png`. The cutpoint step accepts 26% to 36% of
proposals.

![trace plots](../figures/model_trace.png)

It didn't start like this. My first version was a plain Gibbs sampler,
and on the real data it gave R-hat up to 2.4 and ESS around 5 for the scorer slopes,
$\sigma$ and $\tau_\beta$. The location and stretch moves (3.11) fixed most of that,
and the collapsed updates for the scorer parameters and $\sigma$ (3.1, 3.6) fixed the
rest.

**Simulation-based calibration.** 400 data sets drawn from the prior (8 systems × 20
items, 4 systems rated on 10 items, 2 Tobit and 2 probit scorers), one chain each. All
16 quantities I tracked have uniform ranks (chi-square p from 0.09 to 0.96), including
an unrated system's score, $\rho$ and $\tau_\zeta$. Before I added the collapsed scorer
update, the Tobit scorer's $a$, $\lambda$ and $\psi$ failed (p = 0.000, 0.000, 0.004),
with the truth ranking high for $\lambda$: the chains hadn't moved far enough from their
starting values. So SBC caught a mixing problem that R-hat on a single data set hadn't
made obvious.

![SBC](../figures/model_sbc.png)

**Recovery on data shaped like mine** (3 simulated data sets with my missing pattern
and parameters near my posterior). I ran these checks before I rated gpt-oss-20b, so the
fake data have six rated systems, not seven. System scores: 77% of true values inside
the 50% intervals and 89% inside the 90% intervals. $\theta$, $\beta$, $a$, $\zeta$ are fine.
But $\lambda$ is too low (mean z = −1.8) and $\sigma$ too high (z = +2.1). Their product
$\lambda\sigma$, which doesn't depend on the overall scale of $q$, is recovered well
(48% and 97%). So this is the scale direction of section 2: only the ratings fix the
unit of $q$, and with the content term most of what they say goes into $\zeta$, so the
priors on $\sigma$ and $\lambda$ have a visible pull. It doesn't affect anything on my
rating scale. The scores of the strongest fake system were too low though (85 true, 75
[68, 81]): its $\zeta$ was the only large one, and the model shrinks it towards the
others.

![recovery](../figures/model_recovery.png)

## 7. Results on my data

Everything here is from [`results/model.md`](../results/model.md).

### The one-factor model doesn't fit my ratings

Even with all 350 ratings, the one-factor model says gpt-oss-120b would get 62.9 [52.5,
73.0] from me on its 50 items. I gave it 86.5. It says 56.0 [46.0, 66.0] for
gpt-oss-20b, which I gave 69.5, and 22.4 for sft05-all, which I gave 11.0. The
posterior predictive check makes it plain: the one-factor model expects 10–30% of
gpt-oss-120b's ratings to be 1s, and I gave one.

The reason is that the scorers can barely tell gpt-oss-120b from the salamandra systems.
Its harness mean is 90 against their 72, but the systems are nearly all at the ceiling
of most scorers, so the scorers place them close together in $q$. The scorers carry
far more information than my ratings in total, so the shared $q$ follows the scorers
and my ratings get explained as noise. With one factor there is nowhere else for "this
system is much better than the scorers think" to go.

The content term gives it somewhere. With it, the fit on the rated systems is good
(gpt-oss-120b 83.3 [73.5, 91.5], gpt-oss-20b 69.5 [58.0, 80.0], sft05-all 12.0 [5.5,
20.0]) and the rating distributions nearly all pass the predictive check. The estimated
content effects, in units of my rating noise: $\zeta$ = −1.0 to −1.1 for the 0.5B
systems, −0.7 for base-fewshot, −0.6 to −0.3 for the salamandra ones, +0.5 for
gpt-oss-20b and +1.0 for gpt-oss-120b. $\rho$ = 0.9 [0.0, 1.7]: content tends to go
with form, but seven systems can't say how strongly. $\tau_\zeta$ = 0.6 [0.3, 1.0].

### Calibration curve

![calibration](../figures/model_calibration.png)

Left: single responses grouped by harness score. Right: systems.

| harness score of a response | responses | my mean rating (n) | model, those same responses |
|---|---|---|---|
| 0 | 964 | 5.8 (99) | 16.4 [14.3, 18.9] |
| (0, 50) | 451 | 6.4 (35) | 10.6 [8.2, 13.4] |
| [50, 80) | 97 | 25.0 (12) | 33.3 [26.9, 39.7] |
| [80, 90) | 325 | 41.4 (32) | 36.3 [33.0, 40.1] |
| [90, 100) | 510 | 58.5 (62) | 52.4 [48.1, 56.6] |
| 100 | 826 | 65.9 (115) | 59.2 [56.0, 62.5] |

A response the harness gives 100 is worth about 66 on my scale, and those 115 responses
got every rating from 1 to 5. That's the ceiling: once everything passes, the harness
can't see what's left. A harness 0 mostly does mean a bad response (5.8). But three of
gpt-oss-20b's eight harness-0 answers got a 3, 4 or 5 from me, so even that isn't
certain. For single responses the harness is a good detector of failure and a poor
measure of quality.

For systems (right panel) the five weak ones sit 18 to 42 points under the diagonal,
gpt-oss-20b 10 points under and gpt-oss-120b on it. The model's curve is flatter than
my ratings at both ends (16 vs 6 at harness 0, 59 vs 66 at harness 100), which is a
real misfit (section 8).

### Corrected leaderboard

Expected rating on my 0–100 scale over all 165 items, posterior mean and 95% interval.

| system | rated | harness | one factor | with content | mine (50 items) |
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

For the 12 systems I didn't rate, the content model's intervals are 36 to 64 points
wide. That is the honest answer. The scorers place these systems fairly precisely in
$q$ (the one-factor intervals are 7 to 12 points wide), but the model has learnt from
my seven systems that content can differ from form by about $\tau_\zeta = 0.6$
rating-noise units per system, and nothing about an unrated system tells it which way.
The one-factor intervals are narrow only because they assume that can't happen, and
the next two sections show that assumption fails.

What the leaderboard does support: the order of the posterior means is close to the
harness order, the scores are much lower than the harness says everywhere except at
the very top, and the unrated 0.5B fine-tunes and base-zeroshot have upper ends of 38
to 43. It can't separate salamandra-7b and qwen3.8-27b from each other, from
gpt-oss-20b, or from the salamandra-2b variants.

### Testing a prediction

Everything above is fitted to the systems I rated, so it can't show whether the model
works on a system it hasn't seen. To test that properly, I fitted everything on my
first six rated systems and wrote down a prediction for every unrated system
([`results/predictions.md`](../results/predictions.md)). I committed that file
(4ffaa2d) before rating anything new, so I couldn't adjust the predictions afterwards.
The file itself said every method would probably be too low for a strong system,
because only one of those six systems was strong.

Then I rated gpt-oss-20b on the same 50 items. I rated them with an assistant that
checked facts and suggested scores; I changed some. On a second look I also changed
four of my own scores, which moved the mean from 72.0 to 69.5. Both versions and my
notes are in `data/ratings_gpt-oss-20b.json`.

From [`results/prediction_check.md`](../results/prediction_check.md):

| method | predicted | error | 95% interval | contains my rating (69.5) |
|---|---|---|---|---|
| harness | 79.4 | +9.9 | - | - |
| isotonic | 43.7 | −25.8 | - | - |
| ridge | 49.6 | −19.9 | - | - |
| model, one factor | 49.4 | −20.1 | [39.0, 60.5] | no |
| model, with content | 57.4 | −12.1 | [19.5, 89.5] | yes |

- Every calibrated method was too low, by 12 to 26 points. They all learnt from five
  weak systems and one strong one, and gpt-oss-20b sits in between.
- The raw harness was the closest, 10 points too high. On the five weak systems it had
  been 18 to 42 points too high, so this is not because the harness is good. It is
  because gpt-oss-20b, like gpt-oss-120b, is good at things the scorers can't see.
- Only the with-content interval contained the truth, and it is 70 points wide. The
  one-factor interval was 21 points wide and missed by 9.

So the prediction went the way the file said it would, and the only interval that
contained the truth is the one that admits it barely knows.

### Leave one system out, with seven systems

For each rated system I hide its 50 ratings, refit, and predict my mean rating on its
50 items. Its scorer values stay in, as they would for a new system. The gpt-oss-20b row
is the same set-up as the committed prediction, but with a different seed and fewer
draws, so it differs from it by under half a point.

| system | mine | harness | isotonic | ridge | one factor | with content |
|---|---|---|---|---|---|---|
| base05-zeroshot | 7.5 | 25.1 | 17.0 | 16.3 | 16.0 [9.0, 23.5] miss | 9.3 [0.0, 36.5] |
| sft05-all | 11.0 | 40.3 | 27.1 | 26.5 | 26.9 [18.0, 36.0] miss | 23.3 [4.0, 58.5] |
| base-fewshot | 17.0 | 47.2 | 28.7 | 36.5 | 24.4 [16.0, 33.0] | 19.4 [2.0, 53.5] |
| sala-mixed | 31.5 | 73.2 | 45.4 | 44.9 | 47.8 [37.5, 58.5] miss | 53.0 [22.5, 84.0] |
| salamandra-2b | 39.5 | 74.9 | 45.4 | 45.9 | 47.1 [36.5, 57.5] | 52.9 [19.0, 85.0] |
| gpt-oss-20b | 69.5 | 79.4 | 43.7 | 49.6 | 49.4 [38.5, 60.5] miss | 57.1 [20.0, 89.0] |
| gpt-oss-120b | 86.5 | 89.8 | 50.6 | 50.8 | 50.9 [40.5, 61.5] miss | 58.4 [24.5, 88.0] |

| method | mean abs. error | max abs. error | mean error | 95% interval covers | mean width |
|---|---|---|---|---|---|
| harness | 23.9 | 41.7 | +23.9 | - | - |
| isotonic on harness, other 6 systems | 17.0 | 35.9 | −0.6 | - | - |
| ridge on scorer features, other 6 systems | 17.0 | 35.7 | +1.1 | - | - |
| model, one factor | 15.9 | 35.6 | +0.0 | 2 of 7 | 19.2 |
| model, with content | 13.1 | 28.1 | +1.6 | 7 of 7 | 57.5 |

This is mostly a negative result, and I think it's the most useful one here.

- Two strong systems are still not enough. With six systems I thought one or two more
  strong ones would fix the gpt-oss-120b problem. They don't. With gpt-oss-120b held
  out, every method that learns from the other six says about 51 to 58; I gave 86.5.
  With gpt-oss-20b held out, they say 44 to 57; I gave 69.5. The raw harness is the
  closest for both.
- The clearest evidence that the harness level doesn't decide my rating:
  salamandra-2b has a harness of 74.9 on my items and I rated it 39.5; gpt-oss-20b has
  79.4 and I rated it 69.5. Five harness points apart, thirty rating points apart. No
  increasing map from harness to rating can get both right, and the scorer features
  don't separate them either (ridge says 45.9 and 49.6).
- Adding a second strong system made the weak ones worse. The harness-based baselines
  and the one-factor model now predict all five weak systems higher than with six
  systems, and the one-factor interval misses base05-zeroshot too. On the five weak systems the model's point predictions are about as good as
  isotonic (mean absolute error 11.1 against 11.4), so the measurement model doesn't
  buy much accuracy there.
- The one-factor intervals are too narrow: they miss 5 of 7. The content model's
  intervals cover all 7, but they are about 58 points wide, so they mostly say
  "somewhere between bad and good". It has the smallest mean error (13.1), but with
  intervals that wide the point prediction doesn't mean much.

So the harness's error is specific to each system and doesn't carry over from the
systems I rated to a new one. The model can't measure an unrated system to within a
few points. What it can do is say how uncertain that is, which neither the raw harness
nor a calibration curve does. For a system I actually care about, the answer is to
rate some of its answers and use PPI (`docs/ppi.md`), which says how few I need.

### Which scorers carry information, and where

![information](../figures/model_information.png)

Each panel is the Fisher information about $q$ in one reading of one scorer, against
$q$ (centred at the mean response; one unit is one sd of my rating noise). The ticks at
the bottom are the systems' mean $q$; the dashed line is one of my ratings at its most
informative (0.90).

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

- The language checks (language, lexical_purity, complete, no_loop) peak well below
  where any of my systems sit. They tell broken answers from working ones, and by the
  level of my weakest system they have nothing left to say. This is the censoring story
  in numbers.
- Only chrf (translation only) and contains_answer (factual QA only) still carry real
  information around the two gpt-oss systems. Both compare against a reference answer,
  so they look at content, not just form.
- json_valid and non_empty carry almost nothing ($\lambda$ = 0.13 and 0.01): nearly
  every system produces valid JSON and non-empty answers, whatever their quality.
- Averaged over a response's scorers, the information falls from 6.2 at the weakest
  rated system to 3.0 at the strongest. That is still more than one rating, but it is
  information about form, and the start of section 7 showed form isn't what separates
  the strong systems.

So single scorers are the other way round from how the harness looks as a whole: they
are informative at the bottom and saturate at the top. My reading is that the harness
looks accurate at the top only because the gpt-oss systems are also good at the things
the scorers can't see. The leave-one-system-out results say the same.

### Posterior predictive checks

![PPC](../figures/model_ppc.png)

- Scorer pass and fail rates are reproduced for every scorer except chrf, which never
  hits 0 in the data (the model expects 2–5%) and hits exactly 1 more often (14% against
  8–13%). chrf is a bounded overlap score rather than a clipped normal, so the Tobit is
  only an approximation for it. lexicon at 0 is also flagged, but only just (0.12 at
  the top of the range).
- Rating distributions: the one-factor model fails for gpt-oss-120b (4 of 5 categories
  outside the 95% range), gpt-oss-20b (too few 1s), sft05-all and salamandra-2b. The
  content model is just outside for two: salamandra-2b's 2s (34% against 8–30%) and
  gpt-oss-120b's 4s (32% against 8–30%).
- Harness means recomputed from replicated scorer values come out too low for 5 of the
  19 systems in both versions, e.g. base-fewshot 41.3 against [28.3, 41.0]. The real
  value is never below the range. Given $q$ the model makes the scorers fail
  independently. In the data, failures cluster in the same responses (an answer in
  Spanish fails language, lexicon and lexical_purity together), so fewer responses get
  hit by the harness's gate than the model expects.

## 8. What the model gets wrong

- **Unrated systems are barely measured.** The content term is what lets the model fit
  my ratings, and it is also why it can't say much about a system I didn't rate. A
  second strong system didn't change that (section 7): the harness misses something
  different for each system. That is the real limit, not the sampler.
  [`docs/gp.md`](gp.md) lets related systems share their content term, which helps
  for fine-tunes of a base model I rated and not otherwise.
- **Response-level calibration is too flat.** The model gives harness-0 responses 16
  where I gave 6, and harness-100 responses 59 where I gave 66. A linear-Gaussian link
  can't represent "one failed check sinks the answer" as sharply as it happens. A model
  with a gate (my rating at most some function of the worst scorer) would be the next
  thing to try.
- **Scorer failures are correlated given $q$.** A second form factor, or one per bucket,
  would probably fix the harness PPC.
- **Item difficulty is the same for every system.** A strong system and a weak one can
  find different items hard; there's no system × item interaction.
- **The abstention fill for agreement is approximate**, and chrf isn't really a clipped
  normal.
- **The scale of $q$ is weakly identified**, so $\lambda_k$ and $\sigma$ on their own
  lean on their priors (section 6). Quantities on my rating scale are fine.

## 9. Where this comes from

My MSc thesis was on MCMC path sampling with Gibbs (heat-bath) updates for
energy-based models: restricted Boltzmann machines, where each unit is redrawn from its
exact conditional given the rest. The sampler here is the same idea on a different
model: latent variables that make each conditional easy, updated block by block. Two
things I learnt from it carried over: plain single-site updates can be correct and still
useless when variables are strongly coupled, and the fix is to change what you update
(integrate something out, or move several things at once) rather than to run longer.

## References

- Albert, J. and Chib, S. (1993). Bayesian analysis of binary and polychotomous response
  data. *JASA* 88.
- Cowles, M. K. (1996). Accelerating Monte Carlo Markov chain convergence for
  cumulative-link generalized linear models. *Statistics and Computing* 6.
- Liu, J. S. and Wu, Y. N. (1999). Parameter expansion for data augmentation. *JASA* 94.
- Liu, J. S. and Sabatti, C. (2000). Generalised Gibbs sampler and multigrid Monte Carlo
  for Bayesian computation. *Biometrika* 87.
- van Dyk, D. A. and Park, T. (2008). Partially collapsed Gibbs samplers. *JASA* 103.
- Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018). Validating
  Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. and Bürkner, P.-C. (2021).
  Rank-normalization, folding, and localization: an improved R-hat. *Bayesian Analysis*
  16.
- Tobin, J. (1958). Estimation of relationships for limited dependent variables.
  *Econometrica* 26.
