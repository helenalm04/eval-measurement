# A kernel over systems

The content model in [`docs/model.md`](model.md) can't say much about a system I
haven't rated. Its content term is $\zeta_s \sim N(\mu_\zeta + \rho\,\theta_s,
\tau_\zeta^2)$, independently for every system, so the only thing that tells one unrated
system's $\zeta$ from another's is $\theta_s$. And $\theta_s$ comes from the scorers,
which are exactly what missed $\zeta$. That is why the unrated systems' intervals were
36 to 64 points wide.

But my systems aren't unrelated. Seven of the twelve I didn't rate are another variant
of a base model I rated in some form: three more LoRA runs of Qwen2.5-0.5B, the
zero-shot base and a LoRA run of the Qwen2.5-1.5B I rated with few-shot prompts, and two
more salamandra-2b variants. A fine-tune on 600 examples doesn't teach a model new facts,
so whatever the scorers miss about the base model they probably miss about its
fine-tunes too. This page puts that into the prior: a Gaussian process over systems, so
that rating one system tells the model something about its relatives.

Code: `correlation`, `Sampler.update_content_gp` and its helpers in
`src/evalmeasure/model.py`; families and sizes in `SYSTEM_INFO` in
`src/evalmeasure/data.py`. Numbers are from `scripts/fit_gp.py`
([`results/gp.md`](../results/gp.md)) and the checks from `scripts/check_model.py`
([`results/model_checks.md`](../results/model_checks.md)).

## 1. The model

Everything in `docs/model.md` stays, except the prior on $\zeta$, which becomes joint
over the systems:

$$\zeta \sim N\big(\mu_\zeta \mathbf 1 + \rho\,\theta,\ \tau_\zeta^2 C\big), \qquad
C(s, s') = \varepsilon\,[s = s'] + (1 - \varepsilon)\,[f_s = f_{s'}]
\exp\!\left(-\frac{(x_s - x_{s'})^2}{2\ell^2}\right),$$

where $f_s$ is the model family and $x_s$ the log of the number of parameters in
billions.

- **Variants of one base model** (same family, same size: a fine-tune, a few-shot
  prompt) have correlation $1 - \varepsilon$. So $\varepsilon$ is the share of a
  system's content term that its own fine-tuning or prompting changes.
- **Within a family** the correlation falls off with the size ratio, with length-scale
  $\ell$ in log parameters. At $\ell = 1$, a model $e \approx 2.7$ times bigger has
  correlation $0.61(1 - \varepsilon)$.
- **Across families** the correlation is 0. Anything they share goes through
  $\mu_\zeta + \rho\,\theta$, as before.
- $C$ has 1 on its diagonal, so $\tau_\zeta$ still means the spread of one system's
  content term around the line. With $\varepsilon = 1$, $C$ is the identity and this is
  the content model exactly.
- $C$ is positive definite for $\varepsilon > 0$: within a family the squared-exponential
  part is a valid kernel on $x$, the family indicator makes it block-diagonal, and
  $\varepsilon I$ is strictly positive.

The families and sizes are my judgement, listed in `SYSTEM_INFO`:

| family | systems (size) |
|---|---|
| qwen2.5 | base05-zeroshot, sft05-600, sft05-long, sft05-3ep, sft05-all (0.5B); base-zeroshot, base-fewshot, sft-600 (1.5B); qwen3b-base (3B), qwen7b-base (7B), qwen14b-base (14B) |
| salamandra | salamandra-2b, sala-fewshot, sala-mixed, sala-constraints (2B); salamandra-7b (7B) |
| gpt-oss | gpt-oss-20b (21B), gpt-oss-120b (117B) |
| qwen3.8 | qwen3.8-27b (27B) |

Two choices there matter. gpt-oss is mixture-of-experts, and I use its total size; only
3.6B and 5.1B parameters are active per token, which would put the two much closer. And
I count qwen3.8-27b as its own family, because it's a newer generation trained on
different data; putting it in qwen2.5 would let the model borrow from systems that are
probably not much like it.

**Priors.** $\varepsilon \sim \mathrm{Beta}(1, 1)$, uniform, because I had no idea how
much a LoRA run changes content. $\log \ell \sim N(0, 0.5^2)$, so 95% of the prior mass
has $\ell$ between 0.38 and 2.7: from "a model twice the size is nearly unrelated" to
"the whole family moves together". The ratings say little about $\ell$ (there are only
two rated pairs in one family with different sizes), so I report its posterior next to
this prior.

## 2. What changes in the sampler

Only the steps that touch $\zeta$, $\mu_\zeta$, $\rho$, $\tau_\zeta$ and the rated
systems' $\theta$. $R$ is the set of rated systems, $K = \tau_\zeta^2 C_{RR}$ and
$m = \mu_\zeta + \rho\,\theta$.

**Unrated systems stay out of the state.** As in the content model, an unrated
system's $\zeta$ has no data, and integrating a Gaussian process over points with no
data just drops them: the rated systems' $\zeta_R$ are $N(m_R, K)$ whatever happens to
the others. So the state holds $\zeta_R$ only. When recording a draw I draw the unrated
ones from the Gaussian conditional (kriging),

$$\zeta_U \mid \zeta_R \sim N\!\big(m_U + K_{UR}K_{RR}^{-1}(\zeta_R - m_R),\ K_{UU} - K_{UR}K_{RR}^{-1}K_{RU}\big).$$

That conditional is where the borrowing happens: an unrated fine-tune of a rated base
model gets its mean pulled towards the base model's $\zeta$ and its variance cut, and a
system in a family with nothing rated gets its prior back.

**$\theta_R$ jointly.** In the content model each rated $\theta_s$ appears in its own
$\zeta_s$ prior term. Now $-\tfrac12(\zeta_R - \mu_\zeta - \rho\theta_R)^\top K^{-1}
(\zeta_R - \mu_\zeta - \rho\theta_R)$ couples them. With $q$ integrated out as in
section 3.7 of `docs/model.md`, the rated $\theta$'s are jointly normal with

$$\text{precision} = \mathrm{diag}(\text{3.7's precision without the } \zeta \text{ term}) + \rho^2 K^{-1},
\qquad \text{linear term} = \text{3.7's linear term} + \rho\,K^{-1}(\zeta_R - \mu_\zeta).$$

Unrated systems' $\theta$ are drawn one at a time as before.

**$\zeta_R$ jointly.** The prior gives precision $K^{-1}$ and linear term $K^{-1} m_R$;
each of the $n_s$ ratings of system $s$ adds 1 to its precision and $y^*_r - q_r$ to its
linear term. So $\zeta_R$ is normal with precision $K^{-1} + \mathrm{diag}(n_s)$.

**$(\mu_\zeta, \rho)$** is a regression of $\zeta_R$ on $(1, \theta_R)$ with correlated
noise $K$, so generalised least squares: precision $\mathrm{diag}(1, 1) + X^\top K^{-1}X$,
linear term $X^\top K^{-1}\zeta_R$.

**$(\varepsilon, \ell)$ with $\tau_\zeta^2$ integrated out (Metropolis).** With
residuals $e = \zeta_R - \mu_\zeta - \rho\theta_R \sim N(0, \tau_\zeta^2 C_{RR})$ and
$\tau_\zeta^2 \sim \mathrm{IG}(a, b)$,

$$\int N(e;\, 0, \tau^2 C)\,\mathrm{IG}(\tau^2;\, a, b)\,d\tau^2 \ \propto\
|C|^{-1/2}\left(b + \tfrac12 e^\top C^{-1} e\right)^{-(a + |R|/2)}.$$

I do random-walk Metropolis on $u = (\mathrm{logit}\,\varepsilon, \log \ell)$. The Beta
prior times the Jacobian $\varepsilon(1 - \varepsilon)$ of the logit is
$\varepsilon^{a_\varepsilon}(1 - \varepsilon)^{b_\varepsilon}$; the prior on $\log\ell$
is already on that scale. The step size is tuned in warm-up for about 30% acceptance.
Integrating $\tau_\zeta$ out matters for the same reason as in section 3.1 of
`docs/model.md`: given $\tau_\zeta$, the kernel and $\tau_\zeta$ hold each other in place.

**$\tau_\zeta^2$**, drawn right after, from
$\mathrm{IG}(a + |R|/2,\ b + \tfrac12 e^\top C_{RR}^{-1} e)$. Drawing what the
previous step integrated out before anything else uses it is the condition for a
partially collapsed sampler (van Dyk and Park, 2008).

**The moves of section 3.11 don't change.** The location shift, content shift, stretch
and the systems-against-items shift all keep $\zeta_R - \mu_\zeta - \rho\theta_R$ fixed,
so the Gaussian process prior is the same before and after, and their conditionals are
exactly as in the content model.

Each update costs a few 7 × 7 or 19 × 19 matrix operations. A sweep takes about 7% longer
than in the content model.

## 3. Checks

**Unit tests** (`tests/test_model.py`), each against a calculation that doesn't share code
with the sampler:

- the kernel's values for variants, same-family and other-family pairs, and that
  $\varepsilon = 1$ gives the identity;
- the $\zeta_R$ and $(\mu_\zeta, \rho)$ updates: the full joint density, perturbed along
  each block, changes by exactly the quadratic the update assumes;
- the joint $\theta_R$ update against a Schur complement of the joint precision of
  $\theta_R$ and every $q_r$ of those systems;
- the $(\varepsilon, \ell)$ target against integrating $\tau_\zeta^2$ out on a grid;
- the $\tau_\zeta^2$ conditional against the joint density;
- the kriging conditional against conditioning through the joint precision matrix, and
  that an unrated copy of a rated system has a smaller variance while a system with no
  rated relative keeps its prior one;
- with $\varepsilon = 1$, the $\zeta$ update is the content model's;
- the location, content and stretch moves against the joint density, as for the other
  models.
- **Simulation-based calibration**, the same set-up as for the content model: 400 data
  sets drawn from the prior, 8 systems in three families, with two unrated copies of
  rated systems and a family with nothing rated. See section 4.

## 4. Results

From [`results/gp.md`](../results/gp.md). The content model is refitted there with the
same seeds as in `results/model.md`, and its numbers come out the same.

### The sampler

4 chains × (1,000 + 2,000) sweeps. Every parameter has R-hat ≤ 1.018. The kernel's
$\varepsilon$ and $\ell$ have bulk ESS of at least 480, about the same as the scorer
slopes, which were already the slowest part. The unrated systems' $\zeta$, drawn by
kriging, have ESS above 3,300.

Simulation-based calibration ([`results/model_checks.md`](../results/model_checks.md),
`figures/gp_sbc.png`): 15 of the 16 quantities have uniform ranks, including
$\varepsilon$, $\ell$, the score of an unrated copy of a rated system and the score of
a system with no rated relative. $\sigma$ came out at p = 0.011, with slightly too many
ranks in both end bins. With 16 tests a p that low turns up about one time in six by
chance, so I ran another 400 data sets with fresh seeds (a one-off, not in `results/`):
there $\sigma$ had p = 0.26 with no U shape, and every quantity had p above 0.1. I read
the first one as chance.

### What the ratings say about the kernel

| | prior | posterior |
|---|---|---|
| $\varepsilon$ | 0.5 [0.03, 0.98] | 0.4 [0.0, 0.9] |
| $\ell$ | 1.1 [0.4, 2.7] | 1.3 [0.4, 2.9] |
| $\tau_\zeta$ | | 0.6 [0.3, 1.0] (content model: the same) |
| $\rho$ | | 0.7 [−0.3, 1.6] (content model: 0.9 [0.0, 1.7]) |

- $\varepsilon$ leans low, so variants of one base model share most of their content
  term: the fitted kernel gives base05-zeroshot and sft05-all, or salamandra-2b and
  sala-mixed, a correlation of 0.6 [0.1, 1.0]. But that rests on those two pairs, so
  the interval is wide.
- $\ell$ has hardly moved from its prior. Only two rated pairs differ in size within a
  family, so the ratings can't say how fast relatedness falls with size. Anything the
  model says about salamandra-7b or the bigger Qwen2.5 models from their smaller
  relatives comes from my prior, not from data.

### The leaderboard

![leaderboard](../figures/gp_leaderboard.png)

| unrated system | rated variant | with content | GP over systems |
|---|---|---|---|
| sft05-600 | base05-zeroshot, sft05-all | 11.9 [1.4, 37.7] | 9.8 [2.5, 24.6] |
| sft05-3ep | base05-zeroshot, sft05-all | 13.7 [1.8, 41.5] | 11.2 [3.0, 28.1] |
| sft05-long | base05-zeroshot, sft05-all | 14.4 [2.1, 42.9] | 11.9 [3.2, 29.3] |
| base-zeroshot | base-fewshot | 15.1 [2.1, 42.9] | 14.4 [3.7, 34.2] |
| sft-600 | base-fewshot | 21.7 [4.3, 54.5] | 20.0 [6.5, 41.8] |
| sala-constraints | salamandra-2b, sala-mixed | 46.6 [15.3, 79.3] | 38.1 [17.4, 65.5] |
| sala-fewshot | salamandra-2b, sala-mixed | 48.5 [17.0, 81.1] | 39.6 [18.9, 68.0] |

For the seven unrated systems that are variants of a rated base model, the intervals
shrink from 48 points wide on average to 34. The two salamandra-2b variants also move
down by about 9 points. In the content model their $\zeta$ comes from the line
$\mu_\zeta + \rho\,\theta$, and their scorer values put them on it next to
salamandra-2b. But salamandra-2b itself sits below the line (I rated it lower than its
form predicts), and the GP passes that on to its variants.

The other five unrated systems gain little or nothing. qwen3b-base, the closest in size
to a rated Qwen2.5 system, narrows from 49 to 44 points; the ones furthest from anything
rated get slightly wider: qwen3.8-27b from 62 to 68 points, qwen7b-base from 56 to 60,
qwen14b-base from 60 to 62, salamandra-7b from 62 to 64. With the GP, part of what used to be explained by the line
is explained by relatedness, so $\rho$ comes out smaller and less certain, and a system
with no rated relative leans on that weaker line.

### Held-out systems

The same leave-one-system-out test as in `docs/model.md`:

| system | mine | harness | with content | GP over systems |
|---|---|---|---|---|
| base05-zeroshot | 7.5 | 25.1 | 9.3 [0.0, 36.5] | 6.8 [0.0, 24.0] |
| sft05-all | 11.0 | 40.3 | 23.3 [4.0, 58.5] | 21.3 [6.0, 45.5] |
| base-fewshot | 17.0 | 47.2 | 19.4 [2.0, 53.5] | 19.2 [2.5, 51.0] |
| sala-mixed | 31.5 | 73.2 | 53.0 [22.5, 84.0] | 47.3 [21.0, 76.5] |
| salamandra-2b | 39.5 | 74.9 | 52.9 [19.0, 85.0] | 42.6 [17.0, 74.5] |
| gpt-oss-20b | 69.5 | 79.4 | 57.1 [20.0, 89.0] | 62.2 [22.5, 92.0] |
| gpt-oss-120b | 86.5 | 89.8 | 58.4 [24.5, 88.0] | 60.1 [24.5, 89.5] |

| model | mean abs. error | max abs. error | 95% interval covers | mean width |
|---|---|---|---|---|
| with content | 13.1 | 28.1 | 7 of 7 | 57.5 |
| GP over systems | 9.4 | 26.4 | 7 of 7 | 51.4 |

The error falls by about a third and the intervals still cover. The gains are where a
held-out system keeps a rated relative: salamandra-2b moves from 13 points off to 3,
sala-mixed from 22 to 16, and gpt-oss-20b from 12 to 7, borrowing from gpt-oss-120b,
which I rated well above its line. base-fewshot barely changes (19.4 to 19.2): its only
rated relatives are the 0.5B systems, a factor of 3 smaller.

That the gain comes from relatives is the point of the next test: hold out every rated
system of a group at once.

| held out together | system | mine | with content | GP over systems |
|---|---|---|---|---|
| both Qwen2.5-0.5B | base05-zeroshot | 7.5 | 14.7 [0.0, 52.5] | 13.7 [0.5, 47.5] |
| | sft05-all | 11.0 | 25.5 [3.5, 66.5] | 24.5 [4.0, 58.5] |
| both salamandra-2b | salamandra-2b | 39.5 | 59.2 [27.5, 87.0] | 58.2 [21.5, 89.5] |
| | sala-mixed | 31.5 | 58.0 [25.5, 86.0] | 57.4 [21.0, 89.5] |
| both gpt-oss | gpt-oss-20b | 69.5 | 41.9 [13.0, 75.5] | 39.8 [9.5, 77.5] |
| | gpt-oss-120b | 86.5 | 46.1 [14.0, 80.5] miss | 43.6 [10.5, 82.0] miss |

With no rated relative left, the two models agree, and both are as wrong as in
`docs/model.md`. So the kernel doesn't make the content term any easier to predict from
the scorers. It moves what one rated system says onto its relatives, which is the
"rate one, learn about its family" idea and nothing more.

### What this means for rating

The cheapest way to measure a family of fine-tunes is to rate one of them well and let
the others borrow, then rate a few of each to check. `docs/design.md` turns that into a
choice of what to rate next.

## 5. What it gets wrong

- **The kernel treats every variant alike.** A few-shot prompt and a LoRA run on 4,608
  examples get the same correlation with their base model. A kernel input for "how much
  training" would separate them, but two rated pairs can't learn it.
- **A fine-tune that improves form but not content still fools it.** Held out,
  sft05-all is predicted at 21 when I gave it 11. Its scorers went up after
  fine-tuning (harness 40 against 25 on my items), and through $\rho$ the model expects
  some of that to be content. It isn't: this is the same fine-tune where the harness
  said +13 points over all 165 items and my ratings +3 to +4.
- **$\ell$ is my prior.** What the model says about a different size in a family I
  rated is only as good as the guess that relatedness halves somewhere around a factor
  of 3 or 4 in size.
- **The families and sizes are my judgement**, in particular using gpt-oss's total
  size and keeping qwen3.8-27b in its own family.

## References

- Rasmussen, C. E. and Williams, C. K. I. (2006). *Gaussian Processes for Machine
  Learning*. MIT Press. Chapter 2 for the conditional (kriging) formulas, chapter 4 for
  sums and products of kernels.
- van Dyk, D. A. and Park, T. (2008). Partially collapsed Gibbs samplers. *JASA* 103.
- Talts, S., Betancourt, M., Simpson, D., Vehtari, A. and Gelman, A. (2018). Validating
  Bayesian inference algorithms with simulation-based calibration. arXiv:1804.06788.
