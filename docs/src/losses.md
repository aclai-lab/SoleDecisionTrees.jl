```@meta
CurrentModule = SoleDecisionTrees
```

# Split criteria

A decision tree is grown greedily. At every node it tries each feature and each
threshold, scores the two-way partition each one induces, and keeps the best
one. The function that does the scoring is the *split criterion*, called the
*loss* in this package. It decides what "best" means, so it shapes the whole
tree: which features end up near the root, how balanced the splits are, how the
tree treats rare classes or skewed targets, and when it stops.

SoleDecisionTrees makes the criterion a type parameter of the model. There are
seven classification criteria and five regression criteria, and the interface
is open, so you can add your own. This page covers:

- how a loss plugs into the split search, and what each interface function
  computes ([How a loss drives the split search](@ref));
- every built-in criterion, with its definition, how the code computes it, its
  parameters, pros, cons, typical uses and literature
  ([Classification criteria](@ref), [Regression criteria](@ref));
- a [Cheat sheet](@ref) for choosing between them;
- runnable [Examples](@ref "Worked examples") that compare criteria on the same data;
- how to [write your own loss](@ref "Writing a custom loss");
- the places where the implementation departs from the textbook definitions
  ([Implementation notes and caveats](@ref)).

To select a loss, pass it to [`DecisionTreeSetup`](@ref "Configuration"):

```julia
DecisionTreeSetup(Classifier, Hellinger)
DecisionTreeSetup(Regressor, Tweedie{1.3})
```

See [Configuration](@ref) for every other setting.

## How a loss drives the split search

### The loss hierarchy

Every criterion is a singleton type, or a parametric type for the
one-parameter families, below an abstract supertype that fixes the learning
task:

```
AbstractLoss
├── ClassificationLoss
│   ├── Gini
│   ├── Entropy
│   ├── DKM
│   ├── Twoing
│   ├── Hellinger
│   ├── Tsallis{Q}
│   └── Renyi{Q}
└── RegressionLoss
    ├── Anova
    ├── FriedmanMSE
    ├── Poisson
    ├── Gamma
    └── Tweedie{P}
```

`DecisionTreeSetup(method, loss)` checks that the loss sits under the
method's branch, `ClassificationLoss` for `Classifier` and `RegressionLoss` for
`Regressor`, and throws an `ArgumentError` naming both otherwise.

The loss is stored as the type parameter `L` of `DecisionTreeSetup{L,T}` and
`SoleDecisionTree{L,T}` (and of `RandomForestSetup{L,T}` and
`SoleRandomForest{L,T}`). All the scoring functions take
the loss *type* (`::Type{Gini}`) as their first argument, so Julia compiles a
separate, fully specialised split search for each criterion. Picking a loss
costs nothing at run time, and the inner loop contains no dynamic dispatch.

For the parametric families, the parameter is part of the type: `Tsallis{2}`,
`Renyi{0.5}`, `Tweedie{1.3}`. `DecisionTreeSetup` converts it to the tree's
floating-point type (`Tsallis{2}` becomes `Tsallis{2.0f0}` under the default
`Float32`). A bare `Tsallis`, `Renyi` or `Tweedie` gets the default parameter:
`2.5`, `2.5` and `1.5` respectively. The parameters are also validated there:
the Tsallis order must be positive, the Rényi order non-negative, and the
Tweedie power is checked as described in [Tweedie](@ref). All three must be
finite, and an invalid one throws an `ArgumentError`.

### Classification: weighted class counts

Classification criteria never look at individual samples. For a node they
receive the vector of *weighted class counts*

```math
n_k = w_k \cdot \#\{\, i \in \text{node} : y_i = k \,\}, \qquad N = \sum_k n_k ,
```

where ``w_k`` is the weight of class ``k``. The class proportions are
``p_k = n_k / N``. During the threshold scan the package keeps these counts for
the left and right sides, ``n^L_k`` and ``n^R_k`` (with ``N_L`` and ``N_R``),
and updates them as the threshold moves, so scoring one candidate costs
``O(K)`` for ``K`` classes, whatever the node size.

!!! note "Class weights"
    The weights are **per class**, not per sample. A single tree defaults to
    unit weights (`balance_weights=None`), so every criterion on this page sees
    the raw class frequencies. With `balance_weights=Classes` the weights are
    *balanced*: ``w_k = n / (K\,c_k)``, where ``c_k`` is the number of training
    samples of class ``k``, so every class carries the same total weight
    ``n/K``, as with scikit-learn's `class_weight="balanced"`. A random forest
    defaults to `SubSamples`, which balances each tree on its own bootstrap
    sample. You can also pass the weights explicitly:
    `SoleDecisionTree(setup, X, y; w=[1.0, 5.0])`.

### Scoring a classification split

A classification loss implements two functions, plus a third for criteria
that aren't impurities:

- `noderisk(L, nc, nt)` returns the impurity ``I(p)`` of a node with class
  counts `nc` (``n_k``) and total `nt` (``N``). It is stored on every node of
  the fitted graph (multiplied by ``N``) as `Node.impurity`.
- `nodescore(L, ncl, ncr, nl, nr)` scores a candidate split. Higher is better.
  For an additive impurity it is minus the weighted impurity of the children:

  ```math
  \operatorname{score}(s) = -\bigl(N_L\, I(p^L) + N_R\, I(p^R)\bigr).
  ```

  Since the parent's impurity is the same for every candidate at a node,
  maximising this is the same as maximising the classic impurity decrease.
- `gain(L, score, ncl, ncr, nl, nr)` converts the winning score into an
  *impurity decrease* for the stopping rule (see below). For additive
  impurities it returns the score unchanged.

`Twoing` and `Hellinger` take the special path. Their score isn't a weighted
impurity: twoing measures how far apart the two children's class distributions
are, and Hellinger measures a distance between per-class distributions. So:

- `nodescore` returns the twoing value or the Hellinger distance directly;
- `noderisk` is the Gini impurity, which is what `Node.impurity` reports for
  trees grown with these two criteria;
- `gain` returns the Gini score of the chosen split. The split is *chosen*
  by twoing or Hellinger, but the stopping rule *measures* it on the Gini
  scale. That gives `min_purity_increase` one meaning for every
  classification loss.

### Regression: sufficient statistics

Regression criteria are written in terms of running sums, so the threshold scan
stays ``O(1)`` per candidate. All the deviances used here can be put in the
form

```math
D(\text{node}) = \sum_{i \in \text{node}} a(y_i) + n\, h(\bar y),
```

where ``\bar y`` is the node mean, which is also the leaf prediction. The
reduction a split buys,

```math
\Delta(s) = D(\text{parent}) - D(L) - D(R)
          = n\,h(\bar y) - n_L\,h(\bar y_L) - n_R\,h(\bar y_R),
```

then depends only on the sizes and target sums of the two sides, because the
``a(y_i)`` terms cancel. Three functions implement this:

The sums aren't taken over the raw targets. Before anything is summed, each
node's targets are normalised to

```math
z_i = \frac{y_i - c}{s},
```

with the shift ``c`` and the scale ``s`` given by `targetshift(L, m)` and
`targetscale(L, m)` for the node mean ``m``:

- `Anova` and `FriedmanMSE` centre the targets (``c = m``, ``s = 1``). Least
  squares is invariant to a shift of the target.
- `Gamma`, `Poisson` and `Tweedie` divide them by the mean as well
  (``c = s = m``, so that ``y_i = m(1 + z_i)``). The deviances aren't
  shift-invariant, but they scale: ``D(c\,y; c\,\mu) = c^{2-p} D(y; \mu)``
  for the variance power ``p`` (1 for `Poisson`, 2 for `Gamma`). So they are
  computed on ``1 + z_i`` and multiplied by `riskscale(L, s)`, which is
  ``s^{2-p}``, to get back to the units of the target.

Without this, the scores are differences of sums that are large next to their
difference when the mean is large relative to the spread:
``\sum y_i^2 - (\sum y_i)^2/n`` is exactly zero in `Float32` for a mean of
``10^6`` and a spread of 0.5, and the deviances cancel the same way in
``\sum \log y_i`` and in the ``n \log \bar y`` terms of ``\Delta(s)``. On
``z`` every sum is about as small as the spread. The deviance formulas are
written with `log1p` and `expm1`, so the terms that are linear in ``z``, which
cancel in exact arithmetic, are never formed. The leaf prediction is
``c + s\,\bar z``.

Three functions implement the criterion, all on the scale of ``z``:

- `riskterm(L, z)` returns ``a``, the per-sample term. It is accumulated once
  per node into the variable the code calls `tssq` (it is the sum of squares
  only for least squares; for `Gamma` it is ``\sum \log(1 + z_i)``, for
  `Poisson` ``\sum (1 + z_i)\log(1 + z_i)``, for `Tweedie`
  ``\sum ((1 + z_i)^{2-p} - 1)``).
- `noderisk(L, tsum, tssq, nsamples)` returns the node deviance ``D`` (clamped
  at zero) from ``\sum z_i`` and `tssq`. Multiplied by `riskscale`, it is
  stored as `Node.impurity`, in the units of the target's deviance.
- `splitscore(L, lsum, rsum, nl, nr, tsum, nsamples)` returns ``\Delta(s)``
  from the sides' sums of ``z``. It returns `-Inf` if either side is empty,
  and also where a side's deviance is undefined: for `Gamma`, and for `Tweedie`
  with ``p > 2``, when a side's mean is not positive. For `Poisson` and for
  `Tweedie` with ``1 < p < 2`` an all-zero side has zero deviance and is scored
  normally.

Regression has no sample or class weights: ``n`` is a plain count.

### Choosing the split and stopping

At each node, the search:

1. visits features in index order and, for each, sorts the node's samples by
   that feature;
2. considers a threshold between each pair of distinct consecutive values, and
   skips candidates that would leave fewer than `min_samples_leaf` samples on
   either side;
3. keeps a candidate only if its score beats the best so far by a margin
   that covers rounding: `eps(T)` for classification and least squares, and
   ``\text{eps}(T) \sum_i |z_i|`` for the deviances, whose scores on ``z``
   can be far below one. Ties therefore go to the lowest feature index, and
   within a feature to the lowest threshold. Two candidates whose exact scores
   are equal, such as the same partition reached through two features, can
   still compute a little differently, and then rounding decides;
4. places the threshold halfway between the two values.

The node then becomes a leaf if the best split doesn't improve enough:

| Task | Split is kept when |
|---|---|
| classification | ``N\,I(p) + \operatorname{gain}(s^\star) \ge \texttt{min\_purity\_increase} \cdot N`` |
| regression | ``\Delta(s^\star) \ge \texttt{min\_purity\_increase} \cdot n`` |

For classification, ``N\,I(p) + \operatorname{gain}`` is the weighted
impurity decrease
``N I(p) - N_L I(p^L) - N_R I(p^R)``. The rule therefore reads "the impurity
decrease per unit of weight is at least `min_purity_increase`". For regression,
``\Delta`` is in the units of the deviance, so the same `min_purity_increase`
means different things for different losses and for different target scales
(see [Target scale and the stopping rule](@ref)).

A regression node is also a leaf when its deviance is below what rounding
resolves: ``n \cdot \text{eps}(T)`` for least squares, and
``n \cdot \text{eps}(T)^2`` on the scale of ``z`` for the deviances, where a
node's deviance is about ``\sum z_i^2`` and is computed with an error of about
``\text{eps}(T) \sum |z_i|``.

## Classification criteria

All formulas below use the weighted proportions ``p_k = n_k/N`` defined above.
For reference, here are the node impurities of a two-class node, with ``p`` the
share of the first class:

| ``p`` | Gini | Entropy (nats) | DKM | Tsallis ``q=2.5`` | Rényi ``q=2.5`` |
|---|---|---|---|---|---|
| 0.5 | 0.500 | 0.693 | 1.000 | 0.431 | 0.693 |
| 0.2 | 0.320 | 0.500 | 0.800 | 0.273 | 0.351 |
| 0.05 | 0.095 | 0.199 | 0.436 | 0.080 | 0.085 |

### Gini

```math
I_{\text{Gini}}(p) = 1 - \sum_{k=1}^{K} p_k^2 = \sum_{k} p_k (1 - p_k).
```

**Intuition.** The probability of misclassifying a random sample if you label
it at random according to the node's class distribution. It is zero for a pure
node and largest, ``1 - 1/K``, for a uniform one.

**Implementation.** `noderisk(Gini, …)` computes
``\sum_k n_k (N - n_k) / N^2``, the same quantity without forming
proportions. The split score is ``-(N_L I_L + N_R I_R)``. This is the usual
CART definition, as in DecisionTree.jl and scikit-learn's `criterion="gini"`
(the test suite checks split scores against DecisionTree.jl's own loss
functions).

**Parameters.** None.

**Pros.**
- Cheap: only multiplications, no logarithms.
- Smooth and strictly concave, so a split never increases the weighted
  impurity, and every split that changes the class mix strictly decreases it.
- In practice it chooses the same split as entropy in the vast majority of
  cases; Raileanu & Stoffel (2004) found the two disagree in only about 2% of
  cases.

**Cons.**
- Tends to favour splits that isolate the largest class in its own branch
  (Breiman, 1996). That is usually what you want, but on many-class problems it
  can postpone splits that separate groups of classes.
- Under raw class frequencies it is dominated by the majority class. Balanced
  class weights (`balance_weights=Classes`) largely offset this.

**Typical use.** The general-purpose default of CART; a good first choice
whenever fit time matters.

**References.** Breiman et al. (1984), ch. 4; Breiman (1996); Raileanu &
Stoffel (2004).

### Entropy

```math
I_{\text{H}}(p) = -\sum_{k=1}^{K} p_k \log p_k ,
\qquad \text{gain}(s) = I_{\text{H}}(p) - \frac{N_L}{N} I_{\text{H}}(p^L)
                                         - \frac{N_R}{N} I_{\text{H}}(p^R).
```

**Intuition.** The Shannon information content of the node's class label: the
expected number of nats (or bits) needed to identify the class of a sample. A
split's *information gain* is how much observing the split outcome reduces
that uncertainty.

**Implementation.** `noderisk(Entropy, …)` computes
``\log N - \frac{1}{N}\sum_k n_k \log n_k``, which equals ``-\sum p_k\log p_k``
and needs one logarithm per non-empty class instead of a division and a
logarithm per class. Empty classes contribute zero (the usual
``0 \log 0 = 0`` convention).

Two departures from the textbook:

- **Natural logarithm.** The entropy is in nats, not bits. That doesn't change
  which split wins, but `min_purity_increase` is compared against nats
  (1 bit ≈ 0.693 nats).
- **Information gain, not gain ratio.** ID3 uses plain information gain,
  which is what this criterion computes. C4.5 by default ranks splits by the
  *gain ratio* (gain divided by the split's own entropy), which this package
  doesn't implement. For binary threshold splits on numeric features, the
  difference is smaller than for the multiway categorical splits the gain
  ratio was designed for.

**Parameters.** None. `Entropy` is the default classification loss.

**Pros.**
- Grounded in information theory, and the most widely studied criterion.
- Slightly more sensitive to small changes in rare classes than Gini, because
  ``-p\log p`` has an infinite slope at ``p = 0``.

**Cons.**
- One logarithm per class per candidate split, so it is somewhat slower than
  Gini.
- In practice it rarely changes the result compared with Gini (see above).

**Typical use.** A safe default. It is the criterion of the ID3/C4.5 family,
and the one to use when you want trees comparable with that literature.

**References.** Shannon (1948); Quinlan (1986, 1993); Raileanu & Stoffel
(2004).

### DKM

```math
I_{\text{DKM}}(p) = 2\sqrt{p\,(1-p)}, \qquad p = p_1 \text{ (two classes)}.
```

**Intuition.** Kearns & Mansour (1996) analysed top-down tree induction as a
form of boosting. Each internal node acts as a weak learner, and the impurity
function governs how quickly training error must fall as the tree grows. With
``\gamma`` the weak-learning advantage, their bounds on the tree size needed to
reach training error ``\epsilon`` depend on the impurity. The square-root
function above gives the best bound of the three they studied, polynomial in
``1/\epsilon``, while the bounds for entropy and for Gini grow faster.
Dietterich, Kearns & Mansour (1996) then used it inside C4.5 and found that it
tends to produce smaller trees at comparable accuracy.

**Implementation.** `noderisk(DKM, …)` uses the share of the first class
(the first label in sorted order), clamped to ``[0,1]``. The function is
symmetric in ``p \leftrightarrow 1-p``, so which class is "first" doesn't
matter. The split score is ``-(N_L I_L + N_R I_R)``. Fitting with more than two
classes fails a check at fit time.

Because ``N\cdot 2\sqrt{(n_+/N)(n_-/N)} = 2\sqrt{n_+ n_-}``, the split score
simplifies to

```math
\operatorname{score}_{\text{DKM}}(s) = -2\Bigl(\sqrt{n^L_+\, n^L_-} + \sqrt{n^R_+\, n^R_-}\Bigr).
```

Rescaling the class weights, ``n_+ \to \alpha n_+`` and
``n_- \to \beta n_-``, multiplies every score by the same constant
``\sqrt{\alpha\beta}``. So the **ranking of splits is invariant to class
weights** and class priors, the cost-insensitivity property that Drummond &
Holte (2000) pointed out. The weights still affect the stopping rule and the
leaf labels.

**Parameters.** None.

**Pros.**
- Strongest theoretical guarantee of the classical impurities in the
  boosting framework.
- Its split ranking doesn't depend on class weights or priors, so it behaves
  the same on raw and on rebalanced data.
- Steeper than Gini or entropy near ``p = 0`` and ``p = 1``. It strongly
  rewards splits that create nearly pure children.

**Cons.**
- Two classes only.
- The guarantee is a worst-case *upper bound* under a weak-learning
  assumption. It does not promise a smaller tree on any particular dataset.
- Less common in software, so results are harder to compare with other tools.

**Typical use.** Binary problems where you want compact trees, and imbalanced
binary problems.

**References.** Kearns & Mansour (1996, 1999); Dietterich, Kearns & Mansour
(1996); Drummond & Holte (2000).

### Twoing

```math
\Phi_{\text{twoing}}(s) = \frac{N_L N_R}{N^2}\cdot
  \frac{1}{4}\Bigl(\sum_{k=1}^{K}\bigl|\,p^L_k - p^R_k\,\bigr|\Bigr)^2 .
```

**Intuition.** Twoing asks how well the split separates the classes *into two
groups*. Breiman et al. (1984) motivated it by superclasses: group the ``K``
classes into two superclasses ``C_1`` and ``C_2``, treat the problem as binary,
and pick the split and grouping that separate them best. Maximising over
groupings has a closed form. For a given split, the best ``C_1`` collects the
classes with ``p^L_k \ge p^R_k``, and then

```math
\Phi_{\text{twoing}}(s) = \tfrac12 \max_{C_1}\, \Delta_{\text{Gini}}\bigl(s;\,C_1 \text{ vs } C_2\bigr),
```

where ``\Delta_{\text{Gini}}`` is the per-unit-weight Gini decrease of the
two-superclass problem. So twoing is half the best binary Gini decrease over
every way of merging the classes into two groups, computed in ``O(K)`` instead
of ``O(2^{K-1})``. With two classes there is only one grouping, so twoing picks
the same splits as Gini.

**Implementation.** `nodescore(Twoing, …)` computes exactly the formula above.
It returns `0` if a side is empty.
`noderisk` and `gain` use Gini (see
[Scoring a classification split](@ref)).

**Parameters.** None.

**Pros.**
- Finds splits that peel off a *group* of classes at once, so on problems with
  many classes it builds more balanced, often more interpretable trees
  (Breiman et al., 1984; Breiman, 1996).
- The factor ``N_L N_R / N^2`` favours balanced splits.

**Cons.**
- Not an additive impurity: the reported impurity and the stopping rule use
  Gini, so the criterion that chooses the split differs from the one that
  decides whether to keep it.
- The balance factor can pass over a highly informative but lopsided split,
  for example one that isolates a small pure group.
- Same splits as Gini for two classes, so it adds nothing there.

**Typical use.** Problems with many classes, especially when the classes form
natural groups (for example, digits or product categories).

**References.** Breiman et al. (1984), ch. 4; Breiman (1996).

### Hellinger

```math
d_H^2(s) =
  \Bigl(\sqrt{\tfrac{n^L_{+}}{N_{+}}} - \sqrt{\tfrac{n^L_{-}}{N_{-}}}\Bigr)^2
+ \Bigl(\sqrt{\tfrac{n^R_{+}}{N_{+}}} - \sqrt{\tfrac{n^R_{-}}{N_{-}}}\Bigr)^2 ,
```

where ``+`` is the first class, ``-`` the second, ``N_\pm`` their totals in the
node and ``n^{L,R}_\pm`` their counts on each side.

**Intuition.** Instead of asking how pure each child is, ask how *differently*
the two classes spread across the branches. ``n^L_+/N_+`` is the fraction of
the node's positives that go left (a true-positive rate), and ``n^L_-/N_-`` is
the fraction of negatives that go left (a false-positive rate). The score is
the squared Hellinger distance between the two classes' branch distributions,
so it depends only on these two rates, like a point in ROC space, and not at
all on how many positives and negatives there are. That is the *skew
insensitivity* Cieslak & Chawla (2008) introduced it for.

**Implementation.** `nodescore(Hellinger, …)` returns ``d_H^2`` as written.
Cieslak & Chawla define the distance as ``d_H = \sqrt{\cdot}``. The square
root is monotone, so dropping it selects the same splits. The value lies in
``[0, 2]``. It returns `-Inf` when either class is absent from the node, but a
node with one class is already a leaf. `noderisk` and `gain` use Gini (see
[Scoring a classification split](@ref)). Fitting with more than two classes
fails a check at fit time.

Because each class is normalised by its own total, the score is **invariant to
class weights**. Balanced and unit weights give exactly the same
Hellinger scores. They differ only in the Gini-scale stopping rule and the leaf
labels.

**Parameters.** None.

**Pros.**
- Skew-insensitive by construction. On strongly imbalanced data it holds up
  where Gini and entropy on raw frequencies drift towards the majority class,
  and without needing resampling or reweighting (Cieslak et al., 2012).
- Rewards splits that capture a large share of the minority class, even if
  that region also contains many majority samples.

**Cons.**
- Two classes only. Multiclass extensions exist in the literature but aren't
  implemented here.
- Not an impurity: the stopping rule falls back to Gini.
- On balanced data it offers little over Gini or entropy.

**Typical use.** Binary problems with heavy class imbalance (fraud, rare
disease, defect detection), especially when you train on raw frequencies.

**References.** Cieslak & Chawla (2008); Cieslak, Hoens, Chawla & Kegelmeyer
(2012).

### Tsallis

```math
S_q(p) = \frac{1 - \sum_{k} p_k^{\,q}}{q - 1}, \qquad q > 0,\ q \ne 1 .
```

**Intuition.** A one-parameter family that contains both classical criteria:
``q = 2`` gives the Gini impurity exactly, and ``q \to 1`` gives Shannon
entropy. Tsallis (1988) introduced it as a non-extensive generalisation of
Boltzmann–Gibbs entropy. As a tree criterion, ``q`` tunes how much the
impurity cares about rare classes: for ``q < 1`` the term ``p_k^q`` inflates
small probabilities, so minority classes weigh more; for ``q > 1`` the impurity
is driven by the dominant classes, and splits that peel off one class in a pure
branch become more attractive.

**Implementation.** `noderisk(Tsallis{Q}, …)` sums ``(n_k/N)^Q`` over
non-empty classes and returns ``(1-\sum)/(Q-1)``. The split score is
``-(N_L S_q^L + N_R S_q^R)``. At ``Q = 1``, where the formula is singular,
`noderisk` returns the Shannon entropy of [`Entropy`](@ref), the ``q \to 1``
limit, so `Tsallis{1}` grows the same tree as `Entropy`.

**Parameters.** `Q`, default `2.5`. ``S_q`` is concave for every ``q > 0``, so
any ``q > 0`` is a valid impurity. `DecisionTreeSetup` throws an
`ArgumentError` for ``q \le 0``, where ``S_q`` isn't a proper impurity, and
for a non-finite ``q``.

**Pros.**
- One knob that covers Gini, entropy and everything between and beyond, which
  makes it a natural hyperparameter to tune by cross-validation.
- Stays concave, and therefore a proper impurity, for every ``q > 0``.

**Cons.**
- One more hyperparameter. The default ``q = 2.5`` is a reasonable starting
  point, not a principled one.
- Gains are harder to interpret than nats or Gini points.

**Typical use.** Tune ``q`` when Gini and entropy disagree, or when you want to
shift emphasis towards (``q < 1``) or away from (``q > 1``) rare classes.
Maszczyk & Duch (2008) and Gajowniczek, Ząbkowski & Orłowski (2015) report
accuracy gains from tuning ``q`` over Shannon entropy on several datasets.

**References.** Tsallis (1988); Maszczyk & Duch (2008); Gajowniczek et al.
(2015).

### Rényi

```math
H_q(p) = \frac{1}{1 - q}\,\log \sum_{k} p_k^{\,q}, \qquad q \ge 0,\ q \ne 1 .
```

**Intuition.** Rényi's (1961) family of entropies interpolates between
Hartley entropy (``q = 0``: the logarithm of the number of classes present),
Shannon entropy (``q \to 1``), collision entropy
(``q = 2``: ``-\log\sum p_k^2 = -\log(1 - I_{\text{Gini}})``) and min-entropy
(``q \to \infty``: ``-\log \max_k p_k``). As with Tsallis, small ``q`` makes
the criterion care about which classes are present, and large ``q`` makes it
care about the dominant one.

**Implementation.** `noderisk(Renyi{Q}, …)` sums ``(n_k/N)^Q`` over non-empty
classes and returns ``\log(\sum)/(1-Q)`` (natural log). Skipping empty classes
gives the right ``q = 0`` limit. The split score is
``-(N_L H_q^L + N_R H_q^R)``. As with Tsallis, ``Q = 1`` falls back to the
Shannon entropy of [`Entropy`](@ref).

**Parameters.** `Q`, default `2.5`. Any finite ``q \ge 0`` is accepted;
``q = 0`` gives the Hartley entropy described above. `DecisionTreeSetup`
throws an `ArgumentError` for a negative or non-finite ``q``.

!!! warning "Rényi entropy is not concave for every q"
    ``H_q`` is concave for ``0 < q \le 1`` but not in general for ``q > 1``,
    and that includes the default ``q = 2.5``. Without concavity, the weighted
    impurity of the children can exceed the parent's. A split can then score a
    *negative* impurity decrease even though it makes one child purer (see
    [Rényi can report negative gains](@ref)). The stopping rule rejects such
    splits, and the ranking of candidates can be counter-intuitive. Prefer
    ``q \le 1``, or use `Tsallis`, which is concave for every ``q > 0``.

Even at ``q = 2``, where ``H_2`` is a monotone function of Gini node by node,
the *weighted sum* over children is not a monotone function of the weighted
Gini sum. So `Renyi{2}` doesn't reproduce Gini's splits.

**Pros.**
- Like Tsallis, one parameter spans several classical entropies.
- Values are in nats, comparable with `Entropy`.

**Cons.**
- Not concave for ``q > 1``, so the impurity-decrease interpretation breaks
  (see the warning).
- Needs a logarithm per candidate as well as the powers, so it is the most
  expensive classification criterion.

**Typical use.** Experiments with entropy families, preferably with
``q \in (0, 1]``. Maszczyk & Duch (2008) and Gajowniczek et al. (2015) compare
it with Shannon and Tsallis entropy in trees.

**References.** Rényi (1961); Maszczyk & Duch (2008); Gajowniczek et al.
(2015).

## Regression criteria

All regression criteria predict the node mean ``\bar y`` at a leaf. They differ
in how they measure a node's lack of fit. `Anova` and `FriedmanMSE` use squared
error; `Gamma`, `Tweedie` and `Poisson` use the deviance of a generalised
linear model (GLM) family, which is the right measure when the variance of the
target grows with its mean (McCullagh & Nelder, 1989). For every family here,
the node mean is also the maximum-likelihood estimate of the mean, so the
deviance is evaluated at ``\mu = \bar y``.

### Anova

```math
D_{\text{SSE}} = \sum_{i}(y_i - \bar y)^2 = \sum_i y_i^2 - \frac{(\sum_i y_i)^2}{n},
\qquad
\Delta(s) = \frac{S_L^2}{n_L} + \frac{S_R^2}{n_R} - \frac{S^2}{n},
```

with ``S``, ``S_L``, ``S_R`` the target sums of the node and its children.

**Intuition.** The classical least-squares regression tree: a split is worth
the squared error it removes. It corresponds to a Gaussian model with constant
variance, and is the `anova` method of R's `rpart` (Therneau & Atkinson).

**Implementation.** `riskterm` is ``y_i^2``. `noderisk` is
``\max(0, \sum y^2 - S^2/n)``, and `splitscore` is ``\Delta(s)`` exactly as
written above. All three see the node's targets centred on the node mean (see
[Regression: sufficient statistics](@ref)), which leaves every formula
unchanged in exact arithmetic but keeps the sums small.

**Parameters.** None. `Anova` is the default regression loss.

**Pros.**
- Simple, fast, well understood. The leaf mean is the optimal constant under
  squared error.
- Makes no assumption on the sign or shape of the target.

**Cons.**
- Sensitive to outliers and dominated by the upper tail of skewed targets,
  since one large error counts quadratically.
- On raw sums, both ``\sum y^2 - S^2/n`` and ``\Delta(s)`` are differences of
  large, nearly equal numbers that lose precision when the target's mean is
  large relative to its spread. The tree avoids this by centring the targets
  first; calling `splitscore` yourself on raw sums does not (see
  [Numerical precision: FriedmanMSE vs Anova](@ref)).
- The improvement is in the squared units of the target, so
  `min_purity_increase` depends on the target scale.

**Typical use.** Unbounded, roughly symmetric targets with constant noise.

**References.** Breiman et al. (1984), ch. 8; Therneau & Atkinson (rpart
vignette); Hastie, Tibshirani & Friedman (2009), §9.2.

### FriedmanMSE

```math
\Delta_{\text{Friedman}}(s) = \frac{n_L\, n_R}{n_L + n_R}\,\bigl(\bar y_L - \bar y_R\bigr)^2 .
```

**Intuition.** Friedman (2001) used this as the improvement criterion for the
regression trees inside gradient boosting. It is algebraically **identical** to
the least-squares reduction ``\Delta(s)`` of `Anova`, so the two choose the
same splits in exact arithmetic. The formula is written in terms of the
difference of the two group means, not as a difference of large squared sums,
so on its own it doesn't cancel catastrophically when the target is large and
tightly clustered.

**Implementation.** `splitscore(FriedmanMSE, …)` computes the formula
directly. Its `nodescore` is zero, so nothing is subtracted. `riskterm` and
`noderisk` are shared with `Anova`. Like `Anova`, it sees the node's targets
centred on the node mean, so the node impurity, the leaf test that compares it
with ``n \cdot \text{eps}(T)``, and the running sums of the scan stay accurate
in `Float32` even for large-mean targets. Inside the tree the two criteria
therefore grow the same tree up to rounding.

**Parameters.** None.

**Pros.**
- Same splits as least squares, with a split score that is stable even on raw
  sums.
- Matches the criterion used by gradient boosting and scikit-learn's
  `criterion="friedman_mse"`.

**Cons.**
- All the statistical limitations of least squares (outliers, skew).
- Inside the tree it has no numerical advantage over `Anova`, since both see
  centred targets.

**Typical use.** Parity with gradient-boosting or scikit-learn code that uses
`friedman_mse`; otherwise interchangeable with `Anova`.

**References.** Friedman (2001); scikit-learn user guide, *Decision
Trees — Mathematical formulation*.

### Gamma

```math
d(y, \mu) = 2\Bigl[-\log\frac{y}{\mu} + \frac{y - \mu}{\mu}\Bigr],
\qquad
D_{\Gamma} = \sum_i d(y_i, \bar y) = 2\Bigl(n\log\bar y - \sum_i \log y_i\Bigr).
```

The second form holds because ``\sum_i (y_i - \bar y) = 0``. The reduction is

```math
\Delta(s) = 2\bigl(n\log\bar y - n_L\log\bar y_L - n_R\log\bar y_R\bigr).
```

**Intuition.** The gamma deviance measures error on a *ratio* scale. It
depends on the data only through ``y/\mu``, so predicting 2 for a true 1
costs as much as predicting 200 for a true 100. That suits strictly positive,
right-skewed quantities whose spread grows with their level (variance
``\propto \mu^2``): claim sizes, durations, concentrations.

**Implementation.** On the normalised targets ``y_i = m(1 + z_i)`` (see
[Regression: sufficient statistics](@ref)), `riskterm` is ``\log(1 + z_i)``,
`noderisk` is ``\max(0, 2(n\log(1 + \bar z) - \sum\log(1 + z_i)))``, and
`splitscore` is ``\Delta(s)`` with ``\log \bar y`` replaced by
``\log(1 + \bar z)``: the ``\log m`` terms cancel. Fitting checks that every
target is strictly positive.

**Scale invariance.** Multiplying every target by ``c > 0`` leaves every
deviance unchanged, because the ``\log c`` terms cancel. So the whole fitted
tree, including where it stops, doesn't depend on the target's units. This is
stronger than for least squares: there, scaling multiplies every ``\Delta`` by
``c^2``, so the *ranking* of splits is unchanged too, but the stopping rule
compares ``\Delta`` with a fixed `min_purity_increase`, so tree size changes
with the units (see [Target scale and the stopping rule](@ref)).

**Parameters.** None.

**Pros.**
- Matches the variance structure of positive skewed data. A few large values
  don't dominate the split search.
- Fully scale-free, so `min_purity_increase` means the same thing for any unit
  of measure.

**Cons.**
- Requires ``y > 0``. Zeros are rejected, and targets near zero have a large
  ``|\log y|`` and therefore a lot of influence.
- Emphasises relative differences. If absolute errors on large values are what
  matter, least squares is the better criterion.

**Typical use.** Insurance claim severity, waiting times, prices of skewed
goods, biological concentrations.

**References.** McCullagh & Nelder (1989); Chaudhuri, Lo, Loh & Yang
(1995) on GLM-likelihood regression trees.

### Tweedie

```math
d_p(y,\mu) = 2\left[\frac{y^{2-p}}{(1-p)(2-p)} - \frac{y\,\mu^{1-p}}{1-p}
  + \frac{\mu^{2-p}}{2-p}\right],
\qquad
D_p = 2\left[\frac{\sum_i y_i^{2-p}}{(1-p)(2-p)} + c_p\, n\,\bar y^{\,2-p}\right],
```

with ``c_p = \frac{1}{2-p} - \frac{1}{1-p} = \frac{1}{(2-p)(p-1)}``, which is
positive for ``1 < p < 2`` and infinite at ``p = 1`` and ``p = 2``. The
reduction is

```math
\Delta(s) = 2c_p\bigl(n\,\bar y^{\,2-p} - n_L\,\bar y_L^{\,2-p} - n_R\,\bar y_R^{\,2-p}\bigr).
```

**Intuition.** Tweedie distributions are the exponential dispersion models
with variance ``\operatorname{Var}(Y) = \phi\,\mu^p`` (Tweedie, 1984;
Jørgensen, 1987, 1997). The power ``p`` sets how the spread grows with the
mean: ``p = 0`` is Gaussian, ``p = 1`` Poisson, ``p = 2`` gamma, ``p = 3``
inverse Gaussian. For ``1 < p < 2`` it is a compound Poisson–gamma
distribution: a Poisson number of gamma-distributed amounts. It has a point
mass at exactly zero and a continuous positive part, which makes it the
standard model for quantities that are often exactly zero and otherwise
positive and skewed.

**Implementation.** On the normalised targets ``y_i = m(1 + z_i)`` (see
[Regression: sufficient statistics](@ref)), `riskterm` is
``(1 + z_i)^{2-p} - 1`` (``-1`` for ``y_i = 0``), computed as
`expm1((2-p) * log1p(z))`. `noderisk` is ``\max(0, D_p)`` and `splitscore`
is ``\Delta(s)`` with every power written the same way. The constant parts
cancel because ``\frac{1}{(1-p)(2-p)} + c_p = 0``, and the factor
``m^{2-p}`` is applied afterwards. `tweedie_c(p)` computes ``c_p``. For ``1 < p < 2`` a child whose targets are
all zero has ``\bar y = 0`` and zero deviance, so it contributes nothing to
``\Delta(s)`` and the split that isolates a zero-only region is scored like any
other. For ``p > 2`` the deviance of a zero target diverges, so fitting
requires every target to be strictly positive; for ``1 < p < 2`` it requires
them to be non-negative.

`DecisionTreeSetup` validates the power. ``p = 0``, ``1`` and ``2``, where
``c_p`` is singular or the formula would assume non-negative targets, are
replaced by their exact limits `Anova`, `Poisson` and `Gamma`, so
`DecisionTreeSetup(Regressor, Tweedie{1})` is a `Poisson` setup. Powers in
``(0, 1)``, where no Tweedie distribution exists, negative powers and
non-finite ones throw an `ArgumentError`.

**Scale behaviour.** Scaling the target by ``c`` multiplies every deviance by
``c^{2-p}``. So, like least squares and unlike gamma, the stopping rule is
unit-dependent.

**Parameters.** `P`, default `1.5`, usual range ``1 < p < 2``; ``p > 2`` is
accepted for strictly positive targets. Values near 1 behave like a Poisson
count model (mostly a frequency effect). Values near 2 behave like a gamma
severity model.

**Pros.**
- One criterion for zero-inflated, positive, skewed targets, with no need for
  a separate frequency × severity model.
- The power gives continuous control between count-like and gamma-like
  behaviour.

**Cons.**
- `P` must be chosen, usually by profile likelihood or cross-validation.
- Depends on target units through the stopping rule.

**Typical use.** Insurance pure premium (total claim cost per policy), rainfall
totals, total spend per customer, and any non-negative target with many exact
zeros. Yang, Qian & Zou (2018) use Tweedie-loss boosted trees for insurance
premiums.

**References.** Tweedie (1984); Jørgensen (1987, 1997); McCullagh & Nelder
(1989); Yang, Qian & Zou (2018).

### Poisson

```math
d(y,\mu) = 2\Bigl[y\log\frac{y}{\mu} - (y - \mu)\Bigr],
\qquad
D_{\text{Pois}} = \sum_i d(y_i, \bar y) = 2\Bigl(\sum_i y_i\log y_i - S\log\bar y\Bigr),
```

with ``0 \log 0 = 0``. The second form holds because
``\sum_i (y_i - \bar y) = 0``. The reduction is

```math
\Delta(s) = 2\bigl(S_L\log\bar y_L + S_R\log\bar y_R - S\log\bar y\bigr).
```

**Intuition.** The deviance of a Poisson model for counts, where the variance
equals the mean (McCullagh & Nelder, 1989). A difference between counts is
weighed by the size of the counts rather than squared, so splits among small
counts matter as much as splits among large ones. It is the ``p \to 1`` limit
of [`Tweedie`](@ref), and the `poisson` method of rpart without exposure.

**Implementation.** On the normalised targets ``y_i = m(1 + z_i)`` (see
[Regression: sufficient statistics](@ref)), `riskterm` is
``(1 + z_i)\log(1 + z_i)`` (zero for ``y_i = 0``), `noderisk` is
``\max(0, 2(\sum (1 + z)\log(1 + z) - (n + \sum z)\log(1 + \bar z)))``, and
`splitscore` is ``\Delta(s)`` written the same way, where a child with
``S_c = 0`` contributes nothing: an all-zero child has zero deviance and is a
valid split. Both are multiplied by ``m`` to get back to the units of the
target. Like `Gamma` and `Tweedie`, this
is the full deviance (factor 2). Fitting checks that every target is
non-negative.

There is no exposure (offset) column: every observation counts with exposure
one. To model rates, such as events per unit of time or population, divide the
counts by their exposure before fitting, or use a dedicated GLM.

**Parameters.** None.

**Pros.**
- Matches the variance structure of counts, so a few large counts don't
  dominate the split search.
- Handles zeros, including children whose counts are all zero.

**Cons.**
- No exposure column, so rates need preprocessing.
- The improvement scales linearly with the target, so `min_purity_increase`
  depends on its units.

**Typical use.** Event counts, claim frequencies, numbers of visits or defects.

**References.** McCullagh & Nelder (1989); Therneau & Atkinson (rpart
vignette); Chaudhuri et al. (1995).

## Cheat sheet

| Loss | Task | Family | Parameter | Strengths | Weaknesses | Pick it when |
|---|---|---|---|---|---|---|
| [`Gini`](@ref) | classification | additive impurity, quadratic | — | fastest; concave; CART standard | favours isolating the largest class | general default, speed matters |
| [`Entropy`](@ref) | classification | additive impurity, Shannon | — | information-theoretic; standard in ID3/C4.5 | a log per class; nats, not bits; no gain ratio | safe default (package default) |
| [`DKM`](@ref) | binary classification | additive impurity, square root | — | best boosting-style size bound; ranking invariant to class weights | two classes only; guarantee is worst case only | binary problem, compact trees |
| [`Twoing`](@ref) | classification | class separation, superclass | — | finds group-of-classes splits; balanced trees | not an impurity (stops on Gini); = Gini for 2 classes | many classes with natural groups |
| [`Hellinger`](@ref) | binary classification | distance between class distributions | — | skew-insensitive; invariant to class weights | two classes only; stops on Gini | heavy imbalance, raw frequencies |
| [`Tsallis`](@ref) | classification | additive impurity, power family | `q > 0` (default 2.5) | spans Gini (q=2) and entropy (q→1, used at q = 1); always concave | one more hyperparameter | tuning emphasis on rare vs dominant classes |
| [`Renyi`](@ref) | classification | additive impurity, log-power family | `q ≥ 0` (default 2.5) | spans Hartley, Shannon, collision, min-entropy | not concave for q > 1 (negative gains); slowest | experiments, preferably q ≤ 1 |
| [`Anova`](@ref) | regression | squared error (Gaussian) | — | simple, fast, standard | outliers, skew; unit-dependent stopping | symmetric targets, constant noise (package default) |
| [`FriedmanMSE`](@ref) | regression | squared error, mean-difference form | — | same splits as Anova, stable score even on raw sums | no advantage over Anova inside the tree | parity with gradient boosting / scikit-learn |
| [`Gamma`](@ref) | regression | gamma deviance | — | ratio scale; fully scale-free | needs y > 0; sensitive near 0 | positive skewed targets, variance ∝ mean² |
| [`Tweedie`](@ref) | regression | Tweedie deviance | `1 < p < 2` (default 1.5), or `p > 2` | zero-inflated positive targets in one model | p to tune; unit-dependent | pure premium, totals with many zeros |
| [`Poisson`](@ref) | regression | Poisson deviance | — | variance ∝ mean; handles zeros | no exposure column; unit-dependent | counts, claim frequencies |

## Worked examples

The examples below run during the documentation build. They use a small
synthetic dataset built from deterministic quasi-random sequences, so they need
nothing beyond the package itself.

### Setup

```@example losses
using SoleDecisionTrees
using SoleDecisionTrees.Graphs: nv
const SDT = SoleDecisionTrees

frac(x) = x - floor(x)
n = 300
# three features in [0, 1), filled with low-discrepancy sequences
X = hcat([frac(i * 0.6180339887) for i in 1:n],
         [frac(i * 0.7548776662) for i in 1:n],
         [frac(i * 0.5698402910) for i in 1:n])
signal = X[:, 1] .+ 0.6 .* X[:, 2] .+ [0.12 * sin(37.0 * i) for i in 1:n]

# a three-class target and an imbalanced binary target
y3 = [s < 0.55 ? "low" : s < 1.05 ? "mid" : "high" for s in signal]
yb = [s > 1.25 ? "pos" : "neg" for s in signal]

nnodes(t) = nv(t.graph.graph)
accuracy(t, X, y) = sum(t.classlabels[apply(t, X)] .== y) / length(y)

(count(==("low"), y3), count(==("mid"), y3), count(==("high"), y3)),
(count(==("pos"), yb), count(==("neg"), yb))
```

### Training with different classification losses

The same data and stopping rules, with a different criterion each time. The
root split is `(feature, threshold)`.

```@example losses
for L in (Gini, Entropy, Twoing, Tsallis{2}, Tsallis, Renyi{0.5}, Renyi)
    setup = DecisionTreeSetup(Classifier, L; max_depth=4)
    tree  = SoleDecisionTree(setup, X, y3)
    root  = tree.graph[1]
    println(rpad(string(L), 16),
            "nodes = ", lpad(nnodes(tree), 2),
            "   train acc = ", round(accuracy(tree, X, y3); digits=3),
            "   root = (", root.feature, ", ", round(root.threshold; digits=3), ")")
end
```

`Tsallis{2}` grows the same tree as `Gini` here, as it should, since ``S_2``
is the Gini impurity. `Entropy` and `Renyi{0.5}` pick a different root
threshold. `Twoing` agrees with Gini at the root but grows a different tree
below it: it prefers the split that best separates *two groups* of classes.

### Imbalanced binary data: weights and criteria

`yb` has about 11% positives. The loop fits each binary-capable criterion
twice: with balanced class weights (`Classes`), and with the default unit weights
(`None`, raw frequencies). It reports training accuracy and recall on the
positive class.

```@example losses
recall(t, X, y) = begin
    pred = t.classlabels[apply(t, X)]
    sum((pred .== "pos") .& (y .== "pos")) / count(==("pos"), y)
end

for L in (Gini, Entropy, DKM, Hellinger), (wname, bal) in (("balanced", Classes), ("unit", None))
    setup = DecisionTreeSetup(Classifier, L; max_depth=3, balance_weights=bal)
    tree  = SoleDecisionTree(setup, X, yb)
    println(rpad(string(L), 10), rpad(wname, 9),
            "nodes = ", lpad(nnodes(tree), 2),
            "   acc = ", round(accuracy(tree, X, yb); digits=3),
            "   recall(pos) = ", round(recall(tree, X, yb); digits=3))
end
```

With balanced weights every criterion already favours the minority class. With unit weights, every tree trades recall for accuracy. For
DKM and Hellinger the split *ranking* doesn't depend on the weights, but the
leaf labels (the weighted majority) and the stopping rule do.

### Scoring the same split with different losses

The scoring functions can be called directly on class counts. They are
internal (not exported), but they show what each criterion sees. Consider a
node with 20 positives and 980 negatives, and two candidate splits (counts are
`[pos, neg]` on the left side):

- **A**: the left branch holds 6 positives and nothing else, a small pure leaf;
- **B**: the left branch holds 15 of the 20 positives, along with 100 negatives.

```@example losses
score(L, l, r) = SDT.nodescore(L, l, r, sum(l), sum(r))

function compare(parent, A, B, losses)
    for L in losses
        sA = score(L, A, parent .- A)
        sB = score(L, B, parent .- B)
        println(rpad(string(L), 14), "A = ", rpad(round(sA; sigdigits=4), 10),
                "B = ", rpad(round(sB; sigdigits=4), 10), "prefers ", sA > sB ? "A" : "B")
    end
end

parent = [20.0, 980.0]
A, B = [6.0, 0.0], [15.0, 100.0]
compare(parent, A, B, (Gini, Entropy, Twoing, DKM, Hellinger))
```

On raw counts, Gini, entropy and twoing take the small pure leaf. DKM and
Hellinger prefer the split that captures 75% of the positives. Now the same
splits with *balanced* weights, as `balance_weights=Classes` would give (each class
reweighted to a total of 500):

```@example losses
w = [500 / 20, 500 / 980]
compare(parent .* w, A .* w, B .* w, (Gini, Entropy, Twoing, DKM, Hellinger))
```

Reweighting flips Gini, entropy and twoing towards B. Hellinger's scores are
exactly the same as before, and DKM's are all scaled by the same constant, so
neither changes its choice.

### Many classes: group splits vs peeling one class

Four classes with 50 samples each. Split A sends classes 1 and 2 left; split
B sends only class 1 left.

```@example losses
compare([50.0, 50, 50, 50], [50.0, 50, 0, 0], [50.0, 0, 0, 0],
        (Gini, Entropy, Twoing, Tsallis{2.5}, Renyi{0.5}))
```

Gini is exactly tied: the "prefers B" line only reflects the tie. Entropy and
twoing prefer the balanced two-group split A. `Tsallis{2.5}` prefers peeling
off one pure class, which shows how ``q > 2`` shifts emphasis towards dominant
classes.

### Rényi can report negative gains

The impurity decrease of a split is the parent's weighted impurity plus the
split score. For a concave impurity it is never negative. `Renyi` with
``q = 2.5`` is not concave, and a split that makes the left child perfectly
pure still gets a negative decrease:

```@example losses
decrease(L, l, r) = (p = l .+ r; sum(p) * SDT.noderisk(L, p, sum(p)) + score(L, l, r))

l, r = [10.0, 0.0], [9.0, 2.0]
for L in (Renyi{2.5}, Renyi{0.5}, Tsallis{2.5}, Gini)
    println(rpad(string(L), 14), "impurity decrease = ", round(decrease(L, l, r); sigdigits=4))
end
```

### Regression: least squares vs gamma deviance

Targets at two levels: around 1–2 and around 100–110. Feature 1 separates the
1s from everything else, a 2× relative difference in the small group. Feature
2 separates the 110s from everything else, a 10% relative difference in the
large group.

```@example losses
yr = Float64[1, 1, 1, 1, 2, 2, 2, 2, 100, 100, 100, 100, 110, 110, 110, 110]
Xr = hcat(Float64.(yr .== 1), Float64.(yr .== 110))

for L in (Anova, FriedmanMSE, Gamma, Tweedie{1.2}, Tweedie{1.8})
    setup = DecisionTreeSetup(Regressor, L; max_depth=1, min_samples_leaf=1,
                              min_samples_split=2, min_purity_increase=0.0)
    tree = SoleDecisionTree(setup, Xr, yr)
    println(rpad(string(L), 14), "root splits on feature ", tree.graph[1].feature)
end
```

Least squares goes for the largest *absolute* difference (feature 2). The
gamma and Tweedie deviances go for the largest *relative* difference
(feature 1).

### Target scale and the stopping rule

A positive, right-skewed target, fitted at three different scales with the
default `min_purity_increase = 0.01`. The table shows the number of nodes.

```@example losses
Xs = X[:, 1:2]
ys = [exp(1.5 * Xs[i, 1] + 0.8 * (Xs[i, 2] > 0.5)) * (1 + 0.5 * X[i, 3]) for i in 1:n]

for L in (Anova, FriedmanMSE, Gamma, Tweedie{1.5})
    sizes = map((1e-3, 1.0, 1e3)) do c
        nnodes(SoleDecisionTree(DecisionTreeSetup(Regressor, L; max_depth=6), Xs, c .* ys))
    end
    println(rpad(string(L), 14), "y/1000: ", lpad(sizes[1], 3),
            "   y: ", lpad(sizes[2], 3), "   1000y: ", lpad(sizes[3], 3))
end
```

Only `Gamma` grows the same tree at every scale. For the others the split
*ranking* is scale-invariant, but the deviance reduction is compared with a
fixed threshold, so shrinking the target units makes the tree stop earlier.
Choose `min_purity_increase` with the target scale in mind, or standardise the
target.

### Numerical precision: FriedmanMSE vs Anova

A target with a step of 0.5 at ``x_1 = 0.5`` plus a little noise, shifted to
larger and larger means. The step, the noise and so the exact score of the
split at 0.5 are the same in every row. Here is that score as computed by both
`splitscore` methods in the default `Float32`, called directly on the raw
target sums:

```@example losses
x1 = X[:, 1]
left = x1 .<= 0.5
for m in (1e2, 1e3, 1e4, 1e5)
    yp = m .+ [0.5 * (x1[i] > 0.5) + 0.1 * sin(13.0 * i) for i in 1:n]
    s(L, T) = (y = T.(yp);
               SDT.splitscore(L, sum(y[left]), sum(y[.!left]), count(left), count(.!left), sum(y), n))
    println(rpad("mean ≈ $(Int(m))", 15),
            "exact = ", rpad(round(s(FriedmanMSE, Float64); digits=3), 9),
            "Anova = ", rpad(round(s(Anova, Float32); digits=3), 11),
            "FriedmanMSE = ", round(s(FriedmanMSE, Float32); digits=3))
end
```

On raw sums, `Anova`'s score is a difference of numbers around ``n\bar y^2``,
and in `Float32` it becomes noise once the mean reaches the thousands. It can
even go negative. `FriedmanMSE` stays close to the exact value.

The tree never passes raw sums, though: it centres the node's targets on the
node mean first (see [Regression: sufficient statistics](@ref)), so the node
impurity, the running sums and both scores stay accurate. Fitted in `Float32`,
both criteria find the step at every mean, even ``10^6``, where the raw sum of
squares cancels to exactly zero:

```@example losses
for m in (1e2, 1e4, 1e6)
    yp = m .+ [0.5 * (x1[i] > 0.5) + 0.1 * sin(13.0 * i) for i in 1:n]
    roots = map((Anova, FriedmanMSE)) do L
        setup = DecisionTreeSetup(Regressor, L; max_depth=1)
        root = SoleDecisionTree(setup, X[:, 1:1], yp).graph[1]
        round(root.threshold; digits=3)
    end
    println(rpad("mean ≈ $(Int(m))", 15),
            "Anova splits at ", rpad(roots[1], 8), "FriedmanMSE splits at ", roots[2])
end
```

## Writing a custom loss

The interface is plain multiple dispatch on the loss type, so you can add a
criterion without touching the package. Define a type below
`ClassificationLoss` or `RegressionLoss` and add methods to the (unexported)
interface functions.

### Classification

You need `noderisk` and `nodescore`. Also add `gain` if your score is *not*
minus a weighted impurity: it must return the split's impurity decrease minus
the parent's weighted impurity (by default it returns the score). As an
example, the misclassification rate ``1 - \max_k p_k``, which Breiman et al.
(1984) discuss and reject as a splitting rule because it isn't strictly
concave:

```@example losses
struct Misclassification <: SoleDecisionTrees.ClassificationLoss end

SoleDecisionTrees.noderisk(::Type{Misclassification}, nc::Vector{T}, nt::T) where {T<:AbstractFloat} =
    nt ≤ zero(T) ? zero(T) : one(T) - maximum(nc) / nt

SoleDecisionTrees.nodescore(::Type{Misclassification}, ncl::Vector{T}, ncr::Vector{T}, nl::T, nr::T) where {T<:AbstractFloat} =
    -(nl * SoleDecisionTrees.noderisk(Misclassification, ncl, nl) +
      nr * SoleDecisionTrees.noderisk(Misclassification, ncr, nr))

tree = SoleDecisionTree(DecisionTreeSetup(Classifier, Misclassification; max_depth=4), X, y3)
nnodes(tree), accuracy(tree, X, y3)
```

### Regression

You need `riskterm`, `noderisk` and `splitscore`, with the signatures shown in
[Regression: sufficient statistics](@ref). A custom loss sees its raw targets:
the default `targetshift` is zero and the default `targetscale` and
`riskscale` are one. The split scan only tracks the sample count and the
target sum on each side, so the split score must be computable from
``(S_L, n_L, S_R, n_R)`` and the parent's ``(S, n)``. In
practice that means a deviance of the form
``\sum_i a(y_i) + n\,h(\bar y)``. Criteria that need order statistics (absolute
error, quantile losses) don't fit this interface.

### Things to keep in mind

- `DecisionTreeSetup` accepts any subtype of `ClassificationLoss` or
  `RegressionLoss` that matches the task. Parametric custom losses are passed
  through unchanged; only `Tsallis`, `Renyi` and `Tweedie` get their parameter
  converted to the floating-point type and validated.
- A custom regression loss sees the raw targets. If it is invariant to a shift
  of the target, as least squares is, you can add a `targetshift` method
  returning the node mean `m` to get the same numerical protection as `Anova`.
  If it also scales like a deviance of power ``p``, a `targetscale` returning
  `m` and a `riskscale` returning ``s^{2-p}`` give the protection of the
  deviance losses, provided its formulas are written in terms of ``1 + z``.
- Higher scores are better, and an invalid candidate should score `typemin(T)`.
- Scores are compared with an absolute tolerance of `eps(T)` (a regression
  loss can change it with a `splittol` method), so keep them on a scale where
  meaningful differences are much larger than that.
- Fit-time checks such as "two classes only" or "positive targets" live in
  `check_data` and don't extend to new types automatically.

## Implementation notes and caveats

The following points were found while writing this page. They describe the
current behaviour of the code; they are not design guarantees.

- **`Tweedie{1}` is a `Poisson` setup.** `DecisionTreeSetup` replaces the
  boundary powers 0, 1 and 2 with `Anova`, `Poisson` and `Gamma`, so the setup's
  loss type isn't always the `Tweedie{P}` you passed (see [Tweedie](@ref)).
- **Normalised targets are relative to the node mean.** The deviance losses
  divide each node's targets by its mean, so a node's precision depends on its
  relative spread, not on the magnitude of the target. `Float32` resolves a
  relative spread down to about ``10^{-7}``. Below that, use
  `float_resolution=Float64`.
- **Rényi with q > 1 is not concave** (see [Rényi](@ref)), so impurity
  decreases can be negative. The default ``q = 2.5`` is in that range.
- **Class weights change the splits.** A single tree uses unit weights by
  default (`balance_weights=None`), a random forest balances each tree
  (`SubSamples`). Gini, entropy, twoing, Tsallis and Rényi rank splits
  differently depending on `w`; DKM and Hellinger rank them the same. For all
  criteria, `w` affects leaf labels and the stopping rule. See
  [Classification: weighted class counts](@ref).

## References

- Breiman, L. (1996). Technical note: Some properties of splitting criteria.
  *Machine Learning*, 24(1), 41–47.
- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984).
  *Classification and Regression Trees*. Wadsworth.
- Chaudhuri, P., Lo, W.-D., Loh, W.-Y., & Yang, C.-C. (1995). Generalized
  regression trees. *Statistica Sinica*, 5(2), 641–666.
- Cieslak, D. A., & Chawla, N. V. (2008). Learning decision trees for
  unbalanced data. In *Machine Learning and Knowledge Discovery in Databases
  (ECML PKDD 2008)*, LNCS 5211, 241–256. Springer.
- Cieslak, D. A., Hoens, T. R., Chawla, N. V., & Kegelmeyer, W. P. (2012).
  Hellinger distance decision trees are robust and skew-insensitive. *Data
  Mining and Knowledge Discovery*, 24(1), 136–158.
- Dietterich, T. G., Kearns, M., & Mansour, Y. (1996). Applying the weak
  learning framework to understand and improve C4.5. In *Proceedings of the
  13th International Conference on Machine Learning (ICML)*, 96–104.
- Drummond, C., & Holte, R. C. (2000). Exploiting the cost (in)sensitivity of
  decision tree splitting criteria. In *Proceedings of the 17th International
  Conference on Machine Learning (ICML)*.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting
  machine. *The Annals of Statistics*, 29(5), 1189–1232.
- Gajowniczek, K., Ząbkowski, T., & Orłowski, A. (2015). Comparison of decision
  trees with Rényi and Tsallis entropy applied for imbalanced churn dataset. In
  *Proceedings of the Federated Conference on Computer Science and Information
  Systems (FedCSIS)*.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of
  Statistical Learning* (2nd ed.). Springer.
- Jørgensen, B. (1987). Exponential dispersion models. *Journal of the Royal
  Statistical Society, Series B*, 49(2), 127–162.
- Jørgensen, B. (1997). *The Theory of Dispersion Models*. Chapman & Hall.
- Kearns, M., & Mansour, Y. (1996). On the boosting ability of top-down
  decision tree learning algorithms. In *Proceedings of the 28th Annual ACM
  Symposium on Theory of Computing (STOC)*, 459–468. Journal version: *Journal
  of Computer and System Sciences*, 58(1), 109–128 (1999).
- Maszczyk, T., & Duch, W. (2008). Comparison of Shannon, Renyi and Tsallis
  entropy used in decision trees. In *Artificial Intelligence and Soft
  Computing (ICAISC 2008)*, LNCS 5097, 643–651. Springer.
- McCullagh, P., & Nelder, J. A. (1989). *Generalized Linear Models* (2nd ed.).
  Chapman & Hall.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
  *Journal of Machine Learning Research*, 12, 2825–2830. See also the
  scikit-learn user guide, section *Decision Trees*, for its `gini`, `entropy`,
  `squared_error`, `friedman_mse` and `poisson` criteria.
- Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*, 1(1),
  81–106.
- Quinlan, J. R. (1993). *C4.5: Programs for Machine Learning*. Morgan
  Kaufmann.
- Raileanu, L. E., & Stoffel, K. (2004). Theoretical comparison between the
  Gini index and information gain criteria. *Annals of Mathematics and
  Artificial Intelligence*, 41(1), 77–93.
- Rényi, A. (1961). On measures of entropy and information. In *Proceedings of
  the Fourth Berkeley Symposium on Mathematical Statistics and Probability*,
  Vol. 1, 547–561. University of California Press.
- Shannon, C. E. (1948). A mathematical theory of communication. *Bell System
  Technical Journal*, 27, 379–423 and 623–656.
- Therneau, T. M., & Atkinson, E. J. *An Introduction to Recursive Partitioning
  Using the RPART Routines*. Vignette of the R package `rpart`.
- Tsallis, C. (1988). Possible generalization of Boltzmann–Gibbs statistics.
  *Journal of Statistical Physics*, 52(1–2), 479–487.
- Tweedie, M. C. K. (1984). An index which distinguishes between some
  important exponential families. In *Statistics: Applications and New
  Directions — Proceedings of the Indian Statistical Institute Golden Jubilee
  International Conference*, 579–604.
- Yang, Y., Qian, W., & Zou, H. (2018). Insurance premium prediction via
  gradient tree-boosted Tweedie compound Poisson models. *Journal of Business
  & Economic Statistics*, 36(3), 456–470.
