# ---------------------------------------------------------------------------------------- #
#                                     classification                                       #
# ---------------------------------------------------------------------------------------- #
"""
    Gini <: ClassificationLoss

Gini impurity, `1 - Σₖ pₖ²`, the default splitting rule of CART.

Cheap — no transcendental functions — and in practice almost indistinguishable
from [`Entropy`](@ref) in accuracy. Prefer it when fit time matters.
"""
struct Gini <: ClassificationLoss end

"""
    Entropy <: ClassificationLoss

Shannon entropy, `-Σₖ pₖ log pₖ`, the splitting rule of C4.5 and ID3.

Slightly more expensive than [`Gini`](@ref) — one logarithm per class per
candidate split — and marginally more inclined to produce balanced trees.
"""
struct Entropy <: ClassificationLoss end

"""
    DKM <: ClassificationLoss

The Dietterich-Kearns-Mansour impurity, `2√(p(1-p))`.

Provably yields smaller trees than Gini or entropy for the same training
accuracy, and like [`Hellinger`](@ref) it is less sensitive to class imbalance.
Two-class problems only.
"""
struct DKM <: ClassificationLoss end

"""
    Twoing <: ClassificationLoss

Breiman's twoing rule: at each node, choose the split that best separates the
classes into two *superclasses*, scoring

    (w_l·w_r / w²) · (Σₖ |p_{k,l} - p_{k,r}|)² / 4

Unlike Gini and Entropy this looks at the two sides' distributions jointly
rather than summing a per-side impurity, which makes it markedly better at
finding splits that isolate a group of classes at once. It tends to produce more
balanced, more interpretable trees on problems with many classes.

Because the score is not an additive impurity, the improvement used for the
`min_purity_increase` stopping rule is measured on the Gini scale, so that the
parameter keeps a single meaning across every rule in the package.
"""
struct Twoing <: ClassificationLoss end

"""
    Hellinger <: ClassificationLoss

Hellinger distance between the class-conditional distributions of the two
branches (Cieslak & Chawla, 2008).

Its defining property is *skew insensitivity*: the score normalises each class
by that class's own total, so it does not degrade as the class ratio becomes
extreme. On strongly imbalanced problems it routinely beats Gini and entropy,
which are pulled towards the majority class.

Two-class problems only — the distance is defined between a pair of
distributions and has no canonical multiclass form. Fitting it to more than two
classes throws an `ArgumentError` at fit time rather than returning a meaningless
tree.

As with [`Twoing`](@ref), the score is not an impurity, so the improvement used
for the `min_purity_increase` stopping rule is measured on the Gini scale.
"""
struct Hellinger <: ClassificationLoss end

"""
    Tsallis <: ClassificationLoss

    Tsallis{Q} <: ClassificationLoss
    Tsallis(q::Real) -> Type{Tsallis{q}}

Tsallis entropy of order `q`, `(1 - Σₖ pₖ^q) / (q - 1)` (default `q = 2.5`).

A one-parameter family that interpolates the two classical criteria: `q → 1` recovers
the Shannon entropy of [`Entropy`](@ref) (used exactly at `q = 1`) and `q = 2` the
[`Gini`](@ref) impurity. Larger `q` puts more weight on the dominant class, smaller `q`
on which classes are present. Concave, hence a proper impurity, for every `q > 0`;
[`DecisionTreeSetup`](@ref) rejects `q ≤ 0` and a non-finite `q` with an
`ArgumentError`.
"""
struct Tsallis{Q} <: ClassificationLoss end
Tsallis(q::Real) = Tsallis{q}

"""
    Renyi{Q} <: ClassificationLoss
    Renyi(q::Real) -> Type{Renyi{q}}

Rényi entropy of order `q`, `log(Σₖ pₖ^q) / (1 - q)` in nats (default `q = 2.5`).

The family spans the Hartley entropy (`q = 0`, the log of the number of classes
present), the Shannon entropy of [`Entropy`](@ref) (`q → 1`, used exactly at `q = 1`),
the collision entropy (`q = 2`) and the min-entropy (`q → ∞`).
[`DecisionTreeSetup`](@ref) accepts any finite `q ≥ 0` and throws an `ArgumentError`
otherwise.

The Rényi entropy is concave for `0 < q ≤ 1` but not in general for `q > 1`, which
includes the default: a split can then report a negative impurity decrease, and the
stopping rule rejects it. Prefer `q ≤ 1`, or [`Tsallis`](@ref), which is concave for
every `q > 0`.
"""
struct Renyi{Q} <: ClassificationLoss end
Renyi(q::Real) = Renyi{q}

# ---------------------------------------------------------------------------------------- #
#                                      regression                                          #
# ---------------------------------------------------------------------------------------- #
"""
    Anova <: RegressionLoss

Least-squares regression: node risk is the sum of squared error about the
node's mean, and a split is worth the error it removes. The default
regression rule, and the `anova` method of R's `rpart`.

Appropriate whenever the target is unbounded and roughly symmetric. For skewed,
strictly positive targets prefer [`Gamma`](@ref); for counts, [`Poisson`](@ref).
"""
struct Anova <: RegressionLoss end

"""
    FriedmanMSE <: RegressionLoss

Friedman's mean-squared-error improvement score,

    w_l·w_r·(μ_l - μ_r)² / (w_l + w_r)

familiar from gradient boosting and from scikit-learn's `friedman_mse`.

This is algebraically *identical* to the sum of squared error that
[`Anova`](@ref) removes — the two select the same splits and report the same
improvement, up to rounding. The formula is written in terms of the difference
of the two group means rather than as a difference of two large squared sums,
so on its own it does not lose precision when the target has a large mean
relative to its spread.

In the tree, both criteria see the node's targets centred on the node mean,
which keeps every sum small, so both stay accurate in the default `Float32` even
for large, tightly clustered targets such as prices or populations. Choose
`FriedmanMSE` for parity with gradient-boosting and scikit-learn code that uses
it.
"""
struct FriedmanMSE <: RegressionLoss end

"""
    Poisson <: RegressionLoss

Poisson deviance, for count targets: numbers of claims, visits, defects, events.

A node predicts the mean count `μ`, and its risk is the Poisson deviance

    2 Σᵢ [yᵢ log(yᵢ/μ) - (yᵢ - μ)]

with `0 log 0 = 0` (McCullagh & Nelder, 1989). The variance of a Poisson count
equals its mean, so the deviance weighs a difference between counts by the size
of the counts, rather than by its square as least squares does. A child whose
targets are all zero has zero deviance and is a valid split. Like
[`Gamma`](@ref) and [`Tweedie`](@ref) it uses the full deviance, and it is the
`P → 1` limit of `Tweedie{P}`.

Every observation counts with exposure one: there is no exposure or offset
column, so to model a rate, divide the counts by their exposure first.

Requires non-negative targets.

# References
McCullagh, P. & Nelder, J. A. (1989). *Generalized Linear Models*, 2nd ed.
Chapman & Hall.
"""
struct Poisson <: RegressionLoss end

"""
    Gamma <: RegressionLoss

Gamma deviance, for strictly positive, right-skewed targets whose variance grows
with their mean — insurance claim sizes, durations, concentrations.

Because the deviance depends on the target only through `y/μ`, the rule is
scale-free: multiplying the whole target by a constant leaves the fitted tree
unchanged. Least squares has no such property, and on skewed data it is pulled
hard by the upper tail.

Requires strictly positive targets.
"""
struct Gamma <: RegressionLoss end

"""
    Tweedie{P} <: RegressionLoss

Tweedie deviance with variance power `P`, typically `1 < P < 2` (default `1.5`).

The Tweedie family interpolates between [`Poisson`](@ref) at `P = 1` and
[`Gamma`](@ref) at `P = 2`, and in that open interval it describes a
compound-Poisson–gamma distribution: a point mass at zero plus a continuous
positive part. That is the canonical model for pure premium, total claim cost
per policy, rainfall totals, and any other quantity that is exactly zero much of
the time and continuously distributed when it is not.

`P` is checked by [`DecisionTreeSetup`](@ref):
- `1 < P < 2` requires non-negative targets; a child whose targets are all zero
  is a valid split.
- `P > 2` (for example `3`, the inverse Gaussian) requires strictly positive
  targets.
- `P = 0`, `1` and `2` are replaced by their exact limits [`Anova`](@ref),
  [`Poisson`](@ref) and [`Gamma`](@ref).
- `0 < P < 1`, where no Tweedie distribution exists, negative and non-finite `P`
  throw an `ArgumentError`.
"""
struct Tweedie{P} <: RegressionLoss end
Tweedie(p::Real) = Tweedie{p}
