```@meta
CurrentModule = SoleDecisionTrees
```

# Configuration

A tree is configured with a `DecisionTreeSetup`, which fixes the learning task,
the splitting criterion (loss), the stopping rules and the floating-point type.
The setup is then passed to `SoleDecisionTree` together with the data, and
`apply` predicts with the fitted tree:

```julia
using SoleDecisionTrees

setup  = DecisionTreeSetup(Classifier, Gini; max_depth=8)
tree   = SoleDecisionTree(setup, X, y)
labels = tree.classlabels[apply(tree, Matrix{Float32}(X))]
```

Or in one call, with the loss as a keyword:

```julia
tree = SoleDecisionTree(Classifier, X, y; loss=Gini, max_depth=8)
```

Random forests are configured the same way, see [Random forests](@ref).

## `DecisionTreeSetup`

```julia
DecisionTreeSetup(method, loss=default_for(method); kwargs...)
DecisionTreeSetup{loss}(; kwargs...)
```

- `method`: `Classifier` or `Regressor`.
- `loss`: one of the [loss types](@ref "Losses") below. Defaults to `Entropy` for
  `Classifier` and `Anova` for `Regressor`. It must belong to the task: a
  `ClassificationLoss` for `Classifier` and a `RegressionLoss` for
  `Regressor`. Anything else, such as `DecisionTreeSetup(Classifier, Tweedie)`,
  throws an `ArgumentError`. The `DecisionTreeSetup{loss}` form has no task
  argument, and the task follows from the loss.

The result is a `DecisionTreeSetup{L,T}`, where `L` is the loss and `T` the
floating-point type. Both are type parameters, so the split search is compiled
specifically for the chosen loss and precision.

### Keyword arguments

| Keyword | Default | Meaning |
|---|---|---|
| `max_depth` | `30` | Maximum depth of the tree (the root has depth `0`). Must be between `1` and `30`. |
| `min_samples_leaf` | `5` | Minimum number of samples in each child. Candidate splits that leave fewer samples on either side are skipped. |
| `min_samples_split` | `20` | A node with fewer samples than this becomes a leaf. |
| `min_purity_increase` | `0.01` | Minimum improvement a split must achieve, per unit of (weighted) node size. If the best split improves impurity by less than `min_purity_increase × node size`, the node becomes a leaf. |
| `balance_weights` | `None` | Classification only. How the class weights are computed when `w` is not passed to `SoleDecisionTree`: [`None`](@ref) gives every class weight 1 (raw class frequencies); [`Classes`](@ref) balances them so that every class carries the same total weight (`w_k = n / (K c_k)`); [`SubSamples`](@ref) is the same as `Classes` for a single tree. |
| `max_features` | `AllFeats` | How many features each node tries: [`AllFeats`](@ref), [`Sqrt`](@ref), [`Log2`](@ref), [`Third`](@ref), [`Frac(f)`](@ref Frac) or [`NFeats(k)`](@ref NFeats). A type, resolved at fit time from the number of features. |
| `seed` | `42` | Seed of the features drawn at each node. With `AllFeats` it only orders the features, which matters only when two of them tie for the best split. |
| `float_resolution` | `Float32` | Floating-point type `T` used for the features, thresholds, weights and impurities. |

The defaults for `min_samples_leaf`, `min_samples_split` and
`min_purity_increase` follow R's `rpart`. To grow a full tree, as
DecisionTree.jl does by default, use:

```julia
DecisionTreeSetup(Classifier;
    min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0)
```

### Parametric losses

`Tsallis`, `Renyi` and `Tweedie` take a parameter. Pass it in the type, or pass
the bare type to get the default:

```julia
DecisionTreeSetup(Classifier, Tsallis{2})    # q = 2
DecisionTreeSetup(Classifier, Tsallis)       # q = 2.5 (default)
DecisionTreeSetup(Regressor,  Tweedie{1.2})  # p = 1.2
DecisionTreeSetup(Regressor,  Tweedie)       # p = 1.5 (default)
```

The parameter is converted to `float_resolution`, so `Tsallis{2}` becomes
`Tsallis{2.0f0}` with the default `Float32`.

The parameters are checked here, and an invalid one throws an
`ArgumentError`:

- the `Tsallis` order must be finite and positive;
- the `Renyi` order must be finite and non-negative (`Renyi{0}` is the Hartley
  entropy);
- `Tweedie{0}`, `Tweedie{1}` and `Tweedie{2}` become their exact limits
  `Anova`, `Poisson` and `Gamma`, and a power in `(0, 1)`, a negative or a
  non-finite one is rejected.

`Tsallis{1}` and `Renyi{1}` are accepted and use the Shannon entropy, their
limit at that order.

## Losses

### Classification

| Loss | Notes |
|---|---|
| [`Entropy`](@ref) | Default. Shannon entropy (C4.5, ID3). |
| [`Gini`](@ref) | Gini impurity (CART). Cheaper than entropy. |
| [`Twoing`](@ref) | Breiman's twoing rule. Good with many classes. |
| [`DKM`](@ref) | Two classes only. |
| [`Hellinger`](@ref) | Two classes only. Robust to class imbalance. |
| [`Tsallis`](@ref) | Tsallis entropy of order `q`, default `2.5`. |
| [`Renyi`](@ref) | Rényi entropy of order `q`, default `2.5`. |

`DKM` and `Hellinger` check at fit time that the target has exactly two
classes.

```@docs
Entropy
Gini
Twoing
DKM
Hellinger
Tsallis
Renyi
```

### Regression

| Loss | Notes | Target requirement |
|---|---|---|
| [`Anova`](@ref) | Default. Least squares. | none |
| [`FriedmanMSE`](@ref) | Same splits as `Anova`, mean-difference formula. | none |
| [`Gamma`](@ref) | Gamma deviance. | `y > 0` |
| [`Tweedie`](@ref) | Tweedie deviance with power `p`, default `1.5`. | `y ≥ 0` (`y > 0` if `p > 2`) |
| [`Poisson`](@ref) | Poisson deviance, for counts. | `y ≥ 0` |

Target requirements are checked at fit time.

```@docs
Anova
FriedmanMSE
Gamma
Tweedie
Poisson
```

## Fitting and predicting

```@docs
DecisionTreeSetup
SoleDecisionTree
apply
```

## Features tried at each split

Each rule is a type, resolved at fit time once the number of features `p` is
known.

```@docs
AllFeats
Sqrt
Log2
Third
Frac
NFeats
```

## Class weights

```@docs
None
Classes
SubSamples
```
