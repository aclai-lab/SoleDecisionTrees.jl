```@meta
CurrentModule = SoleDecisionTrees
```

# Random forests

A random forest is configured with a `RandomForestSetup` and fitted with
`SoleRandomForest`, in the same way as a single tree:

```julia
using SoleDecisionTrees

setup  = RandomForestSetup(Classifier, Gini; ntrees=100, max_features=Sqrt)
forest = SoleRandomForest(setup, X, y)
labels = forest.classlabels[apply(forest, X)]
```

Or in one call, with the loss as a keyword:

```julia
forest = SoleRandomForest(Regressor, X, y; ntrees=100, max_features=Third)
```

## How the forest is grown

The package implements Breiman's (2001) random forest:

- **Bootstrap.** Each tree is grown on its own sample of
  `floor(bootstrap * n)` rows, drawn with replacement (`bootstrap=0.7` by
  default). With `bootstrap=1.0` every tree uses every row, without resampling.
- **Features per node.** Every node draws its own subset of the features, with
  the size set by `max_features`. That is a new draw at each split, not one
  random subspace per tree. `Sqrt` is the usual choice for classification and
  `Third` for regression. The default, `AllFeats`, gives bagged trees.
- **Class weights.** For classification, `balance_weights=SubSamples` (the
  default) balances each tree's classes on its own bootstrap sample. `Classes`
  balances them once on the whole `y` and `None` uses unit weights.
- **Deeper trees.** The tree-level defaults are looser than for a single tree
  (`min_samples_leaf=1`, `min_samples_split=10`), since averaging removes the
  variance of deep trees.

Every tree gets its own random number generator, derived from `seed`, which
draws both its rows and the features tried at its nodes. Fitting the same setup
on the same data always gives the same forest, whatever the number of threads.
Forests fitted with nearby seeds don't share trees.

The trees are independent, so they are grown in parallel on Julia's threads.
Start Julia with `-t N` to use `N` threads. Each tree is grown on views of the
data, so the rows are never copied.

## Prediction

For classification each tree votes for the class of the leaf a row falls in,
and the class with the most votes wins. Trees don't store class
probabilities, so there is no soft voting. Ties are broken by `rule`:
`SoleDecisionTrees.First` (the default) takes the lowest class index and
`SoleDecisionTrees.Rand` draws one of the tied classes, reproducibly from
`seed`. For regression the prediction is the mean of the trees' predictions.

## API

```@docs
RandomForestSetup
SoleRandomForest
```

`apply` on a forest is documented with the tree version, in
[Fitting and predicting](@ref).
