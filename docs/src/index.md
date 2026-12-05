```@meta
CurrentModule = SoleDecisionTrees
```

# SoleDecisionTrees

Documentation for [SoleDecisionTrees](https://github.com/aclai-lab/SoleDecisionTrees.jl).

SoleDecisionTrees grows decision trees and Breiman random forests, for
classification and regression, with a choice of split criteria: seven for
classification (Gini, entropy, twoing, Hellinger, ...) and five for regression
(least squares, Poisson, gamma and Tweedie deviances, ...).

```julia
using SoleDecisionTrees

# a decision tree
tree   = SoleDecisionTree(Classifier, X, y; loss=Gini, max_depth=8)
labels = tree.classlabels[apply(tree, Matrix{Float32}(X))]

# a random forest
forest = SoleRandomForest(Regressor, X, y; ntrees=100, max_features=Third)
yhat   = apply(forest, X)
```

- [Configuration](@ref) covers every setting of a tree and the fitting API.
- [Random forests](@ref) covers the forest-specific settings.
- [Split criteria](@ref) explains each loss and how to choose one.
- [How the decision graph is built](@ref) documents the fitted model's structure.

```@index
```

---

## License

MIT License

---

## About

Developed by the [ACLAI Lab](https://aclai.unife.it/en/) @
University of Ferrara.
