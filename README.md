# SoleDecisionTrees

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://aclai-lab.github.io/SoleDecisionTrees.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://aclai-lab.github.io/SoleDecisionTrees.jl/dev/)
[![Build Status](https://github.com/aclai-lab/SoleDecisionTrees.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/aclai-lab/SoleDecisionTrees.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/aclai-lab/SoleDecisionTrees.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/aclai-lab/SoleDecisionTrees.jl)

`SoleDecisionTrees.jl` fits decision trees under two learning strategies,
selected by which config you pass to `fit`:

- **Heuristic** ([`DecisionTreeConfig`](https://aclai-lab.github.io/SoleDecisionTrees.jl/dev/)):
  the classic greedy, loss-driven search (CART/C4.5-style), with a choice of
  eleven classification and regression losses (`Gini`, `Entropy`, `Anova`,
  `Poisson`, ...).
- **SAT-based** (`SATConfig`, `HybridConfig`): trees built by encoding the
  learning problem as a Boolean satisfiability instance and calling an SMT
  solver, after Narodytska et al., *"Learning Optimal Decision Trees with
  SAT"* (2018).
  - `SATConfig` searches, by iterative deepening, for a tree that is
    *provably* of minimum depth among the trees that classify the training
    set with zero error. The encoding is exponential in the depth, so this
    is best kept for small datasets.
  - `HybridConfig` grows the tree greedily, as `DecisionTreeConfig` does,
    and calls the SAT solver only once a region's sample count drops below
    a threshold -- optimal terminal subtrees for a fraction of the cost of
    solving the whole dataset at once.

Every strategy fits into the same `DecisionGraph`/`apply` pair, so a
SAT-grown tree is used exactly like a heuristic one:

```julia
using SoleDecisionTrees
const SDT = SoleDecisionTrees

# heuristic
h_config = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Entropy)
h_tree = SDT.fit(h_config, X, y)

# SAT-optimal
s_config = SDT.SATConfig(; max_depth=4)
s_tree = SDT.fit(s_config, X, y)

# hybrid
hy_config = SDT.HybridConfig(h_config; threshold=0.02, sat_max_depth=4)
hy_tree = SDT.fit(hy_config, X, y)

SDT.apply(h_tree, X); SDT.apply(s_tree, X); SDT.apply(hy_tree, X)
```
