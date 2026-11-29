# ---------------------------------------------------------------------------------------- #
#                                     tie-breaking rules                                   #
# ---------------------------------------------------------------------------------------- #
# rules for choosing a class when two or more classes get the same number of votes.
# trees store only the winning class at each leaf, not the class distribution, so the
# forest votes by hard majority and soft voting (averaging leaf probabilities) is not
# available.
# - `:first`:  the lowest class index wins, i.e. the first label in `classlabels`.
#              Deterministic; it is what scikit-learn's `argmax` over votes does.
# - `:random`: a tied class is drawn uniformly at random, as in R's `randomForest`
#              and Weka. Reproducible through the `rng` keyword.
const TIEBREAKS = (:first, :random)

@inline tiebreak(::Val{:first}, votes::AbstractVector{Int}, ::AbstractRNG) = argmax(votes)

function tiebreak(::Val{:random}, votes::AbstractVector{Int}, rng::AbstractRNG)
    top = maximum(votes)
    nties = count(==(top), votes)
    nties == 1 && return argmax(votes)

    k = rand(rng, 1:nties)
    @inbounds for c in eachindex(votes)
        votes[c] == top && (k -= 1) == 0 && return c
    end
end

# ---------------------------------------------------------------------------------------- #
#                                      tree voting                                         #
# ---------------------------------------------------------------------------------------- #
# function barriers: `DecisionGraph.graph` is an abstractly typed field, so each tree is
# walked in its own call, where the graph's concrete type is known.
function vote!(
    votes::Matrix{Int},
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    X::Matrix{T}
) where {T<:AbstractFloat}
    @inbounds for i in axes(X, 1)
        votes[Int(apply(tree, 1, @view X[i, :])), i] += 1
    end
    return votes
end

function sumtrees!(
    sums::Vector{T},
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    X::Matrix{T}
) where {T<:AbstractFloat}
    @inbounds for i in axes(X, 1)
        sums[i] += apply(tree, 1, @view X[i, :])
    end
    return sums
end

# ---------------------------------------------------------------------------------------- #
#                                  apply graph walking                                     #
# ---------------------------------------------------------------------------------------- #
#     apply(tree::MetaGraph, v::Int, instance::SubArray{T,1}) -> T

# Walk one sample down a fitted tree, starting at vertex `v` (`1` for the root), and
# return the `outcome` of the leaf it lands in: a class index stored as a `T` for
# classification, the leaf's mean target for regression.

# The walk does not read the edge labels (`:left`, `:right`, `:root`). It relies on
# the layout of the adjacency lists that the fitting code produces (see the
# invariants in docs/src/graph.md):
# - every split node's list is `[parent, left, right]`, the root included thanks to
#   its `:root` self-loop (`[1, left, right]`);
# - every leaf's list is `[parent]`, so a node is a leaf when its list has length 1;
# - vertex codes equal vertex labels, so `tree[v]` can be indexed with a code taken
#   from an adjacency list.
# At a split the sample goes left (entry 2) when `instance[feature] < threshold` and
# right (entry 3) otherwise. A `NaN` feature value fails the comparison and so always
# goes right.

# This is the inner loop of every prediction, so it is kept free of allocations and
# of checks. It assumes `instance` has at least as many entries as the tree has
# features. Changing how the graph is built (more than two children, pruning, a
# different id order) requires changing this walk.
function apply(
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    v::Int,
    instance::SubArray{T, 1}
) where {T<:AbstractFloat}
    while length(tree.graph.fadjlist[v]) > 1 
        dir = instance[tree[v].feature] < tree[v].threshold ? 1 : 2
        v = tree.graph.fadjlist[v][dir+1]
    end

    return tree[v].outcome
end

#     apply(::Type{L}, tree::MetaGraph, X::Matrix{T})

# Predict every row of `X` with a fitted tree graph, one graph walk per row. `L` is
# the loss the tree was fitted with and selects the return type:
# - `L <: ClassificationLoss`: a `Vector{Int}` of class indices into the tree's
#   `classlabels`, so `classlabels[apply(L, tree, X)]` gives the labels;
# - `L <: RegressionLoss`: a `Vector{T}` of predicted targets.

# `X` must have the tree's float type `T` and its features in the same columns as the
# training data. The graph is passed in directly, so these methods also serve as
# the function barrier for `DecisionGraph.graph`, whose field type is abstract.
function apply(
    ::Type{L},
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    X::Matrix{T}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    predictions = Vector{Int}(undef, size(X,1))

    @inbounds for i in axes(X, 1)
        predictions[i] = apply(tree, 1, @view X[i, :])
    end

    return predictions
end

function apply(
    ::Type{L},
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    X::Matrix{T}
) where {L<:RegressionLoss,T<:AbstractFloat}
    predictions = Vector{T}(undef, size(X,1))

    @inbounds for i in axes(X, 1)
        predictions[i] = apply(tree,  1, @view X[i,:])
    end

    return predictions
end

"""
    apply(d::SoleDecisionTree{L,T}, X::Matrix{T})

Predict every row of `X` with the fitted decision tree `d`.

For classification it returns a `Vector{Int}` of class indices into the tree's
`classlabels`; use `d.graph.classlabels[apply(d, X)]` to get the labels. For
regression it returns a `Vector{T}` of predicted targets, the mean target of the
leaf each row falls in.

`X` must be a `Matrix{T}` with the tree's float type (`Float32` by default) and the
features in the same columns as the training data. A sample goes to the left child
of a split when `x[feature] < threshold`, otherwise to the right.

# Example
```julia
setup = DecisionTreeSetup(Classifier)
tree = SoleDecisionTree(setup, X, y)
labels = tree.graph.classlabels[apply(tree, Matrix{Float32}(X))]
```
"""
@inline apply(d::SoleDecisionTree{L,T}, args...) where{L,T} =
    apply(L, d.graph.graph, args...)

# ---------------------------------------------------------------------------------------- #
#                                   apply random forest                                    #
# ---------------------------------------------------------------------------------------- #
"""
    apply(rf::SoleRandomForest, X; tiebreak=:first, rng=Xoshiro(rf.setup.seed))

Predict every row of `X` with the forest `rf`.

For classification each tree casts one vote and the class with the most votes is
returned, as an index into the trees' `classlabels`. When classes tie, `tiebreak`
chooses among them:
- `:first` (default): the lowest class index, i.e. the first in `classlabels`, as
  scikit-learn does;
- `:random`: one of the tied classes uniformly at random, as R's `randomForest` and
  Weka do. The draw uses `rng`, seeded by default from the forest's `seed`, so the
  same call always returns the same predictions.

For regression the prediction is the mean of the trees' predictions; `tiebreak`
and `rng` are ignored.
"""
function apply(
    rf::SoleRandomForest{L,T},
    X::Matrix{T};
    tiebreak::Symbol=:first,
    rng::AbstractRNG=Random.Xoshiro(rf.setup.seed)
) where {L<:ClassificationLoss,T<:AbstractFloat}
    tiebreak in TIEBREAKS || throw(ArgumentError(
        "unknown tiebreak :$tiebreak, choose one of $(join(repr.(TIEBREAKS), ", "))."
    ))

    nclass = length(first(rf.forest).classlabels)
    votes = zeros(Int, nclass, size(X, 1))
    for tree in rf.forest
        vote!(votes, tree.graph, X)
    end

    return decide(Val(tiebreak), votes, rng)
end

function decide(rule::Val, votes::Matrix{Int}, rng::AbstractRNG)
    predictions = Vector{Int}(undef, size(votes, 2))
    @inbounds for i in axes(votes, 2)
        predictions[i] = tiebreak(rule, @view(votes[:, i]), rng)
    end
    return predictions
end

function apply(
    rf::SoleRandomForest{L,T},
    X::Matrix{T};
    kwargs...
) where {L<:RegressionLoss,T<:AbstractFloat}
    sums = zeros(T, size(X, 1))
    for tree in rf.forest
        sumtrees!(sums, tree.graph, X)
    end
    return sums ./ T(length(rf.forest))
end

@inline apply(rf::SoleRandomForest{L,T}, X::AbstractMatrix; kwargs...) where {L,T} =
    apply(rf, Matrix{T}(X); kwargs...)

@inline apply(rf::SoleRandomForest{L,T}, Xdf::AbstractDataFrame; kwargs...) where {L,T} =
    apply(rf, Matrix{T}(Xdf); kwargs...)
