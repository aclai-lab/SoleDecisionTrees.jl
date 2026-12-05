# ---------------------------------------------------------------------------------------- #
#                                     tie-breaking rules                                   #
# ---------------------------------------------------------------------------------------- #
# rules for choosing a class when two or more classes get the same number of votes
# (the `rule` keyword of `apply` on a forest). trees store only the winning class at
# each leaf, not the class distribution, so the forest votes by hard majority; soft
# voting (averaging leaf probabilities) is not available.
# - `First`: the lowest class index wins, i.e. the first label in `classlabels`.
#            Deterministic; it is what scikit-learn's `argmax` over votes does.
# - `Rand`:  a tied class is drawn uniformly at random, as in R's `randomForest`
#            and Weka. Reproducible through the `seed` keyword.
struct First <: AbstractBestGuess end
struct Rand <: AbstractBestGuess end

@inline encode_bestguess(::Type{First}, votes::AbstractVector{Int}, ::AbstractRNG) =
    argmax(votes)

function encode_bestguess(::Type{Rand}, votes::AbstractVector{Int}, rng::AbstractRNG)
    top = maximum(votes)
    top_idxs = find(t -> t === top, votes)

    return first(shuffle(rng, top_idxs))
end

# ---------------------------------------------------------------------------------------- #
#                                      tree voting                                         #
# ---------------------------------------------------------------------------------------- #
# function barriers: `SoleRandomForest.forest` has an abstract element type, so each
# tree is walked in its own call, where the graph's concrete type is known. `vote!`
# adds one vote per row for the class its leaf predicts, `sumtrees!` adds the tree's
# regression prediction to the running sums.
function vote!(
    votes::Matrix{Int},
    tree::MetaGraph{<:Int,<:SimpleGraph},
    X::AbstractMatrix{T}
) where {T<:AbstractFloat}
    @inbounds for i in axes(X, 1)
        votes[Int(apply(tree, 1, @view X[i, :])), i] += 1
    end
    return votes
end

function sumtrees!(
    sums::Vector{T},
    tree::MetaGraph{<:Int,<:SimpleGraph},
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

# `tree[v]` is a dictionary lookup in the `MetaGraph`, so each step reads the node and
# its adjacency list once: one lookup per visited node, the leaf included.
function apply(
    tree::MetaGraph{<:Int,<:SimpleGraph},
    v::Int,
    instance::SubArray{T, 1}
) where {T<:AbstractFloat}
    fadjlist = tree.graph.fadjlist
    @inbounds while true
        node = tree[v]
        adj = fadjlist[v]
        length(adj) == 1 && return node.outcome
        v = adj[instance[node.feature] < node.threshold ? 2 : 3]
    end
end

#     apply(::Type{L}, tree::MetaGraph, X::Matrix{T})

# Predict every row of `X` with a fitted tree graph, one graph walk per row. `L` is
# the loss the tree was fitted with and selects the return type:
# - `L <: ClassificationLoss`: a `Vector{Int}` of class indices into the tree's
#   `classlabels`, so `classlabels[apply(L, tree, X)]` gives the labels;
# - `L <: RegressionLoss`: a `Vector{T}` of predicted targets.

# `X` must have the tree's float type `T` and its features in the same columns as the
# training data. The graph is passed in directly, so these methods also serve as
# the function barrier for `SoleDecisionTree.graph`, whose field type is abstract.
function apply(
    ::Type{L},
    tree::MetaGraph{<:Int,<:SimpleGraph},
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
    tree::MetaGraph{<:Int,<:SimpleGraph},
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
`classlabels`; use `d.classlabels[apply(d, X)]` to get the labels. For regression it
returns a `Vector{T}` of predicted targets, the mean target of the leaf each row falls
in.

`X` must be a `Matrix{T}` with the tree's float type (`Float32` by default) and the
features in the same columns as the training data. A sample goes to the left child
of a split when `x[feature] < threshold`, otherwise to the right.

# Example
```julia
setup = DecisionTreeSetup(Classifier)
tree = SoleDecisionTree(setup, X, y)
labels = tree.classlabels[apply(tree, Matrix{Float32}(X))]
```
"""
@inline apply(d::SoleDecisionTree{L,T}, args...) where{L,T} =
    apply(L, d.graph, args...)

# ---------------------------------------------------------------------------------------- #
#                                   apply random forest                                    #
# ---------------------------------------------------------------------------------------- #
"""
    apply(rf::SoleRandomForest, X; rule=First, seed=rf.setup.dtsetup.seed)

Predict every row of `X` with the forest `rf`. `X` can be any `AbstractMatrix` or an
`AbstractDataFrame`, with the features in the same columns as the training data; it
is converted to the forest's float type.

For classification each tree casts one vote and the class with the most votes is
returned, as an index into `rf.classlabels`: use `rf.classlabels[apply(rf, X)]` to get
the labels. When classes tie, `rule` chooses among them (both rules are unexported):
- `SoleDecisionTrees.First` (default): the lowest class index, i.e. the first in
  `classlabels`, as scikit-learn does;
- `SoleDecisionTrees.Rand`: one of the tied classes uniformly at random, as R's
  `randomForest` and Weka do. The draw uses a generator seeded with `seed`, by default
  the forest's own seed, so the same call always returns the same predictions.

For regression the prediction is the mean of the trees' predictions; `rule` and
`seed` are ignored.

# Example
```julia
forest = SoleRandomForest(Classifier, X, y; ntrees=100, max_features=Sqrt)
labels = forest.classlabels[apply(forest, X)]
```
"""
function apply(
    rf::SoleRandomForest{L,T},
    X::Matrix{T};
    rule::Type{B}=First,
    seed::Int=rf.setup.dtsetup.seed
) where {L<:ClassificationLoss,B<:AbstractBestGuess,T<:AbstractFloat}
    nclass = length(rf.classlabels)
    votes = zeros(Int, nclass, size(X, 1))

    for i in eachindex(rf.forest)
        vote!(votes, rf.forest[i], X)
    end

    rng = Xoshiro(seed)

    predictions = Vector{Int}(undef, size(votes, 2))
    @inbounds for i in axes(votes, 2)
        predictions[i] = encode_bestguess(rule, @view(votes[:, i]), rng)
    end
    return predictions
end

function apply(
    rf::SoleRandomForest{L,T},
    X::Matrix{T};
    kwargs...
) where {L<:RegressionLoss,T<:AbstractFloat}
    sums = zeros(T, size(X, 1))
    for i in eachindex(rf.forest)
        sumtrees!(sums, rf.forest[i], X)
    end
    return sums ./ T(length(rf.forest))
end

@inline apply(rf::SoleRandomForest{L,T}, X::AbstractMatrix; kwargs...) where {L,T} =
    apply(rf, Matrix{T}(X); kwargs...)

@inline apply(rf::SoleRandomForest{L,T}, Xdf::AbstractDataFrame; kwargs...) where {L,T} =
    apply(rf, Matrix{T}(Xdf); kwargs...)
