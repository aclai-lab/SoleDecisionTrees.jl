# ---------------------------------------------------------------------------------------- #
#                                 SoleDecisionTree struct                                  #
# ---------------------------------------------------------------------------------------- #
"""
    SoleDecisionTree{L,T}

A fitted decision tree. `L` is the loss and `T` the float type of the data and the
predictions.

# Fields
- `setup`: the [`DecisionTreeSetup`](@ref) the tree was grown with.
- `graph`: the tree, a `MetaGraph` (MetaGraphsNext.jl) whose vertices hold the nodes;
  see the "Decision graph" page of the documentation for its layout.
- `featurenames::Vector{String}`: the name of each column of the training `X`.
- `classlabels::Vector{String}`: classification only, the class names in coded order:
  a predicted class index `k` is the label `classlabels[k]`. Empty for regression.

Build it with [`SoleDecisionTree(setup, X, y)`](@ref SoleDecisionTree) or, in one call,
with [`SoleDecisionTree(Classifier, X, y; kwargs...)`](@ref SoleDecisionTree).
"""
struct SoleDecisionTree{L<:AbstractLoss,T<:AbstractFloat} <: AbstractSoleModel
    setup::DecisionTreeSetup{L,T}
    graph::MetaGraph{<:Int,<:SimpleGraph}
    featurenames::Vector{String}
    classlabels::Vector{String}

    @inline SoleDecisionTree(
        setup::DecisionTreeSetup{L,T},
        graph::MetaGraph{<:Int,<:SimpleGraph},
        featurenames::Vector{String},
        classlabels::Vector{String}
    ) where {L<:AbstractLoss,T<:AbstractFloat} =
        new{L,T}(setup, graph, featurenames, classlabels)
end

#     _SoleDecisionTree(setup, X, y, w, featurenames, classlabels; rng) -> MetaGraph
#     _SoleDecisionTree(setup, X, y, featurenames; rng)                 -> MetaGraph

# Grow one tree and return its graph. This is the core every public
# constructor, and every tree of a forest, ends in. `X` and `y` can be views: a forest
# passes the rows of each tree as views of the whole data, so it is never copied.

# The tree is grown depth-first from an explicit stack, not by recursion. Each node
# popped from the stack gets the next id, so ids follow a pre-order visit; `split!`
# either stores the node as a leaf, or stores its split and returns where its rows
# divide, and the two children are pushed right first so that the left one is grown
# next. `apply` relies on this order (see docs/src/graph.md).

# At each node a `FeatureSampler` draws the features to try, at least
# `max_feats(setup.max_features, nfeats)` of them, from every column of `X`. The nodes
# store `feature` as a column of `X`, so it always indexes `featurenames` directly.

# `rng` draws those features. A single tree seeds it from `setup.seed`; a forest passes
# each tree its own generator, so that the trees do not all draw the same features.

# Classification: `w` holds one weight per class, `classlabels` the class names in
# coded order. When omitted, `w` follows `setup.balance_weights`, `featurenames` are
# generated and `classlabels` are the sorted distinct codes of `y`, as strings.
function _SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{UInt16},
    w::AbstractVector{T}=balance_weights(setup.balance_weights, T, y),
    featurenames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)));
    rng::AbstractRNG=Xoshiro(setup.seed)
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs, nfeats, nclasses = check_data(L, X, y, featurenames, classlabels)
    fs = FeatureSampler(nfeats, max_feats(setup.max_features, nfeats))

    buffer = ClassificationBuffer{L,T}(nobs, nclasses)
    node = BufferNode(0, 1:nobs, trues(nfeats))
    nodes, stack, id = init(T, node)

    @inbounds while !isempty(stack)
        node, parent, side = pop!(stack)
        id += 1

        split_at = split!(
            nodes, setup, buffer, node, id, X, y, w, nclasses, fs, nfeats, rng)

        nodes[parent, id] = side

        if split_at > 0
            l, r = fork(node, split_at)
            push!(stack, (r, id, :right))
            push!(stack, (l, id, :left))
        end
    end

    return nodes
end

# Regression: no class weights nor labels, the leaves predict the mean target.
function _SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{T},
    featurenames::Vector{String};
    rng::AbstractRNG=Xoshiro(setup.seed)
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs, nfeats = check_data(L, X, y, featurenames)
    fs = FeatureSampler(nfeats, max_feats(setup.max_features, nfeats))

    buffer = RegressionBuffer{L,T}(nobs)
    node = BufferNode(0, 1:nobs, trues(nfeats))
    nodes, stack, id = init(T, node)

    @inbounds while !isempty(stack)
        node, parent, side = pop!(stack)
        id += 1
        split_at = split!(nodes, setup, buffer, node, id, X, y, fs, nfeats, rng)
        nodes[parent, id] = side

        if split_at > 0
            l, r = fork(node, split_at)
            push!(stack, (r, id, :right))
            push!(stack, (l, id, :left))
        end
    end

    return nodes
end

#     SoleDecisionTree(setup, X, y, w, featurenames, classlabels)
#     SoleDecisionTree(setup, X, y, featurenames)

# Fit a tree. Every public constructor ends in one of these two methods, once the data
# has eltype `T` and, for classification, the labels are coded as `1:nclasses`. The
# weights, names and class labels default as in `_SoleDecisionTree`. They grow the
# graph with `_SoleDecisionTree` and pair it with the setup.
function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{UInt16},
    w::AbstractVector{T}=balance_weights(setup.balance_weights, T, y),
    featurenames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)))
) where {L<:ClassificationLoss,T<:AbstractFloat}
    return SoleDecisionTree(
        setup,
        _SoleDecisionTree(setup, X, y, w, featurenames, classlabels),
        featurenames,
        classlabels
    )
end

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{T},
    featurenames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    return SoleDecisionTree(
        setup,
        _SoleDecisionTree(setup, X, y, featurenames),
        featurenames,
        String[]
    )
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
"""
    SoleDecisionTree(setup::DecisionTreeSetup, X, y; featurenames)
    SoleDecisionTree(setup::DecisionTreeSetup, X, y; w, featurenames)

Fit a decision tree configured by `setup` on the data `X`, `y`. Each node tries the
number of features given by the setup's `max_features` (every column by default),
drawn from the setup's `seed`, so the same setup on the same data always gives the
same tree. Build the setup explicitly, with
[`DecisionTreeSetup`](@ref), when you want to reuse the same configuration across
several fits; otherwise see the one-call
[`SoleDecisionTree(Classifier, X, y; kwargs...)`](@ref SoleDecisionTree).

# Arguments
- `setup`: the tree configuration. Its loss decides the task: a classification loss
  grows a classification tree, a regression loss a regression tree.
- `X`: the features, an `AbstractMatrix` with one row per observation, or an
  `AbstractDataFrame`. It is converted to `Matrix{T}`, where `T` is the setup's
  `float_resolution`; a matrix whose eltype is already `T` is used as is.
- `y`: the targets. For classification any labels are accepted (strings, integers,
  symbols, ...) and are coded internally as `1:nclasses`, in sorted order. For
  regression they are converted to `Vector{T}`.

# Keywords
- `featurenames::Vector{String}`: the feature names, one per column of `X`. Defaults to the
  column names of a DataFrame, or to `"V1"`, `"V2"`, ... for a matrix.
- `w::AbstractVector`: classification only, the class weights, `w[k]` being the weight
  of the `k`-th class in sorted order. Defaults to the weights given by the setup's
  `balance_weights`.

# Examples
```julia
setup = DecisionTreeSetup(Classifier, Gini; max_depth=10)
tree = SoleDecisionTree(setup, X, y)
tree = SoleDecisionTree(setup, df, labels) # names from the DataFrame
tree = SoleDecisionTree(setup, X, y; featurenames=["a", "b", "c"])
```
"""
function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    w::AbstractVector=[],
    featurenames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_encoded = encode(y)
    isempty(w) && (w = balance_weights(setup.balance_weights, T, y_encoded))
    SoleDecisionTree(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_encoded,
        w isa Vector{T} ? w : T.(w),
        featurenames,
        classlabels
    )
end

# a DataFrame: the feature names default to its column names
function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    Xdf::AbstractDataFrame,
    args...;
    featurenames=names(Xdf),
    kwargs...
) where {L<:ClassificationLoss,T<:AbstractFloat}
    SoleDecisionTree(setup, Matrix{T}(Xdf), args...; featurenames, kwargs...)
end

# regression: no labels to code and no weights, only conversions to `T`
@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    featurenames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y), featurenames)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    Xdf::AbstractDataFrame,
    args...;
    featurenames=names(Xdf)
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, Matrix{T}(Xdf), args...; featurenames)

"""
    SoleDecisionTree(Classifier, X, y; loss=Entropy, kwargs...)
    SoleDecisionTree(Regressor, X, y; loss=Anova, kwargs...)

Build and fit a decision tree in one call, without creating a
[`DecisionTreeSetup`](@ref) first.

This is the entry point when you just want a tree: the task type comes first, then
the data, and every option, both those of the setup and those of the fit, is passed
as a keyword. The setup is built internally and the call is forwarded to
`SoleDecisionTree(setup, X, y; ...)`, so the result is the same as building the
setup yourself.

# Difference from `DecisionTreeSetup`
Here the loss is a **keyword** argument, `loss=...`. In `DecisionTreeSetup` it is
the second **positional** argument:
```julia
# one call
tree = SoleDecisionTree(Classifier, X, y; loss=Gini, max_depth=10)

# same tree, in two steps
setup = DecisionTreeSetup(Classifier, Gini; max_depth=10)
tree  = SoleDecisionTree(setup, X, y)
```
Build the setup explicitly when you want to reuse the same configuration across
several fits, e.g. in cross-validation.

# Arguments
- `Classifier` or `Regressor`: the task.
- `X`: the features, an `AbstractMatrix` with one row per observation, or an
  `AbstractDataFrame`. It is converted to `Matrix{T}`, where `T` is the
  `float_resolution`.
- `y`: the targets, an `AbstractVector`. For classification any labels are
  accepted (strings, integers, symbols, ...) and are coded internally. For
  regression they are converted to `Vector{T}`.

# Keywords
Loss:
- `loss`: the split criterion. It must match the task, otherwise an
  `ArgumentError` is thrown.
  - Classification: `Entropy` (default), `Gini`, `DKM`, `Twoing`, `Hellinger`,
    `Tsallis`, `Renyi`.
  - Regression: `Anova` (default), `FriedmanMSE`, `Poisson`, `Gamma`, `Tweedie`.

Forwarded to the setup (see [`DecisionTreeSetup`](@ref) for the details):
- `max_depth::Int=30`: the maximum depth of the tree, between 1 and 30.
- `balance_weights=None`: classification only. `None` (unit class weights),
  `Classes` (balanced on `y`) or `SubSamples` (the same as `Classes` for a single
  tree).
- `min_samples_leaf::Int=5`: the minimum number of observations in a leaf.
- `min_samples_split::Int=20`: the minimum number of observations needed to split
  a node.
- `min_purity_increase::Real=0.01`: the minimum decrease in impurity for a split
  to be kept.
- `max_features=AllFeats`: how many features each node tries, see [`AllFeats`](@ref),
  [`Sqrt`](@ref), [`Log2`](@ref), [`Third`](@ref), [`Frac`](@ref), [`NFeats`](@ref).
- `seed::Int=42`: the seed of the features drawn at each node.
- `float_resolution::Type=Float32`: the float type `T` used for the data and the
  fitted tree.

Forwarded to the fit (see
[`SoleDecisionTree(setup, X, y)`](@ref SoleDecisionTree)):
- `featurenames`: the feature names. Defaults to the column names of a DataFrame, or to
  generated names for a matrix.
- `w`: classification only, the class weights, one per class in sorted order. When
  omitted, the weights follow `balance_weights`.

# Examples
```julia
tree = SoleDecisionTree(Classifier, X, y)
tree = SoleDecisionTree(
    Classifier, df, labels;
    loss=Gini,
    balance_weights=Classes
)
tree = SoleDecisionTree(
    Regressor, X, y;
    loss=Poisson,
    max_depth=8,
    float_resolution=Float64
)
```
"""
function SoleDecisionTree(
    ::Type{M},
    args...;
    loss::Type{L}=M === Classifier ? Entropy : Anova,
    kwargs...
) where {M<:AbstractMethod,L<:AbstractLoss}
    check_task(M, loss)
    # split the keywords between the fit (`featurenames`, `w`) and the setup (all others)
    kw = values(kwargs)
    setup_kw = Base.structdiff(kw, NamedTuple{(:featurenames, :w)})
    fit_kw = Base.structdiff(kw, setup_kw)
    setup = DecisionTreeSetup{L}(; setup_kw...)
    return SoleDecisionTree(setup, args...; fit_kw...)
end
