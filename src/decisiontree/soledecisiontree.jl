# ---------------------------------------------------------------------------------------- #
#                                 SoleDecisionTree struct                                  #
# ---------------------------------------------------------------------------------------- #
"""
    SoleDecisionTree{L,T}

A fitted decision tree: the [`DecisionTreeSetup`](@ref) it was grown with, in `setup`,
and the tree itself, in `graph`, as a [`DecisionGraph`](@ref). `L` is the loss and `T`
the float type of the data and the predictions.

Build it with [`SoleDecisionTree(setup, X, y)`](@ref SoleDecisionTree)
or, in one call, with [`SoleDecisionTree(Classifier, X, y; kwargs...)`](@ref SoleDecisionTree).
"""
struct SoleDecisionTree{L<:AbstractLoss,T<:AbstractFloat} <: AbstractSoleModel
    setup::DecisionTreeSetup{L,T}
    graph::DecisionGraph{L,T}

    @inline SoleDecisionTree(
        setup::DecisionTreeSetup{L,T},
        graph::DecisionGraph{L,T}
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(setup, graph)
end

#     _SoleDecisionTree(setup, X, y, w, vnames, classlabels)
#     _SoleDecisionTree(setup, X, y, vnames)

# Grow one tree and return its `DecisionGraph`. This is the core every public
# constructor, and every tree of a forest, ends in. `X` and `y` can be views: a forest
# passes the rows of each tree as views of the whole data, so it is never copied.

# The tree is grown depth-first from an explicit stack, not by recursion. Each node
# popped from the stack gets the next id, so ids follow a pre-order visit; `split!`
# either stores the node as a leaf, or stores its split and returns where its rows
# divide, and the two children are pushed right first so that the left one is grown
# next. `apply` relies on this order, see `DecisionGraph`.

# The `fs` features the tree may split on, as resolved from `setup.max_features`, are
# drawn once from `setup.rng`, without replacement, before growing: every node tries
# the same subset. The returned graph keeps only the names of the drawn features.
# NOTE the nodes store `feature` as a column of `X`, while `featurenames` lists only
# the drawn features: the two agree only when `max_features=All`.

# Classification: `w` holds one weight per class, `classlabels` the class names in
# coded order.
function _SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{Int},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs, nfeats = check_data(L, X, y, vnames, classlabels)
    fs = encode_max_feats(setup.max_features, nfeats)

    buffer = ClassificationBuffer{L,T}(nobs, length(classlabels))
    node = BufferNode(0, 1:nobs, trues(nfeats))
    nodes, stack, id = init(T, node)
    # draw the `fs` features the whole tree may split on (all of them, in random
    # order, when `max_features=All`)
    features = sample(setup.rng, 1:nfeats, fs; replace=false)

    @inbounds while !isempty(stack)
        node, parent, side = pop!(stack)
        id += 1

        split_at = split!(
            nodes, setup, buffer, node, id, X, y, w, features, classlabels)

        nodes[parent, id] = side

        if split_at > 0
            l, r = fork(node, split_at)
            push!(stack, (r, id, :right))
            push!(stack, (l, id, :left))
        end
    end

    return DecisionGraph{L,T}(nodes, vnames[features], classlabels)
end

# Regression: no class weights nor labels, the leaves predict the mean target.
function _SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs, nfeats = check_data(L, X, y, vnames)
    fs = encode_max_feats(setup.max_features, nfeats)

    buffer = RegressionBuffer{L,T}(nobs)
    node = BufferNode(0, 1:nobs, trues(nfeats))
    nodes, stack, id = init(T, node)
    # draw the `fs` features the whole tree may split on (all of them, in random
    # order, when `max_features=All`)
    features = sample(setup.rng, 1:nfeats, fs; replace=false)

    @inbounds while !isempty(stack)
        node, parent, side = pop!(stack)
        id += 1
        split_at = split!(nodes, setup, buffer, node, id, X, y, features)
        nodes[parent, id] = side

        if split_at > 0
            l, r = fork(node, split_at)
            push!(stack, (r, id, :right))
            push!(stack, (l, id, :left))
        end
    end

    return DecisionGraph{L,T}(nodes, vnames[features])
end

#     SoleDecisionTree(setup, X, y, w, vnames, classlabels)
#     SoleDecisionTree(setup, X, y, vnames)

# Fit a tree. Every public constructor ends in one of these two methods, once the data
# is a `Matrix{T}`, the class labels are coded as `1:nclasses` and the weights and
# names are known. They grow the graph with `_SoleDecisionTree` and pair it with the
# setup.
function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{Int},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    return SoleDecisionTree(
        setup,
        _SoleDecisionTree(setup, X, y, w, vnames, classlabels)
    )
end

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    return SoleDecisionTree(
        setup,
        _SoleDecisionTree(setup, X, y, vnames)
    )
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
# Public constructors from a setup. They bring the data to the form the core methods
# above expect, in this order:
# - `Matrix{T}` and coded `Vector{Int}` labels: fill in the default weights, names and
#   class labels from keywords, and fit;
# - a matrix of another float type: convert it (and a regression target) to `T`;
# - any `AbstractMatrix` or `AbstractDataFrame` and any labels: code the labels with
#   `assign`, compute the weights from `setup.balance_weights`, convert `X` to
#   `Matrix{T}`, and fit. For a DataFrame the feature names default to its column
#   names.

# already coded labels: `w`, `vnames` and `classlabels` can be passed explicitly
@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{Int};
    w::Vector{T}=balance_weights(setup.balance_weights, T, y),
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)))
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, X, y, w, vnames, classlabels)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{T};
    vnames::Vector{String}=defaultnames(size(X, 2))
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, X, y, vnames)

# a float matrix of another type than `T`: convert it, keep the coded labels
@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{Int};
    kwargs...
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, T.(X), y; kwargs...)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{<:AbstractFloat};
    kwargs...
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, T.(X), T.(y); kwargs...)

"""
    SoleDecisionTree(setup::DecisionTreeSetup, X, y; vnames)
    SoleDecisionTree(setup::DecisionTreeSetup, X, y; w, vnames, classlabels)

Fit a decision tree configured by `setup` on the data `X`, `y`. Build the setup
explicitly, with [`DecisionTreeSetup`](@ref), when you want to reuse the same
configuration across several fits; otherwise see the one-call
[`SoleDecisionTree(Classifier, X, y; kwargs...)`](@ref SoleDecisionTree).

# Arguments
- `setup`: the tree configuration. Its loss decides the task: a classification loss
  grows a classification tree, a regression loss a regression tree.
- `X`: the features, an `AbstractMatrix` with one row per observation, or an
  `AbstractDataFrame`. It is converted to `Matrix{T}`, where `T` is the setup's
  `float_resolution`.
- `y`: the targets. For classification any labels are accepted (strings, integers,
  symbols, ...) and are coded internally as `1:nclasses`, in sorted order. For
  regression they are converted to `Vector{T}`.

# Keywords
- `vnames::Vector{String}`: the feature names, one per column of `X`. Defaults to the
  column names of a DataFrame, or to `"V1"`, `"V2"`, ... for a matrix.

When `X` is a `Matrix` and `y` a `Vector{Int}` of labels already coded as
`1:nclasses` (classification only), two more keywords are accepted:
- `w::Vector{T}`: the class weights, `w[k]` being the weight of class `k`. Defaults to
  the weights given by the setup's `balance_weights`.
- `classlabels::Vector{String}`: the names of the classes, in coded order. Defaults to
  the sorted distinct values of `y`, as strings.

# Examples
```julia
setup = DecisionTreeSetup(Classifier, Gini; max_depth=10)
tree = SoleDecisionTree(setup, X, y)
tree = SoleDecisionTree(setup, df, labels) # names from the DataFrame
tree = SoleDecisionTree(setup, X, y; vnames=["a", "b", "c"])
```
"""
function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    w::AbstractVector=T[],
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    isempty(w) && (w = balance_weights(setup.balance_weights, T, y_coded))
    SoleDecisionTree(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded,
        w,
        vnames,
        classlabels
    )
end

# a DataFrame: the feature names default to its column names
function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf)
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    w = balance_weights(setup.balance_weights, T, y_coded)
    SoleDecisionTree(setup, Matrix{T}(Xdf), y_coded, w, vnames, classlabels)
end

# regression: no labels to code and no weights, only conversions to `T`
@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y), vnames)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf)
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, Matrix{T}(Xdf), Vector{T}(y), vnames)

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
- `max_features=All`: how many features the tree may split on, see [`All`](@ref),
  [`Sqrt`](@ref), [`Log2`](@ref), [`Third`](@ref), [`Frac`](@ref), [`NFeats`](@ref).
- `balance_weights=None`: classification only. `None` (unit class weights),
  `Classes` (balanced on `y`) or `SubSamples` (the same as `Classes` for a single
  tree).
- `min_samples_leaf::Int=5`: the minimum number of observations in a leaf.
- `min_samples_split::Int=20`: the minimum number of observations needed to split
  a node.
- `min_purity_increase::Real=0.01`: the minimum decrease in impurity for a split
  to be kept.
- `rng::AbstractRNG=Xoshiro(42)`: the generator for the features the tree may split
  on.
- `float_resolution::Type=Float32`: the float type `T` used for the data and the
  fitted tree.

Forwarded to the fit (see
[`SoleDecisionTree(setup, X, y)`](@ref SoleDecisionTree)):
- `vnames`: the feature names. Defaults to the column names of a DataFrame, or to
  generated names for a matrix.
- `w`: classification only, the class weights, one per class. Accepted only when
  `y` is a `Vector{Int}` already coded as `1:nclasses` and `X` a `Matrix`. When
  omitted, the weights follow `balance_weights`.

# Examples
```julia
tree = SoleDecisionTree(Classifier, X, y)
tree = SoleDecisionTree(
    Classifier, df, labels;
    loss=Gini,
    max_features=Sqrt,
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
    # split the keywords between the fit (`vnames`, `w`) and the setup (all others)
    kw = values(kwargs)
    setup_kw = Base.structdiff(kw, NamedTuple{(:vnames, :w)})
    fit_kw = Base.structdiff(kw, setup_kw)
    setup = DecisionTreeSetup{L}(; setup_kw...)
    return SoleDecisionTree(setup, args...; fit_kw...)
end
