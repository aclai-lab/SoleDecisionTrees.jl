# ---------------------------------------------------------------------------------------- #
#                                 SoleDecisionTree struct                                  #
# ---------------------------------------------------------------------------------------- #
struct SoleDecisionTree{L<:AbstractLoss,T<:AbstractFloat} <: AbstractSoleModel
    setup::DecisionTreeSetup{L,T}
    graph::DecisionGraph{L,T}

    @inline SoleDecisionTree(
        setup::DecisionTreeSetup{L,T},
        graph::DecisionGraph{L,T}  
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(setup, graph)
end

#     _SoleDecisionTree(setup, X, y, w, vnames, classlabels; rows, sw, rng, check)
#     _SoleDecisionTree(setup, X, y, vnames; rows, sw, rng, check)

# Grow one tree and return its `DecisionGraph`. This is the core every public
# constructor, and every tree of a forest, ends in.

# Keywords
# - `rows::Vector{Int}`: the rows of `X` the tree is grown on, repetitions allowed;
#   a forest passes its bootstrap sample here, so `X` is never copied. Taken over
#   and reordered by the fit. Defaults to every row once.
# - `sw::AbstractVector{T}`: one weight per row of `X` (not per entry of `rows`);
#   `UnitWeights` (the default) for an unweighted fit.
# - `rng::AbstractRNG`: drives the choice of features at each node when
#   `setup.max_features` is below the number of features; unused otherwise.
# - `check::Bool`: validate the data first. A forest validates once and passes
#   `false` for its trees.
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
    # draw the `fs` features tried at this node (all of them when `max_features=All`)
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
    # draw the `fs` features tried at this node (all of them when `max_features=All`)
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

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    w = balance_weights(setup.balance_weights, T, y_coded)
    SoleDecisionTree(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded,
        w,
        vnames,
        classlabels
    )
end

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

Forwarded to the setup (see [`DecisionTreeSetup`](@ref)):
- `max_depth::Int=30`: the maximum depth of the tree, between 1 and 30.
- `max_features=AllFeats`: how many features to try at each split, see
  [`AllFeats`](@ref), [`SqrtFeats`](@ref), [`Log2Feats`](@ref),
  [`ThirdFeats`](@ref), [`FracFeats`](@ref), [`NFeats`](@ref).
- `min_samples_leaf::Int=5`: the minimum number of observations in a leaf.
- `min_samples_split::Int=20`: the minimum number of observations needed to split
  a node.
- `min_purity_increase::Real=0.01`: the minimum decrease in impurity for a split
  to be kept.
- `balance_weights::Bool=true`: classification only. If `true`, the default class
  weights are computed from the classes in `y` so that every class carries the
  same total weight; if `false`, every class gets weight 1 (raw frequencies).
  Ignored when `w` is passed explicitly.
- `float_resolution::Type=Float32`: the float type `T` used for the data and the
  fitted tree.

Forwarded to the fit:
- `vnames`: the feature names. Defaults to the column names of a DataFrame, or to
  generated names for a matrix.
- `w`: classification only, the class weights, one entry per class (`w[k]` is the
  weight of class `k`). When omitted, it depends on the setup's `balance_weights`:
  balanced weights computed from `y` if `true`, unit weights if `false`. An explicit
  `w` always takes precedence.

# Examples
```julia
tree = SoleDecisionTree(Classifier, X, y)
tree = SoleDecisionTree(Classifier, df, labels; loss=Gini, max_features=SqrtFeats)
tree = SoleDecisionTree(Classifier, X, y; balance_weights=false)  # raw class frequencies
tree = SoleDecisionTree(Regressor, X, y; loss=Poisson, max_depth=8,
                        float_resolution=Float64)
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
