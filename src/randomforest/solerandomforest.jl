# ---------------------------------------------------------------------------------------- #
#                                 SoleRandomForest struct                                  #
# ---------------------------------------------------------------------------------------- #
"""
    SoleRandomForest{L,T}

A fitted random forest: the [`RandomForestSetup`](@ref) it was grown with, in `setup`,
and its trees, in `forest`, one [`DecisionGraph`](@ref) per tree. `L` is the loss and
`T` the float type of the data and the predictions.

Build it with [`SoleRandomForest(setup, X, y)`](@ref SoleRandomForest) or, in one call,
with [`SoleRandomForest(Classifier, X, y; kwargs...)`](@ref SoleRandomForest).
"""
struct SoleRandomForest{L<:AbstractLoss,T<:AbstractFloat} <: AbstractSoleModel
    setup::RandomForestSetup{L,T}
    forest::Vector{DecisionGraph{L,T}}

    @inline SoleRandomForest(
        setup::RandomForestSetup{L,T},
        forest::Vector{DecisionGraph{L,T}}  
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(setup, forest)
end

#     SoleRandomForest(setup, X, y, w, vnames, classlabels)
#     SoleRandomForest(setup, X, y, vnames)

# Grow the forest. Every public constructor ends in one of these two methods, once the
# data is a `Matrix{T}`, the class labels are coded as `1:nclasses` and the weights
# and names are known.

# The trees are independent, so they are grown in parallel, one per Julia thread
# (start Julia with `-t N` to use N threads). BLAS is limited to one thread meanwhile,
# so it does not compete with them, and restored at the end. Each tree is grown by
# `_SoleDecisionTree` on views of `X` and `y`, so the data is never copied.

# Classification: each tree draws `floor(bootstrap * nobs)` rows with replacement (a
# bootstrap sample), or uses every row when `bootstrap == 1.0`. Sampling with
# replacement leaves some rows out of each tree's sample: those out-of-bag rows are
# what an out-of-bag (OOB) error estimate is computed on. With
# `balance_weights=SubSamples` the class weights are recomputed on each tree's rows,
# overriding `w`; otherwise every tree uses `w`.
function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{Int},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs = length(y)
    nsamples = floor(Int, setup.bootstrap * nobs)

    forest = Vector{DecisionGraph{L,T}}(undef, setup.ntrees)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1) # one BLAS thread per Julia thread
    Threads.@threads for i in eachindex(forest)
        # the rows this tree is grown on: all of them when `bootstrap` is 1.0,
        # otherwise a bootstrap sample of `nsamples` rows, drawn with replacement so
        # that the rows left out are out-of-bag for this tree
        # NOTE every thread draws from the same `setup.dtsetup.rng`, which is not
        # thread safe: with more than one thread the draws are not reproducible
        idxs = isone(setup.bootstrap) ?
            (1:nobs) : sample(setup.dtsetup.rng, 1:nobs, nsamples; replace=true)

        # with `SubSamples`, balance the classes on this tree's rows only
        w_tree = setup.dtsetup.balance_weights === SubSamples ?
            balance_weights(T, view(y, idxs)) : w

        forest[i] = _SoleDecisionTree(
            setup.dtsetup,
            view(X, idxs, :),
            view(y, idxs),
            w_tree,
            vnames,
            classlabels
        )
    end
    BLAS.set_num_threads(nb) # restore

    return SoleRandomForest(setup, forest)
end

# Regression: each tree draws `floor(bootstrap * nobs)` rows with replacement (a
# bootstrap sample), from a generator seeded once for the whole forest.
function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs = length(y)
    nsamples = floor(Int, setup.bootstrap * nobs)

    forest = Vector{DecisionGraph{L,T}}(undef, setup.ntrees)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1) # one BLAS thread per Julia thread
    Threads.@threads for i in eachindex(forest)
        # bootstrap sample of the rows for this tree
        idxs = isone(setup.bootstrap) ?
            (1:nobs) : sample(setup.dtsetup.rng, 1:nobs, nsamples; replace=true)
        forest[i] = _SoleDecisionTree(
            setup.dtsetup,
            view(X, idxs, :),
            view(y, idxs),
            vnames
        )
    end
    BLAS.set_num_threads(nb) # restore

    return SoleRandomForest(setup, forest)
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
#   `assign`, compute the weights from `setup.dtsetup.balance_weights`, convert `X` to
#   `Matrix{T}`, and fit. For a DataFrame the feature names default to its column
#   names.

# already coded labels: `w`, `vnames` and `classlabels` can be passed explicitly
@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{Int};
    w::Vector{T}=balance_weights(setup.dtsetup.balance_weights, T, y),
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)))
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X, y, w, vnames, classlabels)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{T};
    vnames::Vector{String}=defaultnames(size(X, 2))
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X, y, vnames)

# a float matrix of another type than `T`: convert it, keep the coded labels
@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{Int};
    kwargs...
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, T.(X), y; kwargs...)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{<:AbstractFloat};
    kwargs...
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, T.(X), T.(y); kwargs...)

"""
    SoleRandomForest(setup::RandomForestSetup, X, y; vnames)
    SoleRandomForest(setup::RandomForestSetup, X, y; w, vnames, classlabels)

Fit a random forest configured by `setup` on the data `X`, `y`. Build the setup
explicitly, with [`RandomForestSetup`](@ref), when you want to reuse the same
configuration across several fits; otherwise see the one-call
[`SoleRandomForest(Classifier, X, y; kwargs...)`](@ref SoleRandomForest).

# Arguments
- `setup`: the forest configuration. Its loss decides the task: a classification loss
  grows a classification forest, a regression loss a regression forest.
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
  the weights given by the setup's `balance_weights`. With
  `balance_weights=SubSamples` it is ignored, since each tree recomputes its own.
- `classlabels::Vector{String}`: the names of the classes, in coded order. Defaults to
  the sorted distinct values of `y`, as strings.

# Examples
```julia
setup  = RandomForestSetup(Classifier, Gini; ntrees=100, max_features=Sqrt)
forest = SoleRandomForest(setup, X, y)
forest = SoleRandomForest(setup, df, labels) # names from the DataFrame
forest = SoleRandomForest(setup, X, y; vnames=["a", "b", "c"])
```
"""
function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    w::AbstractVector=T[],
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    isempty(w) && (w = balance_weights(setup.dtsetup.balance_weights, T, y_coded))
    SoleRandomForest(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded,
        w,
        vnames,
        classlabels
    )
end

# a DataFrame: the feature names default to its column names
function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf)
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    w = balance_weights(setup.dtsetup.balance_weights, T, y_coded)
    SoleRandomForest(setup, Matrix{T}(Xdf), y_coded, w, vnames, classlabels)
end

# regression: no labels to code and no weights, only conversions to `T`
@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y), vnames)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf)
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, Matrix{T}(Xdf), Vector{T}(y), vnames)

"""
    SoleRandomForest(Classifier, X, y; loss=Entropy, kwargs...)
    SoleRandomForest(Regressor, X, y; loss=Anova, kwargs...)

Build and fit a random forest in one call, without creating a
[`RandomForestSetup`](@ref) first.

This is the entry point when you just want a forest: the task type comes first, then
the data, and every option, both those of the setup and those of the fit, is passed
as a keyword. The setup is built internally and the call is forwarded to
`SoleRandomForest(setup, X, y; ...)`, so the result is the same as building the
setup yourself.

# Difference from `RandomForestSetup`
Here the loss is a **keyword** argument, `loss=...`. In `RandomForestSetup` it is
the second **positional** argument:
```julia
# one call
forest = SoleRandomForest(Classifier, X, y; loss=Gini, ntrees=100)

# same forest, in two steps
setup  = RandomForestSetup(Classifier, Gini; ntrees=100)
forest = SoleRandomForest(setup, X, y)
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
- `loss`: the split criterion of every tree. It must match the task, otherwise an
  `ArgumentError` is thrown.
  - Classification: `Entropy` (default), `Gini`, `DKM`, `Twoing`, `Hellinger`,
    `Tsallis`, `Renyi`.
  - Regression: `Anova` (default), `FriedmanMSE`, `Poisson`, `Gamma`, `Tweedie`.

Forwarded to the setup (see [`RandomForestSetup`](@ref) for the details):
- `ntrees::Int=20`: the number of trees, at least 1.
- `bootstrap::Real=0.7`: the size of each tree's bootstrap sample, as a fraction of
  the rows, in `(0, 1]`. The rows are drawn with replacement; `1.0` uses every row.
- `max_depth::Int=30`: the maximum depth of each tree, between 1 and 30.
- `max_features=All`: how many features to try at each split, see [`All`](@ref),
  [`Sqrt`](@ref), [`Log2`](@ref), [`Third`](@ref), [`Frac`](@ref), [`NFeats`](@ref).
  `Sqrt` (classification) or `Third` (regression) are the usual choices for a forest.
- `balance_weights=None`: classification only. `None` (unit class weights),
  `Classes` (balanced on the whole `y`) or `SubSamples` (balanced on each tree's
  rows).
- `min_samples_leaf::Int=1`: the minimum number of observations in a leaf.
- `min_samples_split::Int=10`: the minimum number of observations needed to split
  a node.
- `min_purity_increase::Real=0.01`: the minimum decrease in impurity for a split
  to be kept.
- `rng::AbstractRNG=Xoshiro(42)`: the generator for the rows of each tree and the
  features tried at each split.
- `float_resolution::Type=Float32`: the float type `T` used for the data and the
  fitted trees.

Forwarded to the fit (see
[`SoleRandomForest(setup, X, y)`](@ref SoleRandomForest):
- `vnames`: the feature names. Defaults to the column names of a DataFrame, or to
  generated names for a matrix.
- `w`: classification only, the class weights, one per class. Accepted only when
  `y` is a `Vector{Int}` already coded as `1:nclasses` and `X` a `Matrix`. When
  omitted, the weights follow `balance_weights`.

# Examples
```julia
forest = SoleRandomForest(Classifier, X, y)
forest = SoleRandomForest(
    Classifier, df, labels;
    loss=Gini,
    ntrees=25,
    max_features=Sqrt,
    balance_weights=SubSamples
)
forest = SoleRandomForest(
    Regressor, X, y;
    ntrees=50,
    max_features=Third,
    float_resolution=Float64
)
```
"""
function SoleRandomForest(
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
    setup = RandomForestSetup{L}(; setup_kw...)
    return SoleRandomForest(setup, args...; fit_kw...)
end