# Since the earlier random decision forests by Tin Kam Ho used the “random subspace method,”
# where each tree got a random subset of features.

# “Our method relies on an autonomous, pseudo-random procedure to select a small number
# of dimensions from a given feature space …”
# Ho, Tin Kam. “The random subspace method for constructing decision forests.”
# IEEE transactions on pattern analysis and machine intelligence 20.8 (1998): 832-844.

# However, a few years later, Leo Breiman described the procedure of selecting different
# subsets of features for each node (while a tree was given the full set of features)
# Leo Breiman’s formulation has become the “trademark” random forest algorithm that we 
# typically refer to these days when we speak of “random forest”

# “… random forest with random features is formed by selecting at random, at each node,
# a small group of input variables to split on.”
# Breiman, Leo. “Random Forests” Machine learning 45.1 (2001): 5-32.

# This project uses exclusively the Breiman's approach.

# ---------------------------------------------------------------------------------------- #
#                                 SoleRandomForest struct                                  #
# ---------------------------------------------------------------------------------------- #
"""
    SoleRandomForest{L,T}

A fitted random forest: the [`RandomForestSetup`](@ref) it was grown with, in `setup`,
and its trees, in `forest`, one [`MetaGraph`](@ref) per tree. `L` is the loss and
`T` the float type of the data and the predictions.

Build it with [`SoleRandomForest(setup, X, y)`](@ref SoleRandomForest) or, in one call,
with [`SoleRandomForest(Classifier, X, y; kwargs...)`](@ref SoleRandomForest).
"""
struct SoleRandomForest{L<:AbstractLoss,T<:AbstractFloat} <: AbstractSoleModel
    setup::RandomForestSetup{L,T}
    forest::Vector{MetaGraph{<:Int,<:SimpleGraph}}

    featurenames::Vector{String}
    classlabels::Vector{String}

    @inline SoleRandomForest(
        setup::RandomForestSetup{L,T},
        forest::Vector{MetaGraph{<:Int,<:SimpleGraph}},
        featurenames::Vector{String},
        classlabels::Vector{String}
    ) where {L<:AbstractLoss,T<:AbstractFloat} =
        new{L,T}(setup, forest, featurenames, classlabels)
end

#     forest_rows(setup, nobs) -> (idxs, rngs)

# The rows every tree is grown on, drawn once before the trees are grown so they can be
# reused afterwards (for example by the out-of-bag estimate). `idxs` has one column per
# tree: a bootstrap sample of `floor(bootstrap * nobs)` rows drawn with replacement, so
# the rows missing from column `i` are out-of-bag for tree `i`. When `bootstrap` is 1.0
# every tree uses every row and `idxs` is `nothing`.
# Tree `i` draws its column from its own generator `Xoshiro(base + i)`; `rngs` returns
# these generators, already advanced past the draw, and each tree goes on using its own
# for the features at its nodes, exactly as if it had drawn its rows itself.
function forest_rows(setup::RandomForestSetup, nobs::Int)
    rng = Xoshiro(setup.dtsetup.seed)
    nsamples = floor(Int, setup.bootstrap * nobs)
    idxs = Matrix{Int}(undef, nsamples, setup.ntrees)

    if isone(setup.bootstrap)
        idxs .= 1:nobs
    else
        Threads.@threads for i in 1:setup.ntrees
            sample!(rng, 1:nobs, view(idxs, :, i); replace=true)
        end
    end

    return idxs, rng
end

#     SoleRandomForest(setup, X, y, w, featurenames, classlabels)
#     SoleRandomForest(setup, X, y, featurenames)

# Grow the forest. Every public constructor ends in one of these two methods, once the
# data has eltype `T` and, for classification, the labels are coded as `1:nclasses`.
# When omitted, `w` follows the setup's `balance_weights`, `featurenames` are generated and
# `classlabels` are the sorted distinct codes of `y`, as strings.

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
    X::AbstractMatrix{T},
    y::AbstractVector{<:Int},
    w::AbstractVector{T}=balance_weights(setup.dtsetup.balance_weights, T, y),
    featurenames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)))
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs = size(X, 1)
    forest = Vector{MetaGraph{<:Int,<:SimpleGraph}}(undef, setup.ntrees)
    # every tree's rows and generator, drawn once (see `forest_rows`)
    idxs, rng = forest_rows(setup, nobs)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1) # one BLAS thread per Julia thread
    Threads.@threads for i in eachindex(forest)
        w_tree = setup.dtsetup.balance_weights === SubSamples ?
            balance_weights(T, view(y, idxs[:,i])) : w

        forest[i] = _SoleDecisionTree(
            setup.dtsetup,
            @view(X[idxs[:,i],:]),
            @view(y[idxs[:,i]]),
            w_tree,
            featurenames,
            classlabels;
            rng
        )
    end
    BLAS.set_num_threads(nb) # restore

    rf = SoleRandomForest(setup, forest, featurenames, classlabels)

    return setup.oob_score ? 
        (rf, oob_predict(rf, X, y, idxs, setup.voting, nobs)) :
        (rf, OOBClassification{T}())
end

# Regression: each tree draws `floor(bootstrap * nobs)` rows with replacement (a
# bootstrap sample), from its own generator, as for classification.
function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{T},
    featurenames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs = size(X, 1)
    forest = Vector{MetaGraph{<:Int,<:SimpleGraph}}(undef, setup.ntrees)
    # every tree's rows and generator, drawn once (see `forest_rows`)
    idxs, rng = forest_rows(setup, nobs)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1) # one BLAS thread per Julia thread
    Threads.@threads for i in eachindex(forest)
        forest[i] = _SoleDecisionTree(
            setup.dtsetup,
            @view(X[idxs[:,i],:]),
            @view(y[idxs[:,i]]),
            featurenames;
            rng
        )
    end
    BLAS.set_num_threads(nb) # restore

    rf = SoleRandomForest(setup, forest, featurenames, String[])

    return setup.oob_score ? 
        (rf, oob_predict(rf, X, y, idxs, nobs)) :
        (rf, OOBClassification{T}())
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
"""
    SoleRandomForest(setup::RandomForestSetup, X, y; featurenames)
    SoleRandomForest(setup::RandomForestSetup, X, y; w, featurenames)

Fit a random forest configured by `setup` on the data `X`, `y`. Each tree is grown
on its own bootstrap sample of the rows and, at every node, tries its own random
subset of the columns, both drawn from the setup's `seed`, so the same setup on the same data always gives
the same forest. Build the setup explicitly, with [`RandomForestSetup`](@ref), when
you want to reuse the same configuration across several fits; otherwise see the
one-call
[`SoleRandomForest(Classifier, X, y; kwargs...)`](@ref SoleRandomForest).

# Arguments
- `setup`: the forest configuration. Its loss decides the task: a classification loss
  grows a classification forest, a regression loss a regression forest.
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
  `balance_weights`. With `balance_weights=SubSamples` it is ignored, since each tree
  recomputes its own.

# Examples
```julia
setup  = RandomForestSetup(Classifier, Gini; ntrees=100, max_features=Sqrt)
forest = SoleRandomForest(setup, X, y)
forest = SoleRandomForest(setup, df, labels) # names from the DataFrame
forest = SoleRandomForest(setup, X, y; featurenames=["a", "b", "c"])
```
"""
function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    w::AbstractVector=[],
    featurenames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    isempty(w) && (w = balance_weights(setup.dtsetup.balance_weights, T, y_coded))
    SoleRandomForest(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded,
        w isa Vector{T} ? w : T.(w),
        featurenames,
        classlabels
    )
end

# a DataFrame: the feature names default to its column names
function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    Xdf::AbstractDataFrame,
    args...;
    featurenames=names(Xdf),
    kwargs...
) where {L<:ClassificationLoss,T<:AbstractFloat}
    SoleRandomForest(setup, Matrix{T}(Xdf), args...; featurenames, kwargs...)
end

# regression: no labels to code and no weights, only conversions to `T`
@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    featurenames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y), featurenames)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    Xdf::AbstractDataFrame,
    args...;
    featurenames=names(Xdf)
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, Matrix{T}(Xdf), args...; featurenames)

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

Forwarded to the setup, forest level (see [`RandomForestSetup`](@ref) for the
details):
- `ntrees::Int=20`: the number of trees, at least 1.
- `bootstrap::Real=0.7`: the size of each tree's bootstrap sample, as a fraction of
  the rows, in `(0, 1]`. The rows are drawn with replacement; `1.0` uses every row.
- `max_features=All`: how many features each node tries, drawn anew at every node,
  see [`All`](@ref), [`Sqrt`](@ref), [`Log2`](@ref), [`Third`](@ref), [`Frac`](@ref),
  [`NFeats`](@ref). `Sqrt` (classification) or `Third` (regression) are the usual
  choices for a forest.
- `seed::Int=42`: the seed for each tree's rows and features. The same seed on the
  same data gives the same forest.

Forwarded to the setup, tree level (see [`DecisionTreeSetup`](@ref)):
- `max_depth::Int=30`: the maximum depth of each tree, between 1 and 30.
- `balance_weights=SubSamples`: classification only. `None` (unit class weights),
  `Classes` (balanced on the whole `y`) or `SubSamples` (balanced on each tree's
  rows).
- `min_samples_leaf::Int=1`: the minimum number of observations in a leaf.
- `min_samples_split::Int=10`: the minimum number of observations needed to split
  a node.
- `min_purity_increase::Real=0.01`: the minimum decrease in impurity for a split
  to be kept.
- `float_resolution::Type=Float32`: the float type `T` used for the data and the
  fitted trees.

Forwarded to the fit (see
[`SoleRandomForest(setup, X, y)`](@ref SoleRandomForest)):
- `featurenames`: the feature names. Defaults to the column names of a DataFrame, or to
  generated names for a matrix.
- `w`: classification only, the class weights, one per class in sorted order. When
  omitted, the weights follow `balance_weights`.

# Examples
```julia
forest = SoleRandomForest(Classifier, X, y)
forest = SoleRandomForest(
    Classifier, df, labels;
    loss=Gini,
    ntrees=25,
    max_features=Sqrt,
    balance_weights=Classes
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
    # split the keywords between the fit (`featurenames`, `w`) and the setup (all others)
    kw = values(kwargs)
    setup_kw = Base.structdiff(kw, NamedTuple{(:featurenames, :w)})
    fit_kw = Base.structdiff(kw, setup_kw)
    setup = RandomForestSetup{L}(; setup_kw...)
    return SoleRandomForest(setup, args...; fit_kw...)
end