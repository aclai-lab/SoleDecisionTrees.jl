# ---------------------------------------------------------------------------------------- #
#                              random forest setup struct                                  #
# ---------------------------------------------------------------------------------------- #
"""
    RandomForestSetup(Classifier, loss=Entropy; kwargs...)
    RandomForestSetup(Regressor, loss=Anova; kwargs...)
    RandomForestSetup{L}(; kwargs...)

Configuration for growing a random forest. A setup holds no data: build it once, then
pass it to [`SoleRandomForest`](@ref) to fit forests on as many datasets as you want.

Each tree of the forest is grown on its own random rows (a bootstrap sample, see
`bootstrap`) and, at every node, tries its own random subset of the features (see
`max_features`); both draws come from `seed`. The forest-level keywords (`ntrees`, `bootstrap`,
`max_features`, `seed`) are stored in the setup itself. The tree-level keywords are
forwarded to a [`DecisionTreeSetup`](@ref), stored in the `dtsetup` field and shared
by every tree. The type parameters are the loss `L` and the float type `T` (see
`float_resolution`).

# Positional arguments
- `Classifier` or `Regressor`: the task. It decides the default loss and which losses
  are accepted.
- `loss`: the split criterion used by every tree. It must match the task, otherwise an
  `ArgumentError` is thrown.
  - Classification: [`Entropy`](@ref) (default), [`Gini`](@ref), [`DKM`](@ref),
    [`Twoing`](@ref), [`Hellinger`](@ref), [`Tsallis`](@ref), [`Renyi`](@ref).
  - Regression: [`Anova`](@ref) (default), [`FriedmanMSE`](@ref), [`Poisson`](@ref),
    [`Gamma`](@ref), [`Tweedie`](@ref).

  The parametric losses are checked as in [`DecisionTreeSetup`](@ref).

The form `RandomForestSetup{L}(; kwargs...)` takes the loss as a type parameter and
skips the task check.

# Keywords
Forest:
- `ntrees::Int=20`: the number of trees in the forest, at least 1, otherwise an
  `ArgumentError` is thrown. More trees lower the variance of the predictions; fit
  time grows linearly with it. The trees are grown in parallel on Julia threads.
- `bootstrap::Real=0.7`: the size of each tree's bootstrap sample, as a fraction of
  the rows, in `(0, 1]`, otherwise an `ArgumentError` is thrown. For both
  classification and regression each tree draws `floor(bootstrap * n)` rows with
  replacement, so some rows appear more than once and others are left out of the
  tree: those out-of-bag rows are the basis of an out-of-bag (OOB) error estimate.
  With `1.0` every tree sees all the rows, without resampling, so the trees differ only
  through `max_features`.
- `max_features=All`: how many features each node tries. The value is a type,
  not a number, because it is resolved only at fit time, once the number of features
  `p` is known: [`All`](@ref) (`p`), [`Sqrt`](@ref) (`floor(√p)`), [`Log2`](@ref)
  (`floor(log2(p))`), [`Third`](@ref) (`p ÷ 3`), [`Frac(f)`](@ref Frac)
  (`floor(f * p)`), [`NFeats(k)`](@ref NFeats) (`k`, with `1 ≤ k ≤ p`).
  Every node draws its features at random, without replacement, from all `p` (a new
  draw at each split, as in Breiman's random forest, not one random subspace per
  tree), and every tree draws them from its own generator. Choosing fewer
  than `p` features decorrelates the trees, which is what makes a random forest work:
  `Sqrt` is Breiman's usual choice for classification and `Third` the one of R's
  `randomForest` for regression.
- `seed::Int=42`: the seed the generator of every tree is derived from; it draws
  the tree's rows and the features tried at its nodes. Every fit starts from `seed`, so fitting the same setup on the
  same data always gives the same forest. Change `seed` to get a different draw.

Trees (forwarded to [`DecisionTreeSetup`](@ref)):
- `max_depth::Int=30`: the maximum depth of each tree, between 1 and 30, otherwise an
  `ArgumentError` is thrown. The root is at depth 0.
- `balance_weights=SubSamples`: classification only, ignored for regression. How the
  class weights are computed when they are not passed explicitly to the fit:
  - `None`: every class has weight 1 (raw frequencies).
  - `Classes`: balanced weights computed once on the whole `y`, so that every class
    carries the same total weight, and shared by every tree.
  - `SubSamples`: balanced weights recomputed on each tree's subsample of `y`, so each
    tree is balanced on the rows it actually sees.
- `min_samples_leaf::Int=1`: the minimum number of observations in each child of a
  split. The default is lower than for a single tree (5): in a forest, deep and noisy
  trees are fine, since averaging removes their variance. `1` is Breiman's default.
- `min_samples_split::Int=10`: the minimum number of observations a node needs to be
  split. Lower than for a single tree (20), for the same reason.
- `min_purity_increase::Real=0.01`: the minimum decrease in impurity, per unit of
  weight in the node, that the best split must achieve to be kept. See
  [`DecisionTreeSetup`](@ref) for how it is measured for each loss.
- `float_resolution::Type=Float32`: the float type `T` used for the data, the weights,
  the thresholds and the predictions of every tree.

# Examples
```julia
setup = RandomForestSetup(Classifier)                       # Entropy, 20 trees
setup = RandomForestSetup(Classifier, Gini; ntrees=200, max_features=Sqrt,
                          balance_weights=Classes)
setup = RandomForestSetup(Regressor; ntrees=100, max_features=Third,
                          bootstrap=1.0, min_samples_leaf=5)

forest = SoleRandomForest(setup, X, y)
```

See also [`SoleRandomForest`](@ref), [`DecisionTreeSetup`](@ref).
"""
struct RandomForestSetup{L<:AbstractLoss,T<:AbstractFloat} <: AbstractConfig
    dtsetup::DecisionTreeSetup{L,T}
    ntrees::Int
    bootstrap::T
    oob_score::Bool
    voting::Type{<:AbstractVoting}

    function RandomForestSetup{L}(;
        # decision tree related
        max_depth::Int=30,
        min_samples_leaf::Int=1, # default (Breiman, R) it was 5
        min_samples_split::Int=10, # from experiments, it was 20
        min_purity_increase::Real=0.01,
        # random forest related
        ntrees::Int=20,
        bootstrap::Real=0.7,
        max_features::Type{F}=All,
        balance_weights::Type{B}=SubSamples,
        oob_score::Bool=false,
        voting::Type{<:AbstractVoting}=Hard,
        seed::Int=42,
        float_resolution::Type=Float32
    ) where{L<:AbstractLoss,F<:AbstractFeatsMethod,B<:AbstractWeights}
        1 ≤ max_depth ≤ 30 || throw(ArgumentError("maxdepth must be between 1 and 30."))
        0.0 < bootstrap ≤ 1.0  || throw(
            ArgumentError("faction must be in the range (0,1]."))
        ntrees ≥ 1 || throw(ArgumentError("at least 1 tree."))
        loss = check_loss(L, float_resolution)

        new{loss,float_resolution}(
            DecisionTreeSetup{loss}(;
                max_depth,
                min_samples_leaf,
                min_samples_split,
                min_purity_increase,
                max_features,
                balance_weights,
                seed,
                float_resolution
            ),
            ntrees,
            bootstrap,
            oob_score,
            voting
        )
    end
end

function RandomForestSetup(
    ::Type{M},
    ::Type{L}=M === Classifier ? Entropy : Anova;
    kwargs...
) where{M<:AbstractMethod,L<:AbstractLoss}
    check_task(M, L)
    return RandomForestSetup{L}(; kwargs...)
end

# ---------------------------------------------------------------------------- #
#                                 Base.show                                    #
# ---------------------------------------------------------------------------- #
@inline Base.show(io::IO, setup::RandomForestSetup{L,T}) where {L,T} =
    print(io, "RandomForestSetup{$L,$T}(loss=", L, ", ntrees=", setup.ntrees, ")")

function Base.show(
    io::IO,
    ::MIME"text/plain",
    setup::RandomForestSetup{L,T}
) where {L,T}
    tree = setup.dtsetup
    println(io, "RandomForestSetup{$L,$T}")
    println(io, "  loss                : ", L)
    println(io, "  ntrees              : ", setup.ntrees)
    println(io, "  bootstrap           : ", setup.bootstrap)
    println(io, "  max_depth           : ", tree.max_depth)
    println(io, "  min_samples_leaf    : ", tree.min_samples_leaf)
    println(io, "  min_samples_split   : ", tree.min_samples_split)
    println(io, "  min_purity_increase : ", tree.min_purity_increase)
    println(io, "  max_features        : ", tree.max_features)
    println(io, "  balance_weights     : ", tree.balance_weights)
    println(io, "  out of bag          : ", setup.oob_score)
    println(io, "  voting              : ", setup.voting)
    println(io, "  seed                : ", tree.seed)
end