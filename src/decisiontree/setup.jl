# ---------------------------------------------------------------------------------------- #
#                              decision tree setup struct                                  #
# ---------------------------------------------------------------------------------------- #
"""
    DecisionTreeSetup(Classifier, loss=Entropy; kwargs...)
    DecisionTreeSetup(Regressor, loss=Anova; kwargs...)
    DecisionTreeSetup{L}(; kwargs...)

Configuration for growing a single decision tree. A setup holds no data: build it once,
then pass it to [`SoleDecisionTree`](@ref) to fit trees on as many datasets as you want,
e.g. for every fold of a cross-validation.

By default every node tries every feature (every column of `X`). With a smaller
`max_features`, each node tries a random subset of them, drawn from `seed`. Either
way, fitting the same setup on the same data always gives the same tree.

The type parameters are the loss `L` and the float type `T` (see `float_resolution`)
used for the data and the fitted tree.

# Positional arguments
- `Classifier` or `Regressor`: the task. It decides the default loss and which losses
  are accepted.
- `loss`: the split criterion. It must match the task, otherwise an `ArgumentError` is
  thrown.
  - Classification: [`Entropy`](@ref) (default), [`Gini`](@ref), [`DKM`](@ref),
    [`Twoing`](@ref), [`Hellinger`](@ref), [`Tsallis`](@ref), [`Renyi`](@ref).
  - Regression: [`Anova`](@ref) (default), [`FriedmanMSE`](@ref), [`Poisson`](@ref),
    [`Gamma`](@ref), [`Tweedie`](@ref).

  The parametric losses can be given with or without their parameter: `Tsallis` and
  `Renyi` default to order `2.5`, `Tweedie` to power `1.5`. The parameter is checked
  and converted to `T` here, and an invalid one throws an `ArgumentError`: the
  `Tsallis` order must be positive, the `Renyi` order non-negative, and the `Tweedie`
  power `0` or at least `1`. `Tweedie(0)`, `Tweedie(1)` and `Tweedie(2)` are replaced
  by `Anova`, `Poisson` and `Gamma`.

The form `DecisionTreeSetup{L}(; kwargs...)` takes the loss as a type parameter and
skips the task check.

# Keywords
- `max_depth::Int=30`: the maximum depth of the tree, between 1 and 30, otherwise an
  `ArgumentError` is thrown. The root is at depth 0, so this is the maximum number of
  splits on any path from the root to a leaf. A node at depth `max_depth` becomes a
  leaf.
- `balance_weights=None`: classification only, ignored for regression. How the class
  weights are computed when they are not passed explicitly to the fit:
  - [`None`](@ref): every class has weight 1, so classes count with their raw
    frequencies.
  - [`Classes`](@ref): each class `c` gets weight `n / (nclasses * n_c)`, so that every
    class carries the same total weight `n / nclasses`. Use it on imbalanced data.
  - [`SubSamples`](@ref): the same as `Classes` for a single tree. It only differs in
    a random forest, where the weights are recomputed on each tree's subsample.

  The weights enter the impurity and the leaf predictions. They do not affect
  `min_samples_leaf` and `min_samples_split`, which count observations.
- `min_samples_leaf::Int=5`: the minimum number of observations in each child of a
  split. Candidate thresholds that would leave fewer observations on either side are
  skipped, and a node with fewer than `2 * min_samples_leaf` observations becomes a
  leaf. Higher values give smoother, smaller trees.
- `min_samples_split::Int=20`: the minimum number of observations a node needs to be
  split. A node with fewer observations becomes a leaf.
- `min_purity_increase::Real=0.01`: the minimum decrease in impurity, per unit of
  weight in the node, that the best split must achieve to be kept. If the best split
  gains less, the node becomes a leaf.
  - Classification: the decrease is `(n_t * I(t) - n_l * I(l) - n_r * I(r)) / n_t`,
    where `I` is the impurity of the loss and `n` the total class weight of a node.
    For [`Twoing`](@ref) and [`Hellinger`](@ref), whose scores are not impurities,
    the decrease is measured with the Gini impurity.
  - Regression: the decrease in the loss's risk (squared error, deviance, ...) divided
    by the number of observations in the node, in the units of that risk. For
    [`Anova`](@ref) it is a decrease in variance, so it depends on the scale of the
    target.

  The value is stored as `T`. Set it to `0` to split as long as any split is allowed.

  Independently of these keywords, a node also becomes a leaf when it is pure
  (classification) or when its targets are constant (regression).
- `max_features=AllFeats`: how many features each node tries. The value is a type, not a
  number, because it is resolved only at fit time, once the number of features `p` is
  known: [`AllFeats`](@ref) (`p`), [`Sqrt`](@ref) (`floor(√p)`), [`Log2`](@ref)
  (`floor(log2(p))`), [`Third`](@ref) (`p ÷ 3`), [`Frac(f)`](@ref Frac)
  (`floor(f * p)`), [`NFeats(k)`](@ref NFeats) (`k`), always clamped to `1:p`. The
  features are drawn at random at every node, without replacement. If none of them
  gives a valid split, the node keeps drawing from the rest before becoming a leaf.
  Subsampling is mostly useful in a random forest (see [`RandomForestSetup`](@ref)).
- `seed::Int=42`: the seed of the features drawn at each node. With `AllFeats` it only
  decides the order in which the features are tried, which matters only when two
  features tie for the best split (the first one found is kept).
- `float_resolution::Type=Float32`: the float type `T` used for the data, the weights,
  the thresholds and the predictions of the fitted tree. Use `Float64` for more
  precision at the cost of memory and speed.

# Examples
```julia
setup = DecisionTreeSetup(Classifier) # Entropy, all defaults
setup = DecisionTreeSetup(Classifier, Gini; max_depth=10, balance_weights=Classes)
setup = DecisionTreeSetup(Classifier, Tsallis(1.5))
setup = DecisionTreeSetup(
    Regressor, Poisson;
    min_samples_leaf=10,
    float_resolution=Float64
)

tree = SoleDecisionTree(setup, X, y)
```

See also [`SoleDecisionTree`](@ref), [`RandomForestSetup`](@ref).
"""
struct DecisionTreeSetup{L<:AbstractLoss,T<:AbstractFloat} <: AbstractConfig
    max_depth::Int
    min_samples_leaf::Int
    min_samples_split::Int
    min_purity_increase::T
    max_features::Type{<:AbstractFeatsMethod}
    balance_weights::Type{<:AbstractWeights}
    seed::Int

    function DecisionTreeSetup{L}(;
        max_depth::Int=30,
        min_samples_leaf::Int=5,
        min_samples_split::Int=20,
        min_purity_increase::Real=0.01,
        max_features::Type{F}=AllFeats,
        balance_weights::Type{B}=None,
        seed::Int=42,
        float_resolution::Type=Float32
    ) where{L<:AbstractLoss,F<:AbstractFeatsMethod,B<:AbstractWeights}
        1 ≤ max_depth ≤ 30 || throw(ArgumentError("maxdepth must be between 1 and 30."))
        loss = check_loss(L, float_resolution)

        new{loss,float_resolution}(
            max_depth,
            min_samples_leaf,
            min_samples_split,
            min_purity_increase,
            max_features,
            balance_weights,
            seed
        )
    end
end

function DecisionTreeSetup(
    ::Type{M},
    ::Type{L}=M === Classifier ? Entropy : Anova;
    kwargs...
) where{M<:AbstractMethod,L<:AbstractLoss}
    check_task(M, L)
    return DecisionTreeSetup{L}(; kwargs...)
end

# ---------------------------------------------------------------------------------------- #
#                                       Base.show                                          #
# ---------------------------------------------------------------------------------------- #
@inline Base.show(io::IO, ::DecisionTreeSetup{L,T}) where {L,T} =
    print(io, "DecisionTreeSetup{$L,$T}(loss=:", L, ")")    

function Base.show(
    io::IO,
    ::MIME"text/plain",
    setup::DecisionTreeSetup{L,T}
) where {L,T}
    println(io, "DecisionTreeSetup{$L,$T}")
    println(io, "  loss:               : ", L)
    println(io, "  max depth           : ", setup.max_depth)
    println(io, "  min_samples_leaf    : ", setup.min_samples_leaf)
    println(io, "  min_samples_split   : ", setup.min_samples_split)
    println(io, "  min_purity_increase : ", setup.min_purity_increase)
    println(io, "  max_features        : ", setup.max_features)
    println(io, "  balance_weights     : ", setup.balance_weights)
    println(io, "  seed                : ", setup.seed)
end
