# ---------------------------------------------------------------------------- #
#                            decision tree config                              #
# ---------------------------------------------------------------------------- #
"""
    DecisionTreeClassifier

Configuration object for fitting a classification decision tree.

This struct stores the training hyperparameters used during tree construction
and keeps a seeded RNG so that repeated fits with the same configuration are
reproducible.

# Fields
- `loss_function`: impurity criterion used to evaluate candidate splits.
- `max_depth`: maximum allowed depth for the tree.
- `min_samples_leaf`: minimum number of samples required in each leaf.
- `min_samples_split`: minimum number of samples needed to consider a split.
- `min_purity_increase`: minimum impurity gain required to accept a split.
- `n_subfeatures`: number of random features sampled at each split.
- `balanced_weights`: whether sample weights should be balanced by class.
- `rng`: random number generator used during training.
"""
mutable struct DecisionTreeClassifier{L<:LossFunction} <: AbstractConfig
    max_depth::UInt16
    min_samples_leaf::UInt16
    min_samples_split::UInt16
    min_purity_increase::Float32
    n_subfeatures::UInt16
    balanced_weights::Bool
    rng::AbstractRNG

    function DecisionTreeClassifier(;
        loss_function::LossFunction=Entropy(),
        max_depth::Int=0,
        min_samples_leaf::Int=1,
        min_samples_split::Int=2,
        min_purity_increase::Float64=0.0,
        n_subfeatures::Int=0,
        balanced_weights::Bool=false,
        seed::Int=42
    )
        max_depth == 0 && (max_depth = typemax(UInt16))

        new{typeof(loss_function)}(
            max_depth,
            min_samples_leaf,
            min_samples_split,
            min_purity_increase,
            n_subfeatures,
            balanced_weights,
            Xoshiro(seed)
        )
    end
end

# ---------------------------------------------------------------------------- #
# getters
"""
    get_loss_function(config::DecisionTreeClassifier)

Return the impurity criterion used by `config`.
"""
get_loss_function(::DecisionTreeClassifier{L}) where {L<:LossFunction} = L

"""
    get_max_depth(config::DecisionTreeClassifier)

Return the maximum allowed depth of the tree.
"""
get_max_depth(c::DecisionTreeClassifier) = c.max_depth

"""
    get_min_samples_leaf(config::DecisionTreeClassifier)

Return the minimum number of samples required in a leaf.
"""
get_min_samples_leaf(c::DecisionTreeClassifier) = c.min_samples_leaf

"""
    get_min_samples_split(config::DecisionTreeClassifier)

Return the minimum number of samples required to consider a split.
"""
get_min_samples_split(c::DecisionTreeClassifier) = c.min_samples_split

"""
    get_min_purity_increase(config::DecisionTreeClassifier)

Return the minimum impurity gain required to accept a split.
"""
get_min_purity_increase(c::DecisionTreeClassifier) = c.min_purity_increase

"""
    get_n_subfeatures(config::DecisionTreeClassifier)

Return the number of random features sampled at each split.
"""
get_n_subfeatures(c::DecisionTreeClassifier) = c.n_subfeatures

"""
    get_balanced_weights(config::DecisionTreeClassifier)

Return whether sample weights are balanced by class.
"""
get_balanced_weights(c::DecisionTreeClassifier) = c.balanced_weights

"""
    get_rng(config::DecisionTreeClassifier)

Return the random number generator stored in `config`.
"""
get_rng(c::DecisionTreeClassifier) = c.rng

# ---------------------------------------------------------------------------- #
# Base.show
display_max_depth(d::UInt16) = d == typemax(UInt16) ? "Max" : Int(d)
display_n_subfeatures(n::UInt16) = n == 0 ? "all" : Int(n)

function Base.show(io::IO, config::DecisionTreeClassifier{L}) where L
    print(
        io,
        "DecisionTreeClassifier:\n",
        "  loss_function=", L, "\n",
        "  max_depth=", display_max_depth(config.max_depth), "\n",
        "  min_samples_leaf=", Int(config.min_samples_leaf), "\n",
        "  min_samples_split=", Int(config.min_samples_split), "\n",
        "  min_purity_increase=", Int(config.min_purity_increase), "\n",
        "  n_subfeatures=", display_n_subfeatures(config.n_subfeatures), "\n",
        "  balanced_weights=", config.balanced_weights, "\n",
        "  rng=", typeof(config.rng)
    )
end