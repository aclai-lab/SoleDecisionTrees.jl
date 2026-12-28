# ---------------------------------------------------------------------------------------- #
#                                  class weight methods                                    #
# ---------------------------------------------------------------------------------------- #
# How the class weights of a classification fit are computed when the user does not
# pass them (`balance_weights` in the setups). Each rule is a subtype of
# `AbstractWeights`, and the setups store the rule's type, not an instance, so
# `balance_weights` picks the rule by dispatch. With `n` observations, `nclasses`
# classes and `n_c` observations of class `c`:
#
#   rule              weight of class c          computed on
#   ---------------   ------------------------   ---------------------------------------
#   None              1                          -
#   Classes           n / (nclasses * n_c)       the whole training set
#   SubSamples        n / (nclasses * n_c)       each tree's rows (forest), else as Classes
#
# A balanced weight gives every class the same total weight `n / nclasses`, as
# `class_weight="balanced"` in scikit-learn; `SubSamples` is its
# `"balanced_subsample"`. The weights only matter for classification, and an explicit
# `w` passed to the fit takes precedence over the rule (except `SubSamples` in a forest).

"""
    None <: AbstractWeights

Give every class weight 1, so each observation counts once and the classes count with
their raw frequencies. This is the default.

See also [`Classes`](@ref), [`SubSamples`](@ref).
"""
struct None <: AbstractWeights end

"""
    Classes <: AbstractWeights

Balance the classes: class `c` gets weight `n / (nclasses * n_c)`, where `n` is the
number of observations and `n_c` the number of observations of class `c`, so that every
class carries the same total weight `n / nclasses`. A rare class weighs more per
observation, which keeps the splits and the leaf predictions from being dominated by
the majority class. Use it on imbalanced data.

The weights are computed once, on the whole training set. In a random forest every
tree shares them, even though each tree sees a different subsample of the rows; to
rebalance on each tree's rows, use [`SubSamples`](@ref).

See also [`None`](@ref), [`SubSamples`](@ref).
"""
struct Classes <: AbstractWeights end

"""
    SubSamples <: AbstractWeights

Balance the classes, as [`Classes`](@ref), but on the rows each tree is actually grown
on: in a random forest the weights `n / (nclasses * n_c)` are recomputed on every
tree's subsample, so each tree is balanced even when its subsample is not. An explicit
`w` passed to the forest fit is ignored in this case.

For a single decision tree, which is grown on every row, it is the same as `Classes`.

See also [`None`](@ref), [`Classes`](@ref).
"""
struct SubSamples <: AbstractWeights end


@inline balance_weights(
    ::Type{None},
    ::Type{T},
    y::Vector{UInt16}
) where {T<:AbstractFloat} = ones(T, length(unique(y)))
@inline balance_weights(
    ::Type{Classes},
    ::Type{T},
    y::Vector{UInt16}
) where {T<:AbstractFloat} = balance_weights(T, y)
@inline balance_weights(
    ::Type{SubSamples},
    ::Type{T},
    y::Vector{UInt16}
) where {T<:AbstractFloat} = balance_weights(T, y)

# compute class-balancing weights for the encoded labels `y`, which must take
# values in `1:nclasses`: `w[c]` is the weight of class `c`, chosen so that every
# class carries the same total weight `n / nclasses`. `nclasses` counts only the
# classes present in `y`; a class code that does not occur gets weight `Inf`, which
# never enters a sum since no row has that class.
function balance_weights(::Type{T}, y::AbstractVector{UInt16}) where {T<:AbstractFloat}
    counts = zeros(Int, maximum(y))
    @inbounds for i in eachindex(y)
        counts[y[i]] += 1
    end
    nclasses = count(>(0), counts)
    target = T(length(y) / nclasses)

    return [target / k for k in counts]
end
