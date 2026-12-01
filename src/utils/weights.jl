# ---------------------------------------------------------------------------------------- #
#                                  class weight methods                                    #
# ---------------------------------------------------------------------------------------- #

struct None <: AbstractWeightsMethod end

struct Classes <: AbstractWeightsMethod end

struct SubSamples <: AbstractWeightsMethod end


@inline balance_weights(
    ::Type{None},
    ::Type{T},
    y::Vector{Int}
) where {T<:AbstractFloat} = ones(T, length(unique(y)))
@inline balance_weights(
    ::Type{Classes},
    ::Type{T},
    y::Vector{Int}
) where {T<:AbstractFloat} = balance_weights(T, y)
@inline balance_weights(
    ::Type{SubSamples},
    ::Type{T},
    y::Vector{Int}
) where {T<:AbstractFloat} = balance_weights(T, y)

# compute class-balancing weights for the encoded labels `y`, which must take
# values in `1:nclasses`: `w[c]` is the weight of class `c`, chosen so that every
# class carries the same total weight `n / nclasses`.
function balance_weights(::Type{T}, y::AbstractVector{Int}) where {T<:AbstractFloat}
    counts = zeros(Int, maximum(y))
    @inbounds for i in eachindex(y)
        counts[y[i]] += 1
    end
    nclasses = count(>(0), counts)
    target = T(length(y) / nclasses)

    return [target / k for k in counts]
end
