
struct Hard <: AbstractVoting end
struct Soft <: AbstractVoting end

@inline balance_weights(
    ::Type{Hard},
    ::Type{T},
    y::Vector{Int}
) where {T<:AbstractFloat} = ones(T, length(unique(y)))
@inline balance_weights(
    ::Type{Soft},
    ::Type{T},
    y::Vector{Int}
) where {T<:AbstractFloat} = balance_weights(T, y)
