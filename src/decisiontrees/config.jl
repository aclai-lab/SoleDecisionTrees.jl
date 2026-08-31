# ---------------------------------------------------------------------------- #
#                              input preparation                               #
# ---------------------------------------------------------------------------- #
function check_loss(loss::Type{L}, ::Type{T}) where {L<:AbstractLoss,T}
    return  if loss <: Tsallis
        loss === Tsallis ? Tsallis(T(2.5)) : Tsallis{T(first(loss.parameters))}
    elseif loss <: Renyi
        loss === Renyi ? Renyi(T(2.5)) : Renyi{T(first(loss.parameters))}
    elseif loss <: Tweedie
        loss === Tweedie ? Tweedie(T(1.5)) : Tweedie{T(first(loss.parameters))}
    else
        loss
    end
end

# ---------------------------------------------------------------------------- #
#                       decision tree config struct                            #
# ---------------------------------------------------------------------------- #
struct DecisionTreeConfig{
    L<:AbstractLoss,
    R<:Unsigned,
    T<:AbstractFloat
} <: AbstractConfig
    max_depth::R
    min_samples_leaf::R
    min_samples_split::R
    min_purity_increase::T

    function DecisionTreeConfig{L}(;
        max_depth::Int=30,
        # decisiontree.jl defaults
        # min_samples_leaf::Int=M == Classifier ? 1 : 5,
        # min_samples_split::Int=2,
        # min_purity_increase::Float64=0.0,
        # rpart defaults
        min_samples_leaf::Int=5,
        min_samples_split::Int=20,
        min_purity_increase::Float64=0.01,
        internal_resolution::Type=UInt32,
        float_resolution::Type=Float32
    ) where{L<:AbstractLoss}
        @assert 1 ≤ max_depth ≤ 30 "maxdepth must be between 1 and 30."
        loss = check_loss(L, float_resolution)

        new{loss,internal_resolution,float_resolution}(
            max_depth,
            min_samples_leaf,
            min_samples_split,
            min_purity_increase,
        )
    end
end

@inline DecisionTreeConfig(
    ::Type{M},
    ::Type{L}=M == Classifier ? Entropy : Anova;
    kwargs...
) where{M<:AbstractMethod,L<:AbstractLoss} =
    DecisionTreeConfig{L}(; kwargs...)

# ---------------------------------------------------------------------------- #
#                                 Base.show                                    #
# ---------------------------------------------------------------------------- #
@inline Base.show(io::IO, ::DecisionTreeConfig{L,R,T}) where {L,R,T} =
    print(io, "DecisionTreeConfig{$L,$R,$T}(loss=:", L, ")")    

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::DecisionTreeConfig{L,R,T}
) where {L,R,T}
    println(io, "DecisionTreeConfig{$L,$R,$T}")
    println(io, "  loss:              :", L)
    println(io, "  max depth          :", config.max_depth)
    println(io, "  min_samples_leaf   :", config.min_samples_leaf)
    println(io, "  min_samples_split  :", config.min_samples_split)
    println(io, "  min_purity_increase:", config.min_purity_increase)
end
