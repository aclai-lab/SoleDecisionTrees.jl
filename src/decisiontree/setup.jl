# ---------------------------------------------------------------------------------------- #
#                             decision tree config struct                                  #
# ---------------------------------------------------------------------------------------- #
struct DecisionTreeSetup{L<:AbstractLoss,T<:AbstractFloat} <: AbstractConfig
    max_depth::Int
    max_features::Type{<:AbstractFeatsMethod}
    balance_weights::Type{<:AbstractWeightsMethod}
    min_samples_leaf::Int
    min_samples_split::Int
    min_purity_increase::T
    rng::AbstractRNG

    function DecisionTreeSetup{L}(;
        max_depth::Int=30,
        max_features::Type{F}=AllFeats,
        balance_weights::Type{B}=None,
        min_samples_leaf::Int=5,
        min_samples_split::Int=20,
        min_purity_increase::Real=0.01,
        rng::AbstractRNG=Xoshiro(42),
        float_resolution::Type=Float32
    ) where{L<:AbstractLoss,F<:AbstractFeatsMethod,B<:AbstractWeightsMethod}
        1 ≤ max_depth ≤ 30 || throw(ArgumentError("maxdepth must be between 1 and 30."))
        loss = check_loss(L, float_resolution)

        new{loss,float_resolution}(
            max_depth,
            max_features,
            balance_weights,
            min_samples_leaf,
            min_samples_split,
            min_purity_increase,
            rng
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

@inline floattype(::DecisionTreeSetup{L,T}) where {L,T} = T

# ---------------------------------------------------------------------------------------- #
#                                       Base.show                                          #
# ---------------------------------------------------------------------------------------- #
@inline Base.show(io::IO, ::DecisionTreeSetup{L,T}) where {L,T} =
    print(io, "DecisionTreeSetup{$L,$T}(loss=:", L, ")")    

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::DecisionTreeSetup{L,T}
) where {L,T}
    println(io, "DecisionTreeSetup{$L,$T}")
    println(io, "  loss:              :", L)
    println(io, "  max_features       :", config.max_features)
    println(io, "  balance_weights    :", config.balance_weights)
    println(io, "  max depth          :", config.max_depth)
    println(io, "  min_samples_leaf   :", config.min_samples_leaf)
    println(io, "  min_samples_split  :", config.min_samples_split)
    println(io, "  min_purity_increase:", config.min_purity_increase)
    println(io, "  rng                :", typeof(config.rng))
end
