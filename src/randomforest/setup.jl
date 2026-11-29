# ---------------------------------------------------------------------------- #
#                        random forest setup struct                            #
# ---------------------------------------------------------------------------- #
struct RandomForestSetup{L<:AbstractLoss, T<:AbstractFloat} <: AbstractConfig
    max_depth::Int
    min_samples_leaf::Int
    min_samples_split::Int
    min_purity_increase::T

    function RandomForestSetup{L}(;
        max_depth::Int=30,
        # decisiontree.jl defaults
        # min_samples_leaf::Int=M == Classifier ? 1 : 5,
        # min_samples_split::Int=2,
        # min_purity_increase::Real=0.0,
        # rpart defaults
        min_samples_leaf::Int=5,
        min_samples_split::Int=20,
        min_purity_increase::Real=0.01,

        ntrees::Int=100,
        sampling::Sampling=Subsample(),
        fraction::Real=0.7,
        subfeatures::Union{Nothing,Real}=nothing,
        oob::Bool=true,
        balanced::Bool=true,
        seed::Int,

        check::Bool=true,

        float_resolution::Type=Float32
    ) where{L<:AbstractLoss}
        @assert 1 ≤ max_depth ≤ 30 "maxdepth must be between 1 and 30."
        loss = check_loss(L, float_resolution)

        new{loss,float_resolution}(
            max_depth,
            min_samples_leaf,
            min_samples_split,
            min_purity_increase,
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
@inline Base.show(io::IO, ::RandomForestSetup{L,R,T}) where {L,R,T} =
    print(io, "RandomForestSetup{$L,$R,$T}(loss=:", L, ")")    

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::RandomForestSetup{L,R,T}
) where {L,R,T}
    println(io, "RandomForestSetup{$L,$R,$T}")
    println(io, "  loss:              :", L)
    println(io, "  max depth          :", config.max_depth)
    println(io, "  min_samples_leaf   :", config.min_samples_leaf)
    println(io, "  min_samples_split  :", config.min_samples_split)
    println(io, "  min_purity_increase:", config.min_purity_increase)
end