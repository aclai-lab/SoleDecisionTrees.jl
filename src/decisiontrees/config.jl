# ---------------------------------------------------------------------------- #
#                       decision tree config struct                            #
# ---------------------------------------------------------------------------- #
mutable struct DecisionTree{
    M<:AbstractMethod,R<:Unsigned,T<:Float,L<:LossFunction
} <: AbstractConfig
    max_depth::R
    min_samples_leaf::R
    min_samples_split::R
    min_purity_increase::T
    max_features::R
    rng::AbstractRNG

    function DecisionTree(
        ::Type{M},
        ::Type{L}=M == Classifier ? Entropy : Anova;
        max_depth::Int=30,
        min_samples_leaf::Int=1,
        min_samples_split::Int=2,
        min_purity_increase::Float64=0.0,
        max_features::Int=0,
        seed::Int=42,
        internal_resolution::Type=UInt32,
        float_resolution::Type=Float32
    ) where{M<:AbstractMethod,L<:LossFunction}
        @assert 1 ≤ max_depth ≤ 30 "maxdepth must be between 1 and 30."

        new{M,internal_resolution,float_resolution,L}(
            max_depth,
            min_samples_leaf,
            min_samples_split,
            min_purity_increase,
            max_features,
            Xoshiro(seed)
        )
    end
end

# ---------------------------------------------------------------------------- #
#                                 Base.show                                    #
# ---------------------------------------------------------------------------- #
function Base.show(io::IO, ::DecisionTree{M,R,T,L}) where {M,R,T,L}
    print(io, "DecisionTree{$M,$R,$T,$L}(
        method=:", M, "loss=:", L, ")")    
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::DecisionTree{M,R,T,L}
) where {M,R,T,L}
    println(io, "DecisionTree{$M,$R,$T,$L}")
    println(io, "  method:            :", M)
    println(io, "  loss:              :", L)
    println(io, "  max depth          :", config.max_depth)
    println(io, "  min_samples_leaf   :", config.min_samples_leaf)
    println(io, "  min_samples_split  :", config.min_samples_split)
    println(io, "  min_purity_increase:", config.min_purity_increase)
    println(io, "  max_features       :", config.max_features)
    print(io,   "  rng                :", typeof(config.rng))
end
