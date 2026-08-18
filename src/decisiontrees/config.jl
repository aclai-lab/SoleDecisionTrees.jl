# ---------------------------------------------------------------------------- #
#                  decision tree classifier config struct                      #
# ---------------------------------------------------------------------------- #
mutable struct DecisionTreeClassifier{
    R<:Unsigned,L<:LossFunction
} <: AbstractConfig
    max_depth::UInt16
    min_samples_leaf::UInt16
    min_samples_split::UInt16
    min_purity_increase::Float32
    max_features::UInt16
    rng::AbstractRNG

    function DecisionTreeClassifier(
        ::Type{L}=Entropy;
        max_depth::Int=30,
        min_samples_leaf::Int=1,
        min_samples_split::Int=2,
        min_purity_increase::Float64=0.0,
        max_features::Int=0,
        seed::Int=42,
        resolution::Type=UInt32
    ) where{L<:LossFunction}
        @assert 1 ≤ max_depth ≤ 30 "maxdepth must be between 1 and 30."

        new{resolution,L}(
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
function Base.show(io::IO, ::DecisionTreeClassifier{R,L}) where {R,L}
    print(io, "DecisionTreeClassifier{$M,$R}(
        resolution=:", R,
        "loss=:", L, ")")
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::DecisionTreeClassifier{R,L}
) where {R,L}
    println(io, "DecisionTreeClassifier{$R,$L}")
    println(io, "  resolution         :", R)
    println(io, "  loss:              :", L)
    println(io, "  max depth          :", config.max_depth)
    println(io, "  min_samples_leaf   :", config.min_samples_leaf)
    println(io, "  min_samples_split  :", config.min_samples_split)
    println(io, "  min_purity_increase:", config.min_purity_increase)
    println(io, "  max_features       :", config.max_features)
    print(io,   "  rng                :", typeof(config.rng))
end

# ---------------------------------------------------------------------------- #
#                   decision tree regressor config struct                      #
# ---------------------------------------------------------------------------- #
mutable struct DecisionTreeRegressor{
    R<:Float,L<:LossFunction
} <: AbstractConfig
    max_depth::UInt16
    min_samples_leaf::UInt16
    min_samples_split::UInt16
    min_purity_increase::Float32
    max_features::UInt16
    rng::AbstractRNG

    function DecisionTreeRegressor(
        ::Type{L}=Anova;
        max_depth::Int=30,
        min_samples_leaf::Int=1,
        min_samples_split::Int=2,
        min_purity_increase::Float64=0.0,
        max_features::Int=0,
        seed::Int=42,
        resolution::Type=Float32
    ) where{L<:LossFunction}
        @assert 1 ≤ max_depth ≤ 30 "maxdepth must be between 1 and 30."

        new{resolution,L}(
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
function Base.show(io::IO, ::DecisionTreeRegressor{R,L}) where {R,L}
    print(io, "DecisionTreeRegressor{$M,$R}(
        resolution=:", R,
        "loss=:", L, ")")
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::DecisionTreeRegressor{R,L}
) where {R,L}
    println(io, "DecisionTreeRegressor{$R,$L}")
    println(io, "  resolution         :", R)
    println(io, "  loss:              :", L)
    println(io, "  max depth          :", config.max_depth)
    println(io, "  min_samples_leaf   :", config.min_samples_leaf)
    println(io, "  min_samples_split  :", config.min_samples_split)
    println(io, "  min_purity_increase:", config.min_purity_increase)
    println(io, "  max_features       :", config.max_features)
    print(io,   "  rng                :", typeof(config.rng))
end