# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

const AvailLossClassifier = [:entropy, :gini]

# ---------------------------------------------------------------------------- #
#                  decision tree classifier config struct                      #
# ---------------------------------------------------------------------------- #
struct DecisionTree{M<:AbstractMethod,U<:Unsigned} <: AbstractConfig
    loss::Symbol
    maxdepth::U
    minsplit::U
    minnodes::U
    maxnodes::UInt32
    maxcompete::U
    complexity::Float32
    cross_val::U
    rng::AbstractRNG

    function DecisionTree(
        ::Type{M},
        loss::Symbol;
        maxdepth::Int=30,
        minsplit::Int=20,
        maxcompete::Int=4,
        complexity::Float64=0.01,
        cross_val::Int=10,
        uint_type::Type{<:Unsigned}=UInt16,
        seed::Int=42
    ) where {M<:AbstractMethod}
        @assert 1 ≤ maxdepth ≤ 30 "maxdepth must be between 1 and 30."
        @assert maxcompete ≥ 0 "maxcompete must be > 0."
        @assert cross_val ≥ 0 "cross_val must be > 0."

        new{M, uint_type}(
            loss,
            maxdepth,
            minsplit,
            round(Int, minsplit / 3),
            2^maxdepth - 1,
            max(maxcompete + 1, 1),
            complexity,
            cross_val,
            Xoshiro(seed))
    end
end

function DecisionTreeClassifier(;
    loss::Symbol=:gini,
    kwargs...
)
    @assert loss ∈ AvailLossClassifier
        "loss must be one of $(AvailLossClassifier)."

    DecisionTree(Classifier, loss; kwargs...)
end

DecisionTreeRegressor(; kwargs...) = DecisionTree(Regressor, :anova; kwargs...)

# ---------------------------------------------------------------------------- #
#                                 Base.show                                    #
# ---------------------------------------------------------------------------- #
function Base.show(io::IO, config::DecisionTree{M,U}) where {M,U}
    print(io, "DecisionTree{$M,$U}(
        loss=:", config.loss,
        ", maxdepth=", config.maxdepth,
        ", minsplit=", config.minsplit,
        ", complexity=", config.complexity, ")")
end

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::DecisionTree{M,U}
) where {M,U}
    println(io, "DecisionTree{$M,$U}")
    println(io, "  loss:          :", config.loss)
    println(io, "  maxdepth:      ", config.maxdepth)
    println(io, "  minsplit:      ", config.minsplit)
    println(io, "  maxcompete:    ", config.maxcompete)
    println(io, "  complexity:    ", config.complexity)
    println(io, "  cross_val:     ", config.cross_val)
    print(io,   "  rng:           ", typeof(config.rng))
end