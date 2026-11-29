# ---------------------------------------------------------------------------- #
#                        random forest setup struct                            #
# ---------------------------------------------------------------------------- #
struct RandomForestSetup{L<:AbstractLoss, T<:AbstractFloat} <: AbstractConfig
    treesetup::DecisionTreeSetup{L,T}
    ntrees::Int
    fraction::Real
    seed::Int

    function RandomForestSetup{L}(;
        # decision tree related
        max_depth::Int=30,
        # decisiontree.jl defaults
        # min_samples_leaf::Int=M == Classifier ? 1 : 5,
        # min_samples_split::Int=2,
        # min_purity_increase::Real=0.0,
        # rpart defaults
        min_samples_leaf::Int=5,
        min_samples_split::Int=20,
        min_purity_increase::Real=0.01,
        # random forest related
        ntrees::Int=100,
        fraction::Real=0.7,
        seed::Int=42,
        float_resolution::Type=Float32
    ) where{L<:AbstractLoss}
        @assert 1 ≤ max_depth ≤ 30 "maxdepth must be between 1 and 30."
        @assert 0.0 < fraction ≤ 1.0 "faction must be in the range (0,1]."
        @assert ntrees ≥ 1 "at least 1 tree."
        loss = check_loss(L, float_resolution)

        new{loss,float_resolution}(
            DecisionTreeSetup{loss}(;
                max_depth,
                min_samples_leaf,
                min_samples_split,
                min_purity_increase,
                float_resolution
            ),
            ntrees,
            fraction,
            seed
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
@inline Base.show(io::IO, config::RandomForestSetup{L,T}) where {L,T} =
    print(io, "RandomForestSetup{$L,$T}(loss=", L, ", ntrees=", config.ntrees, ")")

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::RandomForestSetup{L,T}
) where {L,T}
    tree = config.treesetup
    println(io, "RandomForestSetup{$L,$T}")
    println(io, "  loss               : ", L)
    println(io, "  ntrees             : ", config.ntrees)
    println(io, "  fraction           : ", config.fraction)
    println(io, "  seed               : ", config.seed)
    println(io, "  max_depth          : ", tree.max_depth)
    println(io, "  min_samples_leaf   : ", tree.min_samples_leaf)
    println(io, "  min_samples_split  : ", tree.min_samples_split)
    print(io,   "  min_purity_increase: ", tree.min_purity_increase)
end