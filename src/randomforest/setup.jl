# ---------------------------------------------------------------------------- #
#                        random forest setup struct                            #
# ---------------------------------------------------------------------------- #
struct RandomForestSetup{L<:AbstractLoss, T<:AbstractFloat} <: AbstractConfig
    dtsetup::DecisionTreeSetup{L,T}
    ntrees::Int
    frac_samples::Real

    function RandomForestSetup{L}(;
        # decision tree related
        max_depth::Int=30,
        max_features::Type{F}=AllFeats,
        min_samples_leaf::Int=1, # default (Breiman, R) it was 5
        min_samples_split::Int=10, # from experiments, it was 20
        min_purity_increase::Real=0.01,
        balance_weights::Bool=true,
        # random forest related
        ntrees::Int=20,
        frac_samples::Real=0.7,
        rng::AbstractRNG=Xoshiro(42),
        float_resolution::Type=Float32
    ) where{L<:AbstractLoss,F<:AbstractFeatsMethod}
        1 ≤ max_depth ≤ 30 || throw(ArgumentError("maxdepth must be between 1 and 30."))
        0.0 < frac_samples ≤ 1.0  || throw(ArgumentError("faction must be in " *
            "the range (0,1]."))
        ntrees ≥ 1 || throw(ArgumentError("at least 1 tree."))
        loss = check_loss(L, float_resolution)

        new{loss,float_resolution}(
            DecisionTreeSetup{loss}(;
                max_depth,
                max_features,
                min_samples_leaf,
                min_samples_split,
                min_purity_increase,
                balance_weights,
                rng,
                float_resolution
            ),
            ntrees,
            frac_samples,
            balance_weights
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
    tree = config.dtsetup
    println(io, "RandomForestSetup{$L,$T}")
    println(io, "  loss               :", L)
    println(io, "  ntrees             :", config.ntrees)
    println(io, "  frac_samples       :", config.frac_samples)
    println(io, "  max_features       :", config.max_features)
    println(io, "  max_depth          :", tree.max_depth)
    println(io, "  min_samples_leaf   :", tree.min_samples_leaf)
    println(io, "  min_samples_split  :", tree.min_samples_split)
    println(io, "  min_purity_increase:", tree.min_purity_increase)
    println(io, "  balance_weights    :", tree.balance_weights)
    println(io, "  rng                :", typeof(config.rng))
end