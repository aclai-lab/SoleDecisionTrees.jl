# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function check_missing(X::AbstractMatrix, y::AbstractVector)
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

function cross_validation(
    cross_val::U,
    nobs::Int,
    rng::AbstractRNG
) where U<:Unsigned
    return cross_val > 1 ?
        Random.shuffle(
            rng, repeat(1:cross_val, outer=cld(nobs, cross_val))[1:nobs]) :
        Int[1]
end

function levels(y::CategoricalArray{T}, U::Type{<:Unsigned}) where T
    cnames = sort!(unique(y))
    dict = Dict{T,U}(v => i for (i, v) in enumerate(cnames))
    return map(t -> dict[t], y), cnames
end

function weights(
    y::Vector{<:Unsigned},
    nclass::Int;
    T::Type{<:Float}=Float32
)
    n = length(y)
    cnts = counts(y, nclass)
    class_w = T.((n / nclass) ./ cnts)


    return if allequal(cnts)
        ones(T, n), class_w
    else
        class_w = T.((n / nclass) ./ cnts)
        w = class_w[y]
        w ./ sum(w), class_w
    end
end

# ---------------------------------------------------------------------------- #
#             decision tree fits: classification and regression                #
# ---------------------------------------------------------------------------- #
function fit(
    config::DecisionTree{Classifier,U},
    X::Matrix{T},
    y::CategoricalArray{S},
    vnames::Vector{Symbol};
    kwargs...
) where {U<:Unsigned,T<:Float,S<:CLabel}
    nobs, nvar = size(X)

    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nvar "X and vnames dimension mismatch."
    check_missing(X, y)

    y_coded, cnames = levels(y, U)
    nclass = length(cnames)
    wt, class_weights = weights(y_coded, nclass)
    cross_val = cross_validation(config.cross_val, nobs, config.rng)

    # num_resp, mstate = classifier_init(nobs, y, parms, wt)

    # ncat credo serva a selezionare le colonne che hanno dati categorici.
    # in teoria, datatreatments dovrebbe già risolverlo
    # qui l'ho hardcodato a zero, verificare con un dataset che ha colonne
    # categoriche
    # ncat, cost = zeros(U, nvar), ones(U, nvar)

    # _fit(
    #     ncat,
    #     config,
    #     cross_val,
    #     # classifier.y_coded,
    #     y_coded,
    #     X,
    #     # classifier.y_weigths,
    #     wt,
    #     cost
    # )
end

function fit(
    config::DecisionTree{Classifier},
    X::AbstractDataFrame,
    y::AbstractVector;
    type::Type{<:Float}=Float32,
    kwargs...
)
    fit(
        config,
        Matrix{type}(X),
        CategoricalArray(y),
        propertynames(X);
        kwargs...
    )
end

function fit(
    config::DecisionTree{Regressor,U},
    X::Matrix{T},
    y::Union{Vector{S},SubArray{S,1}};
    kwargs...
) where {U<:Unsigned,T<:Float,S<:RLabel}
    nobs, nvar = size(X)

    @assert length(y) == nobs "X and y dimension mismatch."
    check_missing(X, y)
end

function fit(
    config::DecisionTree{Regressor},
    X::AbstractDataFrame,
    args...;
    type::Type{<:Float}=Float32,
    kwargs...
)
    fit(
        config,
        Matrix{type}(X),
        args...;
        kwargs...
    )
end