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

function levels(y::CategoricalArray{T}, U::Type{<:Unsigned}) where T
    cnames = sort!(unique(y))
    dict = Dict{T,U}(v => i for (i, v) in enumerate(cnames))
    return map(t -> dict[t], y), cnames
end

function weights(
    y::Vector{U},
    nclass::U;
    T::Type{<:Float}=Float32
) where U
    n = length(y)
    cnts = counts(y, nclass)
    prior = T.(cnts ./ n)

    return if allequal(cnts)
        ones(T, n), prior
    else
        class_w = T.((n / nclass) ./ cnts)
        w = class_w[y]
        w ./ sum(w), prior
    end
end

# ---------------------------------------------------------------------------- #
#                         decision tree internal fit                           #
# ---------------------------------------------------------------------------- #
function _fit(
    config::DecisionTree{M,U},
    X::Matrix{T},
    y::Union{Vector{S},SubArray{S,1}},
    wt::Vector{Float32},
    vnames::Vector{Symbol}
) where {T<:Float,S<:Label,M<:AbstractMethod,U<:Unsigned}
    minnodes = round(Int, config.minsplit / 3)
    maxnodes = 2^maxdepth - 1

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
    config.nobs, config.nvar = size(X)

    @assert length(y) == config.nobs "X and y dimension mismatch."
    @assert length(vnames) == config.nvar "X and vnames dimension mismatch."
    check_missing(X, y)

    y_coded, cnames = levels(y, U)
    config.nclass = length(cnames)
    wt, config.prior = weights(y_coded, config.nclass)

    config = DecisionTreeClassifier()
    config.nclass = length(cnames)
    wt, config.prior = weights(y_coded, config.nclass)

    return _fit(config, X, y_coded, wt, vnames)
end

function fit(
    config::DecisionTree{Regressor,U},
    X::Matrix{T},
    y::Union{Vector{S},SubArray{S,1}};
    kwargs...
) where {U<:Unsigned,T<:Float,S<:RLabel}
    config.nobs, config.nvar = size(X)

    @assert length(y) == config.nobs "X and y dimension mismatch."
    check_missing(X, y)

    return _fit(config, X, y, ones(T, config.nobs)
)
end

function fit(
    config::DecisionTree{M,U},
    X::AbstractDataFrame,
    y::AbstractVector;
    type::Type{<:Float}=Float32,
    kwargs...
) where {M<:AbstractMethod,U<:Unsigned}
    fit(
        config,
        Matrix{type}(X),
        CategoricalArray(y),
        propertynames(X);
        kwargs...
    )
end