# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function assign(
    ::Type{R},
    y::CategoricalArray{S}
) where {R,S}
    classnames = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classnames))
    return classnames, map(t -> dict[t], y)
end

function balance_weights(
    ::Matrix{T},
    y::Vector{Unsigned}
) where T<:Float
    counts = countmap(y)
    allequal(values(counts)) && return ones(T, length(y))

    n = length(y)
    n_classes = length(counts)
    target = T(n / n_classes)
    weights_map = Dict{S,T}(c => target / k for (c, k) in counts)
    
    return T[weights_map[c] for c in y]
end

function check_data(
    ::Type{T},
    X::AbstractArray,
    y::AbstractVector{S},
    vnames::Vector
) where {T,S}
    X isa Matrix{T} || (X = Matrix{T}(X))
    nobs, nfeats = size(X)
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    return X, nobs, nfeats
end

function check_missing(
    X::Matrix{T},
    y::AbstractVector{S}
) where {T,S}
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

# ---------------------------------------------------------------------------- #
#                         tree data for decision trees                         #
# ---------------------------------------------------------------------------- #
struct TreeData{M,R,T,Y}
    X::Matrix{T}
    y::Vector{Y}
    nobs::R
    nfeats::R
    vnames::Vector{String}
    w::Vector{T}
    classnames::Vector{String}

    function TreeData(
        ::DecisionTree{M,R,T},
        X::AbstractArray,
        y::AbstractVector;
        w::AbstractVector=balance_weights(X, y),
        vnames::Vector{String}=["V$i" for i in axes(X,2)]
    ) where {M<:Classifier,R,T}
        X, nobs, nfeats = check_data(T, X, y, vnames)
        classnames, y_coded = assign(R, y)
        new{M,R,T,R}(X, y_coded, R(nobs), R(nfeats), vnames, w, classnames)
    end

    function TreeData(
        ::DecisionTree{M,R,T},
        X::AbstractArray,
        y::AbstractVector;
        vnames::Vector{String}=["V$i" for i in axes(X,2)]
    ) where {M<:Regressor,R,T}
        X, nobs, nfeats = check_data(T, X, y, vnames)
        new{M,R,T,T}(X, y, R(nobs), R(nfeats), vnames)
    end

    function TreeData(
        config::DecisionTree{M,R,T},
        Xdf::AbstractDataFrame,
        y;
        kwargs...
    ) where {M,R,T}
        TreeData(config, Matrix{T}(Xdf), y; vnames=names(Xdf), kwargs...)
    end
end
