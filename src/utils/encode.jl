struct Encoded{S<:String,U<:UInt16}
    labels::Vector{S}
    idxs::Vector{U}

    @inline Encoded(labels::Vector{S},idxs:: Vector{U}) where {S,U} =
        new{S,U}(labels, idxs)
end

# Map the values of `y` onto unsigned integer codes of type `R`. `labels` are
# the distinct values of `y`, in order of first appearance or sorted when
# `sorted` is `true`; `codes[i]` is the position of `y[i]` in `labels`, so
# `labels[codes] == y`.
function encode(y::Vector{S}, sorted::Bool=false) where {S<:String}
    labels = sorted ? sort!(unique(y)) : unique(y)
    dict = Dict{S,UInt16}(v => i for (i, v) in enumerate(labels))

    return Encoded(labels, [dict[t] for t in y])
end

@inline encode(y::Vector{S}, args...) where {S<:Symbol} = encode(String.(y), args...)

function decode(y::Vector{S}, idx::Integer) where {S<:String}
    return y[idx]
end

@inline decode(y::Vector{S}, idxs::Vector{I}) where {S<:String,I<:Integer} =
    [y[i] for i in idxs]
