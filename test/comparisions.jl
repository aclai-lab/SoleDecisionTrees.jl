using RDatasets
using CategoricalArrays
using DataFrames

df = dataset("ISLR", "Caravan")
y = String.(df.Purchase)
y = CategoricalArray(df.Purchase)
Xdf = select(df, Not(:Purchase))
X = Matrix(Xdf)
vnames = String.(names(Xdf))

function assign1(::Type{R}, y::AbstractVector{S}) where {R,S}
    classlabels = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classlabels))
    return string.(classlabels), [dict[t] for t in y]
end

function assign2(
    ::Type{R},
    y::AbstractVector{S}
) where {R,S}
    classlabels = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classlabels))
    return string.(classlabels), map(t -> dict[t], y)
end

classlabels, y_coded = assign1(UInt32, y)
# 80.039 μs (18 allocations: 23.77 KiB)

function balance_weights1(
    ::Type{T},
    y::Vector{R}
) where {T<:AbstractFloat,R}
    nclasses = R(length(unique(y)))
    counts = zeros(R, nclasses)
    @inbounds for c in y
        counts[c] += 1
    end
    allequal(counts) && return ones(T, length(y))

    target = T(length(y) / nclasses)
    scale = T[c == 0 ? zero(T) : target / c for c in counts]
    return T[@inbounds scale[c] for c in y]
end

function balance_weights2(
    ::Type{T},
    y::Vector{R}
) where {T<:AbstractFloat,R}
    counts = countmap(y)
    allequal(values(counts)) && return ones(T, length(y))

    n = length(y)
    n_classes = length(counts)
    target = T(n / n_classes)
    weights_map = Dict{R,T}(c => target / k for (c, k) in counts)
    
    return T[weights_map[c] for c in y]
end

function balance_weights3(
    ::Type{T},
    y::Vector{R}
) where {T<:AbstractFloat,R}
    counts = countmap(y)
    nclasses = length(counts)
    n = length(y)
    target = T(n / nclasses)

    return [target / k for (_, k) in counts]
end

using StatsBase: countmap
X32 = Float32.(X)
R = UInt32
@btime balance_weights1(Float32, $y_coded);
# 25.647 μs (11 allocations: 23.21 KiB)
@btime balance_weights2(Float32, $y_coded);
# 20.436 μs (15 allocations: 46.38 KiB)
@btime balance_weights3(Float32, $y_coded);
# 10.420 μs (10 allocations: 23.30 KiB)

balance_weights3(Float32, y_coded)

@code_warntype balance_weights1(Float32, y_coded, R(2))
@code_warntype balance_weights2(X32, y_coded)
@code_warntype balance_weights3(X32, y_coded)

function check_missing1(
    X::Matrix{T},
    y::AbstractVector
) where {T<:AbstractFloat}
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

function check_data1(
    X::Matrix{T},
    y::AbstractVector,
    vnames::Vector{String}
) where {T<:AbstractFloat}
    nobs, nfeats = size(X)
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing1(X, y)

    return nobs, nfeats
end

function check_missing2(
    X::Matrix{T},
    y::Vector{<:Union{R,T}}
) where {R<:Unsigned,T<:AbstractFloat}
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

function check_data2(
    X::Matrix{T},
    y::Vector{R},
    vnames::Vector{String}
) where {R,T<:AbstractFloat}
    nobs, nfeats = R.(size(X))
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing2(X, y)

    return nobs, nfeats
end

@btime check_data1(X, y, vnames)
# 166.120 μs (1 allocation: 32 bytes)
@btime check_data2(X, y_coded, vnames)
# 167.870 μs (1 allocation: 16 bytes)

@code_warntype check_data1(X, y, vnames)
@code_warntype check_data2(X, y_coded, vnames)

@inline defaultnames1(n::Int) = ["V$i" for i in 1:n]
@code_warntype defaultnames1(1000)


mutable struct SplitBuffer{R<:Unsigned,T<:AbstractFloat,ST,YT,WT,ET,FT,BT,HT,KT}
    Xf::Vector{T}
    idxs::Vector{R}
    ctx::NodeCtx{YT,WT,ET,FT}
    tot::ST
    lstat::ST
    rstat::ST
    bins::BT      # BinnedData, or `nothing` under the exact strategy
    hist::HT      # HistBuffer,  or `nothing` under the exact strategy
    ranks::KT     # RankBuffer,  or `nothing` unless the rule needs order statistics
end

struct RankBuffer{R<:Unsigned,T<:AbstractFloat}
    ysort::Vector{T}    # the node's targets, ascending
    pos::Vector{R}      # scratch permutation used while sorting them
    rankof::Vector{R}   # global observation index -> rank within the node
end

RankBuffer{R,T}(nobs::Integer) where {R<:Unsigned,T<:AbstractFloat} = RankBuffer{R,T}(
    Vector{T}(undef, nobs), Vector{R}(undef, nobs), Vector{R}(undef, nobs))

function SplitBuffer(
    rule::LossFunction,
    ::Type{R},
    ::Type{T},
    nobs::Integer,
    nclasses::Integer,
    w,
    e,
    bins=nothing,
    hist=nothing
) where {R<:Unsigned,T<:AbstractFloat}
    YT = targettype(rule, R, T)
    # the context holds *destinations* for the per-node gather, never the
    # caller's own arrays: gathering into the source would scatter it onto
    # itself and destroy it. the marker types carry no storage and so are
    # shared safely.
    wf = gatherbuffer(T, w, nobs)
    ef = gatherbuffer(T, e, nobs)

    ranks = needsranks(rule) ? RankBuffer{R,T}(nobs) : nothing
    kf = needsranks(rule) ? Vector{R}(undef, nobs) : nothing
    ctx = NodeCtx{YT,typeof(wf),typeof(ef),typeof(kf)}(
        Vector{YT}(undef, nobs), wf, ef, kf)

    # the three accumulators share one sorted-target array: it describes the
    # node, not a side of the split, so copying it three times would only create
    # three things to keep in step.
    stats() = begin
        st = initstats(rule, T, nclasses)
        if st isa OrderStats
            o = OrderStats{T}(nobs)
            o.ranky = ranks.ysort
            o
        else
            st
        end
    end

    return SplitBuffer{R,T,statstype(rule, T),YT,typeof(wf),typeof(ef),
                       typeof(kf),typeof(bins),typeof(hist),typeof(ranks)}(
        Vector{T}(undef, nobs),
        Vector{R}(one(R):R(nobs)),
        ctx,
        stats(),
        stats(),
        stats(),
        bins,
        hist,
        ranks
    )
end

mutable struct BufferClass{M<:Classifier,R<:Unsigned,T<:AbstractFloat}
    Xf::Vector{T}
    yf::Vector{R}
    idxs::Vector{R}
    nc::Vector{T}
    ncl::Vector{T}
    ncr::Vector{T}
end

function BufferClass{M,R,T}(
    nobs::R,
    nclasses::R
) where {M<:Classifier,R<:Unsigned,T<:AbstractFloat}
    BufferClass{M,R,T}(
        Vector{T}(undef, nobs),
        Vector{R}(undef, nobs),
        Vector(one(R):nobs),
        Vector{T}(undef, nclasses),
        Vector{T}(undef, nclasses),
        Vector{T}(undef, nclasses)
    )
end