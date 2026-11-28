# ---------------------------------------------------------------------------------------- #
#                                       sort utils                                         #
# ---------------------------------------------------------------------------------------- #
# adapted from the Julia Base.Sort Library
# written by Poom Chiarawongse <eight1911@gmail.com>
# these helpers implement a hybrid in-place sorting strategy that sorts a
# numeric vector `X` and a companion index vector `idxs` together, so that
# every index still points to the correct element after sorting.

# SmallThreshold is the cutoff size for switching from the recursive
# partitioning strategy to insertion sort.
const SmallThreshold = 20

# insertion sort is used for small subranges. it is simple and efficient for
# short sections of the array and avoids the overhead of recursive partitioning.
function insert_sort!(
    X::Vector{S},
    idxs::Vector{T},
    lo::Int,
    hi::Int,
    offset::Int
) where {S<:Real,T}
    @inbounds for i in (lo + 1):hi
        x = X[i]
        y = idxs[offset + i]
        j = i
        while j > lo && X[j - 1] > x
            X[j] = X[j - 1]
            idxs[offset + j] = idxs[offset + j - 1]
            j -= 1
        end
        X[j] = x
        idxs[offset + j] = y
    end
    
    return X
end

# select a median-of-three pivot from the current range (`lo`, `mid`, `hi`).
# this improves partition balance and reduces the chance of worst-case
# behavior compared to choosing a single endpoint as the pivot.
@inline function selectpivot!(
    X::Vector{S},
    idxs::Vector{T},
    lo::Int,
    hi::Int,
    offset::Int
) where {S<:Real,T}
    @inbounds begin
        mi = (lo + hi) >>> 1
        # sort lo, mi, hi by X value (median-of-three)
        if X[mi] < X[lo]
            X[mi], X[lo] = X[lo], X[mi]
            idxs[offset + mi],
            idxs[offset + lo] = idxs[offset + lo],
            idxs[offset + mi]
        end
        if X[hi] < X[mi]
            if X[hi] < X[lo]
                X[lo], X[mi], X[hi] = X[hi], X[lo], X[mi]
                idxs[offset + lo],
                idxs[offset + mi],
                idxs[offset + hi] = idxs[offset + hi],
                idxs[offset + lo],
                idxs[offset + mi]
            else
                X[hi], X[mi] = X[mi], X[hi]
                idxs[offset + hi],
                idxs[offset + mi] = idxs[offset + mi],
                idxs[offset + hi]
            end
        end
        # place median (pivot) at lo
        X[lo], X[mi] = X[mi], X[lo]
        idxs[offset + lo],
        idxs[offset + mi] = idxs[offset + mi],
        idxs[offset + lo]
    end

    return X[lo], idxs[offset + lo]
end

# partition the range around the pivot using a bidirectional scan.
# values and their associated indices are swapped together, and the pivot is
# moved into its final position before returning its index.
@inline function bi_partition!(
    X::Vector{S},
    idxs::Vector{T},
    lo::Int,
    hi::Int,
    offset::Int
) where {S<:Real,T}
    pivot, w_piv = selectpivot!(X, idxs, lo, hi, offset)
    i, j = lo, hi
    @inbounds while true
        i += 1; j -= 1
        while X[i] < pivot; i += 1; end
        while X[j] > pivot; j -= 1; end
        i ≥ j && break
        X[i], X[j] = X[j], X[i]
        idxs[offset + i], idxs[offset + j] = idxs[offset + j], idxs[offset + i]
    end
    # restore pivot to its final position
    X[j], X[lo] = pivot, X[j]
    idxs[offset + j], idxs[offset + lo] = w_piv, idxs[offset + j]

    return j
end

# this is the main quicksort-style driver. it repeatedly partitions the range,
# recurses on the smaller half, and iterates on the larger half to keep
# stack usage low. once the range becomes small enough, it switches to
# insertion sort for efficiency.
@inline function q_bi_sort!(
    X::Vector{S},
    idxs::Vector{T},
    lo::Int,
    hi::Int,
    offset::Int
) where {S<:Real,T}
    @inbounds while lo < hi
        hi - lo ≤ SmallThreshold && return insert_sort!(X, idxs, lo, hi, offset)
        j = bi_partition!(X, idxs, lo, hi, offset)
        # recurse on smaller half, iterate on larger (minimizes stack depth)
        if j - lo < hi - j
            lo < (j - 1) && q_bi_sort!(X, idxs, lo, j - 1, offset)
            lo = j + 1
        else
            j + 1 < hi && q_bi_sort!(X, idxs, j + 1, hi, offset)
            hi = j - 1
        end
    end

    return X
end