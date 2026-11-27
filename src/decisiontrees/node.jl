# ---------------------------------------------------------------------------- #
#                               Node constructs                                #
# ---------------------------------------------------------------------------- #
struct Node{T<:AbstractFloat}
    feature::Int
    threshold::T
    depth::Int
    impurity::T
    outcome::T

    function Node(
        best_feature::Int,
        threshold::T,
        depth::Int,
        impurity::T
    ) where {T<:AbstractFloat}
        new{T}(best_feature, threshold, depth, impurity)
    end

    function Node(
        value::Real,
        depth::Int,
        impurity::T
    ) where {T<:AbstractFloat}
        new{T}(0, 0, depth, impurity, value)
    end
end

# ---------------------------------------------------------------------------- #
mutable struct BufferNode{T<:AbstractFloat}
    depth::Int
    region::UnitRange{Int}
    features::BitVector
    impurity::T
    node_id::Int
    split_at::Int
    l::BufferNode{T}
    r::BufferNode{T}

    function BufferNode{T}(
        features::BitVector,
        region::UnitRange{Int},
        depth::Integer,
        node_id::Integer=1,
        impurity::T=zero(T),
    ) where {T<:AbstractFloat}
        new{T}(
            depth,
            region,
            features,
            node_id,
            impurity
        )
    end
end

# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function fork!(node::BufferNode{T}) where {T<:AbstractFloat}
    ind = node.split_at
    region = node.region
    features = node.features
    d = node.depth + 1

    node.l = BufferNode{T}(features, region[1:ind], d)
    node.r = BufferNode{T}(features, region[ind+1:end], d)

    return nothing
end
