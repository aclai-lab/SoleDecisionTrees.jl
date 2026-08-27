# ---------------------------------------------------------------------------- #
#                               Node constructs                                #
# ---------------------------------------------------------------------------- #
struct Node{R<:Unsigned,T<:Float}
    feature::R
    threshold::T
    depth::R
    impurity::T
    outcome::T

    function Node(
        best_feature::R,
        threshold::T,
        depth::R,
        impurity::T
    ) where {R<:Unsigned,T<:Float}
        new{R,T}(best_feature, threshold, depth, impurity)
    end

    function Node(
        value::Union{R,T},
        depth::R,
        impurity::T
    ) where {R<:Unsigned,T<:Float}
        new{R,T}(zero(R), zero(T), depth, impurity, T(value))
    end
end

# ---------------------------------------------------------------------------- #
mutable struct BufferNode{R<:Unsigned,T<:Float}
    depth::R
    region::UnitRange{R}
    features::BitVector
    impurity::T
    node_id::R
    split_at::R
    l::BufferNode{R,T}
    r::BufferNode{R,T}

    function BufferNode{R,T}(
        features::BitVector,
        region::UnitRange{R},
        depth::Integer,
        node_id::Integer=one(R),
        impurity::Float=0.0,
    ) where {R<:Unsigned,T<:Float}
        new{R,T}(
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
function fork!(node::BufferNode{R,T}) where {R,T}
    ind = node.split_at
    region = node.region
    features = node.features
    d = node.depth + one(R)

    node.l = BufferNode{R,T}(features, region[one(R):ind], d)
    node.r = BufferNode{R,T}(features, region[(ind+one(R)):end], d)

    return nothing
end
