# ---------------------------------------------------------------------------------------- #
#                                     Node constructs                                      #
# ---------------------------------------------------------------------------------------- #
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

# ---------------------------------------------------------------------------------------- #
#                                       Buffer Node                                        #
# ---------------------------------------------------------------------------------------- #
struct BufferNode
    depth::Int
    region::UnitRange{Int}
    features::BitVector
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
function fork(node::BufferNode, split_at::Int)
    d = node.depth + 1
    l = BufferNode(d, node.region[1:split_at], node.features)
    r = BufferNode(d, node.region[split_at+1:end], node.features)

    return l, r
end
