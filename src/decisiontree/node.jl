# ---------------------------------------------------------------------------------------- #
#                                     Node constructs                                      #
# ---------------------------------------------------------------------------------------- #
#     Node{T<:AbstractFloat}

# One vertex of a fitted tree, as stored in the `MetaGraph` of a `SoleDecisionTree`
# (its `graph` field) or of each tree of a `SoleRandomForest`. It is either an
# internal split or a leaf.

# Nodes are written during fitting by `split!`, once each node's best split has
# been chosen (or once it has been declared a leaf), with `nodes[id] = Node(...)`.
# After that they are only read, by `apply`.

# Fields
# - `feature::Int`: column of `X` tested by the split. `0` for a leaf.
# - `threshold::T`: split threshold. A sample goes to the left child when
#   `x[feature] < threshold`, otherwise to the right. It is the midpoint between
#   the two consecutive feature values the split falls between. `0` for a leaf.
# - `depth::Int`: distance from the root, which has depth `0`.
# - `impurity::T`: the node's total impurity under the fit's loss, scaled by node
#   size rather than averaged. For classification this is
#   `nt * noderisk(L, nc, nt)`, where `nt` is the node's weighted sample count.
#   For regression it is the loss's sum-of-squares or deviance over the node's
#   samples.
# - `outcome::T`: the leaf's prediction. For classification it is the index of
#   the predicted class in `classlabels` (stored as a `T`); for regression it is
#   the mean target of the leaf's samples. **Not initialised for internal
#   nodes**: it holds an arbitrary value and must not be read.

# A node is a leaf when it has no children in the graph. `apply` decides this
# from the graph structure, not from `feature == 0`.

# Constructors
#     Node(feature::Int, threshold::T, depth::Int, impurity::T)

# Builds an internal split node.

#     Node(outcome::Real, depth::Int, impurity::T)

# Builds a leaf predicting `outcome`.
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
#     BufferNode

# A node waiting to be split while the tree is being grown.

# A `BufferNode` describes a node's *input*: where it sits in the tree and which
# samples reach it. The *result* of splitting it is stored as a [`Node`](@ref) in
# the output graph. Each `BufferNode` is used once and then discarded.

# Fields
# - `depth::Int`: distance from the root, which has depth `0`. Compared against
#   `max_depth` to decide whether the node must become a leaf.
# - `region::UnitRange{Int}`: the node's samples, given as a range of positions in
#   the buffer's `idxs` permutation: the node's rows of `X` are
#   `X[buffer.idxs[region], :]`. The root covers `1:nobs`. Splitting reorders
#   `idxs[region]` in place so that the left child's samples come first, which
#   means both children are again contiguous ranges and no indices are copied.
# - `features::BitVector`: reserved for restricting the features a node may test. It
#   is currently always `trues(nfeats)`, passed unchanged to the children, and not
#   read: the features tried at a node are drawn by the tree's `FeatureSampler`.

# How the tree is built
# `_SoleDecisionTree` grows the tree depth-first with an explicit stack of
# `(node, parent_id, side)` tuples, starting from `(root, 1, :root)`:

# 1. Pop a node and give it the next id, so ids follow pre-order (a parent, then
#    its whole left subtree, then its right subtree).
# 2. `split!(nodes, setup, buffer, node, id, X, y, ...)` computes the node's
#    impurity and prediction from the samples in `region`, then either
#    - writes a leaf `Node` at `nodes[id]` and returns `0`, if a stopping rule
#      fires (too few samples, `max_depth` reached, node already pure, or no split
#      improves purity by `min_purity_increase`), or
#    - finds the best `(feature, threshold)`, reorders `idxs[region]` around it
#      with `partition!`, writes a split `Node` at `nodes[id]` and returns
#      `split_at`, the number of samples on the left side.
# 3. Add the edge `nodes[parent_id, id] = side`.
# 4. If `split_at > 0`, `fork` the node and push the right child, then
#    the left one, so the left child is processed next.

# The root's edge is a self-loop `1 → 1` labelled `:root`. Because ids are
# assigned in pre-order, every node's sorted adjacency list has the form
# `[parent, left, right]` (the root counts itself as its parent), and a leaf's list
# is just `[parent]`. `apply` relies on this layout to walk the tree.
struct BufferNode
    depth::Int
    region::UnitRange{Int}
    features::BitVector
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
#     fork(node::BufferNode, split_at::Int) -> (left, right)

# Split `node` into its two children after `split!` has chosen a split.

# `split_at` is the value returned by `split!`: the number of samples that go
# left, counted from the start of `node.region`. `partition!` has already
# reordered `idxs[node.region]` so that those samples come first, so the children
# are simply

# - `left`:  `node.region[1:split_at]`
# - `right`: `node.region[split_at+1:end]`

# Both children have depth `node.depth + 1` and share `node.features`.
function fork(node::BufferNode, split_at::Int)
    d = node.depth + 1
    l = BufferNode(d, node.region[1:split_at], node.features)
    r = BufferNode(d, node.region[split_at+1:end], node.features)

    return l, r
end
