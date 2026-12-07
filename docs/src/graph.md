```@meta
CurrentModule = SoleDecisionTrees
```

# How the decision graph is built

A fitted `SoleDecisionTree` stores its model in its `graph` field, a
`MetaGraph` from
[MetaGraphsNext.jl](https://github.com/JuliaGraphs/MetaGraphsNext.jl). Every
tree of a `SoleRandomForest` is the same kind of graph. This page
explains how that graph is grown, what it contains, and which invariants the
rest of the package relies on.

## Why a graph and not a tree

The models produced today are ordinary binary decision trees, so a plain
recursive tree type would be enough to store them. Using a general graph is a
deliberate choice: the package is meant to grow into more expressive models,
such as modal decision trees, whose structure doesn't fit a fixed binary
"left/right" layout.

A graph keeps those options open:

- **Topology is separate from content.** Node data (`Node{T}`) is stored on the
  vertices, and the shape of the model lives in the underlying `Graphs.jl`
  graph. New kinds of nodes or connections don't require a new container type.
- **Edges carry labels.** Every edge already stores a `Symbol` (`:root`,
  `:left`, `:right`). The same mechanism can later describe richer
  relationships between nodes than "left/right".
- **Graph algorithms come for free.** Traversals, paths (e.g. extracting a
  rule from root to leaf), subgraphs and so on are available from `Graphs.jl`
  without being reimplemented for a custom tree type.

So the graph currently always holds a tree, but the representation doesn't
assume that.

## What the graph contains

The graph is created empty by `make_tree_graph(T)` (in `src/SoleDecisionTrees.jl`):

```julia
MetaGraph(
    Graph{Int}();                # undirected SimpleGraph{Int}
    label_type=Int,              # vertices are labelled 1, 2, 3, ...
    vertex_data_type=Node{T},    # each vertex stores a Node
    edge_data_type=Symbol,       # each edge stores :root, :left or :right
    graph_data="decision tree",
)
```

| Element | Type | Meaning |
|---|---|---|
| vertex label | `Int` | The node id, assigned in pre-order (see below). |
| vertex data | `Node{T}` | A split (`feature`, `threshold`) or a leaf (`outcome`), plus `depth` and `impurity`. |
| edge data | `Symbol` | `:left` / `:right` for parent → child edges, `:root` for the root's self-loop. |
| graph data | `String` | Always `"decision tree"` for now. |

The graph holds only the nodes. The `featurenames` and `classlabels` needed to
interpret them are stored next to it, in the `SoleDecisionTree{L,T}` (or
`SoleRandomForest{L,T}`), where `L` is the loss type and `T` the floating-point
type. A node's `feature` indexes `featurenames`, and a leaf's `outcome` indexes
`classlabels` for classification.

### Nodes

Each vertex holds a `Node{T}`:

- **Split node:** `Node(feature, threshold, depth, impurity)`. A sample goes to
  the left child when `x[feature] < threshold`, otherwise to the right. The
  threshold is the midpoint between the two consecutive feature values the
  split falls between.
- **Leaf:** `Node(outcome, depth, impurity)`. For classification, `outcome` is
  the index of the predicted class in `classlabels`. For regression, it is the
  mean target of the leaf's samples.

!!! warning
    `outcome` is left uninitialised on split nodes and must not be read there.
    Whether a node is a leaf is decided from the graph structure (it has no
    children), not from `feature == 0`.

## The growing algorithm

Fitting happens in `_SoleDecisionTree(setup, X, y, ...)` in
`src/decisiontree/soledecisiontree.jl`, which every `SoleDecisionTree`
constructor, and every tree of a forest, ends in. It grows the graph
**depth-first**, using an explicit stack instead of recursion.

### Inputs to a split: `BufferNode`

A node that hasn't been split yet is represented by a `BufferNode`:

- `depth`: distance from the root (the root has depth `0`);
- `region`: a range of positions in the buffer's `idxs` permutation. The node's
  samples are the rows `X[buffer.idxs[region], :]`;
- `features`: reserved for restricting the features a node may test. It is
  currently always all of them and isn't read: the features tried at a node are
  drawn by the tree's `FeatureSampler`, according to `max_features`.

A `BufferNode` describes what goes **into** a split. What comes **out** is the
`Node` written into the graph. Each `BufferNode` is used once and then
discarded.

### Step by step

The stack holds `(node, parent_id, side)` tuples. `init` creates the empty graph
and seeds the stack with the root:

```julia
nodes = make_tree_graph(T)
stack = [(BufferNode(0, 1:nobs, trues(nfeats)), 1, :root)]
id    = 0
```

Then, until the stack is empty:

1. **Pop and number.** Pop `(node, parent, side)` and set `id += 1`. Ids are
   handed out in the order nodes are popped.
2. **Split.** `split!(nodes, setup, buffer, node, id, X, y, ...)` looks at the
   samples in `node.region` and computes the node's prediction and impurity.
   Then it does one of two things:
   - **Leaf:** if a stopping rule fires (too few samples, `max_depth` reached,
     node already pure, or no split improves purity by at least
     `min_purity_increase`), it writes `nodes[id] = Node(outcome, ...)` and
     returns `0`.
   - **Split:** otherwise it tries the features drawn for the node (all of them
     with the default `max_features=AllFeats`), finds the best `(feature, threshold)`,
     reorders
     `idxs[node.region]` with `partition!` so that the left samples come first,
     writes `nodes[id] = Node(feature, threshold, ...)` and returns `split_at`,
     the number of samples that went left.
3. **Connect.** `nodes[parent, id] = side` adds the edge from the parent and
   labels it.
4. **Push children.** If `split_at > 0`, `fork(node, split_at)` builds the two
   child `BufferNode`s (`region[1:split_at]` and `region[split_at+1:end]`, both
   at `depth + 1`). The right child is pushed first and the left child second,
   so the left child is popped next.

Writing `nodes[id] = Node(...)` is what adds the vertex. So every vertex is
created in step 2, before step 3 connects it to its parent.

### The root

The root is pushed with `parent = 1` and `side = :root`. It gets `id = 1`, so
step 3 adds the edge `1 → 1`: a **self-loop labelled `:root`**. That gives the
root an entry for "its parent" in its adjacency list, like every other node
(see below), and marks it explicitly in the edge data.

### No copying of samples

Sample indices are never copied. All nodes share one `idxs` permutation inside
the buffer, and `partition!` reorders the node's slice of it in place. Both
children therefore end up as contiguous sub-ranges of the parent's `region`.
This keeps the fit allocation-free apart from the graph itself.

## Example

Fitting a small classifier and looking at the graph:

```julia
using SoleDecisionTrees, MetaGraphsNext, Graphs

X = Float32[1 0; 2 0; 3 1; 4 1; 5 0; 6 1; 7 0; 8 1; 9 1; 10 0]
y = [1, 1, 1, 2, 2, 2, 2, 1, 1, 1]
setup = DecisionTreeSetup(Classifier;
    min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0)

g = SoleDecisionTree(setup, X, y).graph.graph
```

gives this graph:

```text
            1  (feature 1 < 3.5)        ⟲ :root
          /   \
   :left /     \ :right
        2       3  (feature 1 < 7.5)
     class 1   /  \
        :left /    \ :right
             4      5
          class 2  class 1
```

| vertex | adjacency list | node |
|---|---|---|
| 1 | `[1, 2, 3]` | split on feature 1 at 3.5, depth 0 |
| 2 | `[1]` | leaf, class 1, depth 1 |
| 3 | `[1, 4, 5]` | split on feature 1 at 7.5, depth 1 |
| 4 | `[3]` | leaf, class 2, depth 2 |
| 5 | `[3]` | leaf, class 1, depth 2 |

Edges: `(1,1) => :root`, `(1,2) => :left`, `(1,3) => :right`,
`(3,4) => :left`, `(3,5) => :right`.

## Invariants

Prediction (`apply` in `src/utils/apply.jl`) doesn't read the edge
labels. It walks the graph using the order of the adjacency lists, which is
fast but depends on how the graph was built. These properties hold for every
graph produced by the current fitting code:

1. **Vertex codes equal labels.** Vertices are added with labels `1, 2, 3, …`
   in that order and never removed, so the internal `Graphs.jl` vertex code of
   a node equals its label. That's why `apply` can index `tree[v]` with a
   vertex code taken from the adjacency list.
2. **Ids follow pre-order.** A parent comes before its whole left subtree,
   which comes before its whole right subtree. So `parent < left < right` for
   every split node.
3. **Adjacency lists are `[parent, left, right]`.** `SimpleGraph` keeps each
   adjacency list sorted, so invariant 2 gives this layout for split nodes and
   `[parent]` for leaves. The root's self-loop makes it fit the same pattern
   (`[1, left, right]`).
4. **Leaves have exactly one neighbour.** `apply` stops when the adjacency list
   has length `1`, and otherwise follows entry `2` (left) or `3` (right).

!!! note "Extending the model"
    The structure itself is flexible (see [Why a graph and not a tree](@ref)),
    but `apply` currently depends on invariants 1–4. Any change that breaks
    them needs a matching change in how `apply` traverses the graph. Examples:
    nodes with more than two children, a node reachable from more than one
    parent, removing vertices (pruning), or ids assigned in a different order.
    The edge labels already stored on every edge are the natural way to make
    traversal independent of adjacency order when that happens.
