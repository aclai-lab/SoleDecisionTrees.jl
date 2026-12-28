# ---------------------------------------------------------------------------------------- #
#                                     rule structures                                      #
# ---------------------------------------------------------------------------------------- #
#     Atom{T}

# One test on the path from the root to a leaf: `x[feature] < threshold` when `less`
# is `true`, `x[feature] ≥ threshold` otherwise. It mirrors the split of the node it
# comes from: the left child gets the `<` side, the right child the `≥` side.
# `featurename` is the model's name for column `feature`, kept for printing.
struct Atom{T<:AbstractFloat}
    feature::Int
    threshold::T
    less::Bool
end

@inline holds(c::Atom, x::AbstractVector) =
    c.less ? x[c.feature] < c.threshold : !(x[c.feature] < c.threshold)

op(a::Atom) = return a.less ? '<' : '≥'
# the same condition with the other operator: `x < 10` ↔ `x ≥ 10`
opposite(a::Atom) = Atom(a.feature, a.threshold, !a.less)

# the names of the features present in `atoms`, in order of first appearance
Base.unique(atoms::Vector{Atom}) = unique(a.feature for a in atoms)

Base.show(io::IO, a::Atom) = print(io, a.feature, " ", op(a), " ", a.threshold)

# drop the atoms whose opposite is also in `atoms`: together they cover every value,
# so they say nothing. A feature with no atom left is uninformative.
function informative_atoms(atoms::Vector{A}) where {A<:Atom}
    present = Set(atoms)
    return filter(a -> opposite(a) ∉ present, atoms)
end

"""
    Rule{T,O}

One root-to-leaf path of a fitted tree, read as
`if conditions[1] && conditions[2] && … then outcome`.

# Fields
- `conditions::Vector{Atom{T}}`: the tests met along the path, root first.
  Each has a `feature` (a column of `X`), its `featurename`, a `threshold` and `less`:
  `true` for `x[feature] < threshold`, `false` for `x[feature] ≥ threshold`. Empty
  when the tree is a single leaf.
- `outcome::O`: the leaf's prediction. An `Int` class index into the model's
  `classlabels` for classification, the leaf's mean target (a `T`) for regression.
- `label::String`: classification only, the class label of `outcome`, i.e.
  `classlabels[outcome]`. Empty for regression.
- `leaf::Int`: the vertex of the leaf in the tree's graph.

Rules are returned by [`listrules`](@ref). A sample satisfies exactly one rule of a
tree, and that rule's `outcome` is what [`apply`](@ref) predicts for it; use
`SoleDecisionTrees.holds(rule, x)` to test a sample.

A sample with a `NaN` feature fails every `<` test, so it follows the `≥` side, as
`apply` does.
"""
struct Rule{T<:AbstractFloat,O<:Real}
    conditions::Vector{Atom{T}}
    outcome::O
    # label::UInt16
    leaf::Int
end

@inline holds(r::R, x::AbstractVector) where {R<:Rule} = all(c -> holds(c, x), r.conditions)

rules(rules::Vector{Vector{R}}) where {R<:Rule} = [ r for r in reduce(vcat, rules)]

# the atoms of a rule, root first
atoms(rule::R) where {R<:Rule} = rule.conditions
atoms(rules::Vector{R}) where {R<:Rule} = reduce(vcat, atoms(rule) for rule in rules)
atoms(rules::Vector{Vector{R}}) where {R<:Rule} =
    reduce(vcat, atoms(rule) for rule in rules)

# ---------------------------------------------------------------------------------------- #
#                                   rule graph walking                                     #
# ---------------------------------------------------------------------------------------- #
#     listrules(::Type{O}, tree::MetaGraph, featurenames, classlabels) -> Vector{Rule{T,O}}

# Walk a fitted tree graph and return one rule per leaf, in pre-order (left subtree
# first), so rules are sorted by leaf vertex. `O` is the type the leaf outcome is
# converted to: `Int` for classification, the tree's `T` for regression.
# `featurenames` name the conditions' features; `classlabels` give each rule's
# `label`, and are empty for regression, which leaves `label` empty.

# The walk uses the same layout as `apply` (see docs/src/graph.md): a split node's
# adjacency list is `[parent, left, right]` (the root counts itself as its parent
# through its `:root` self-loop), a leaf's is `[parent]`.

# It is depth-first with an explicit stack instead of recursion, so a deep tree cannot
# overflow the call stack. Each stack entry carries the vertex, the length of the path
# above it and the condition that leads into it. The path is a single buffer: popping
# a vertex cuts it back to the vertex's depth and appends the vertex's own condition.
# This is safe because, in pre-order, everything visited between pushing a vertex and
# popping it lies below its parent, and so only overwrote deeper positions.
function listrules(
    ::Type{O},
    tree::MetaGraph{<:Int,<:SimpleGraph,<:Any,Node{T}},
    classlabels::Vector{UInt16}
) where {O<:Real,T<:AbstractFloat}
    fadjlist = tree.graph.fadjlist
    rules = Rule{T,O}[]
    path = Atom{T}[]

    # the root has no incoming condition: a placeholder, never pushed to `path`
    stack = Tuple{Int,Int,Atom{T}}[(1, 0, Atom(0, zero(T), true))]

    while !isempty(stack)
        v, depth, cond = pop!(stack)
        resize!(path, depth)
        v == 1 || push!(path, cond)

        node = tree[v]
        adj = fadjlist[v]

        if length(adj) == 1
            outcome = O(node.outcome)
            push!(rules, Rule(copy(path), outcome, v))
        else
            d = length(path)
            # right first, so the left child is popped next
            push!(
                stack,
                (adj[3], d, Atom(node.feature, node.threshold, false))
            )
            push!(
                stack,
                (adj[2], d, Atom(node.feature, node.threshold, true))
            )
        end
    end

    return rules
end

# the outcome type of a model's rules, from its loss. The model methods below pass the
# graph on to `listrules(O, graph, featurenames, classlabels)`, which also acts as the
# function barrier for the abstractly typed `graph` and `forest` fields.
@inline outcometype(::Type{<:ClassificationLoss}, ::Type{T}) where {T} = Int
@inline outcometype(::Type{<:RegressionLoss}, ::Type{T}) where {T} = T

# the two sides of a rule `antecedent ⇒ consequent`, named as in SoleModels:
# - `antecedent`: the conditions on the path to the leaf, root first, all of which must
#   hold; empty when the tree is a single leaf;
# - `consequent`: the leaf's prediction, a class index into `classlabels` for
#   classification (the class name is `r.label`), the predicted value for regression.
@inline antecedent(r::R) where {R<:Rule} = r.conditions
@inline consequent(r::R) where {R<:Rule} = r.label

# ---------------------------------------------------------------------------------------- #
#                                        listrules                                         #
# ---------------------------------------------------------------------------------------- #
"""
    listrules(d::SoleDecisionTree) -> Vector{Rule}
    listrules(rf::SoleRandomForest) -> Vector{Vector{Rule}}

List every rule of a fitted model: one [`Rule`](@ref) per leaf, giving the conditions
on the path from the root and the leaf's prediction. Rules come in pre-order, left
subtree first.

For a forest the result has one vector of rules per tree, in the order of
`rf.forest`.

Each condition carries the model's name for its feature. For classification
`outcome` is a class index into `classlabels` and `label` the class label itself; for
regression `outcome` is the predicted value and `label` is empty. Use
[`printrules`](@ref) to print them.

# Example
```julia
tree = SoleDecisionTree(Classifier, X, y)
rules = listrules(tree)
length(rules)                     # number of leaves
rules[1].label                    # == tree.classlabels[rules[1].outcome]
rules[1].conditions[1].featurename
```
"""
function listrules(d::SoleDecisionTree{L,T}) where {L,T}
    _, class_encoded = encode(d.classlabels)
    listrules(outcometype(L, T), d.graph, class_encoded)
end

function listrules(rf::SoleRandomForest{L,T}) where {L,T}
    _, class_encoded = encode(rf.classlabels)
    [listrules(outcometype(L, T), tree, class_encoded)
        for tree in rf.forest
    ]
end


