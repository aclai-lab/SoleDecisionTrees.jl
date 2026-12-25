# ---------------------------------------------------------------------------------------- #
#                                     rule structures                                      #
# ---------------------------------------------------------------------------------------- #
#     RuleCondition{T}

# One test on the path from the root to a leaf: `x[feature] < threshold` when `less`
# is `true`, `x[feature] ≥ threshold` otherwise. It mirrors the split of the node it
# comes from: the left child gets the `<` side, the right child the `≥` side.
# `featurename` is the model's name for column `feature`, kept for printing.
struct RuleCondition{T<:AbstractFloat}
    feature::Int
    featurename::String
    threshold::T
    less::Bool
end

@inline holds(c::RuleCondition, x::AbstractVector) =
    c.less ? x[c.feature] < c.threshold : !(x[c.feature] < c.threshold)

"""
    Rule{T,O}

One root-to-leaf path of a fitted tree, read as
`if conditions[1] && conditions[2] && … then outcome`.

# Fields
- `conditions::Vector{RuleCondition{T}}`: the tests met along the path, root first.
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
    conditions::Vector{RuleCondition{T}}
    outcome::O
    label::String
    leaf::Int
end

@inline holds(r::Rule, x::AbstractVector) = all(c -> holds(c, x), r.conditions)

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
    featurenames::Vector{String},
    classlabels::Vector{String}
) where {O<:Real,T<:AbstractFloat}
    fadjlist = tree.graph.fadjlist
    rules = Rule{T,O}[]
    path = RuleCondition{T}[]

    # the root has no incoming condition: a placeholder, never pushed to `path`
    stack = Tuple{Int,Int,RuleCondition{T}}[(1, 0, RuleCondition(0, "", zero(T), true))]

    while !isempty(stack)
        v, depth, cond = pop!(stack)
        resize!(path, depth)
        v == 1 || push!(path, cond)

        node = tree[v]
        adj = fadjlist[v]

        if length(adj) == 1
            outcome = O(node.outcome)
            label = isempty(classlabels) ? "" : classlabels[outcome]
            push!(rules, Rule(copy(path), outcome, label, v))
        else
            d = length(path)
            name = featurenames[node.feature]
            # right first, so the left child is popped next
            push!(stack, (adj[3], d, RuleCondition(node.feature, name, node.threshold, false)))
            push!(stack, (adj[2], d, RuleCondition(node.feature, name, node.threshold, true)))
        end
    end

    return rules
end

# the outcome type of a model's rules, from its loss. The model methods below pass the
# graph on to `listrules(O, graph, featurenames, classlabels)`, which also acts as the
# function barrier for the abstractly typed `graph` and `forest` fields.
@inline outcometype(::Type{<:ClassificationLoss}, ::Type{T}) where {T} = Int
@inline outcometype(::Type{<:RegressionLoss}, ::Type{T}) where {T} = T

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
@inline listrules(d::SoleDecisionTree{L,T}) where {L,T} =
    listrules(outcometype(L, T), d.graph, d.featurenames, d.classlabels)

listrules(rf::SoleRandomForest{L,T}) where {L,T} = [
    listrules(outcometype(L, T), tree, rf.featurenames, rf.classlabels)
    for tree in rf.forest
]

# ---------------------------------------------------------------------------------------- #
#                                     rule accessors                                       #
# ---------------------------------------------------------------------------------------- #
@inline antecedent(r::Rule) = r.conditions
@inline consequent(r::Rule) = r.outcome

# ---------------------------------------------------------------------------------------- #
#                                        printing                                          #
# ---------------------------------------------------------------------------------------- #
# a rule prints with its feature names and, for classification, its class label, e.g.
# `PetalLength ≥ 2.45 ∧ PetalWidth < 1.75 ⇒ versicolor`
function Base.show(io::IO, c::RuleCondition)
    print(io, c.featurename, " ", c.less ? "<" : "≥", " ", c.threshold)
end

function Base.show(io::IO, r::Rule)
    if isempty(r.conditions)
        print(io, "⊤")
    else
        join(io, r.conditions, " ∧ ")
    end

    print(io, " ⇒ ")
    isempty(r.label) ? print(io, r.outcome) : print(io, r.label)
end

function printrules(io::IO, rules::Vector{<:Rule})
    for r in rules
        show(io, r)
        println(io)
    end
end

"""
    printrules([io::IO=stdout], d::SoleDecisionTree)
    printrules([io::IO=stdout], rf::SoleRandomForest)

Print the rules of [`listrules`](@ref), one per line, with the model's feature names
and, for classification, its class labels:

```
PetalLength < 2.45 ⇒ setosa
PetalLength ≥ 2.45 ∧ PetalWidth < 1.75 ⇒ versicolor
```

For a forest each tree's rules follow a `# tree i` header.
"""
printrules(io::IO, d::SoleDecisionTree) = printrules(io, listrules(d))

function printrules(io::IO, rf::SoleRandomForest)
    for (i, rules) in enumerate(listrules(rf))
        i > 1 && println(io)
        println(io, "# tree ", i)
        printrules(io, rules)
    end
end

@inline printrules(m::AbstractSoleModel) = printrules(stdout, m)
