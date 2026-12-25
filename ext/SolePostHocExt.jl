module SolePostHocExt

using SoleDecisionTrees
using SoleDecisionTrees: AbstractSoleModel, AbstractLoss,
    SoleDecisionTree, SoleRandomForest, Node,
    ClassificationLoss, RegressionLoss

using SoleDecisionTrees.Graphs: SimpleGraph
using SoleDecisionTrees.MetaGraphsNext: MetaGraph

using SolePostHoc.Lumen
using SolePostHoc.Lumen: LumenAtom, LumenNode, LumenConfig, MajorityVote, evalop,
    ThresholdSpace, _extract
import SolePostHoc.Lumen: LumenEnsemble, lumen_shannon, _fillensemble, _ruleorder

using CategoricalArrays

# ---------------------------------------------------------------------------------------- #
#                                  graph → Lumen arrays                                    #
# ---------------------------------------------------------------------------------------- #
#     _fillensemble(tree::MetaGraph, atoms, nodes) -> R

# Append one fitted tree graph to the flat Lumen arrays and return the id of its root.

# The output is the same as the `SM.Branch`/`SM.ConstantModel` recursion of SolePostHoc
# on the equivalent SoleModels tree. That recursion reserves a node's slot, then fills
# its left (`posconsequent`) subtree, then its right one, so Lumen ids follow pre-order
# with the left child first. The graph's vertex ids are already in that order (see
# docs/src/graph.md), so vertex `v` lands at `offset + v` and no recursion is needed:
# one pass over the vertices fills every slot.

# The walk reads the same adjacency layout as `apply`:
# - a split node's list is `[parent, left, right]` (the root counts itself as its
#   parent through its `:root` self-loop): it becomes the atom
#   `V[feature] < threshold`, with `left` as its true branch and `right` as its false
#   branch, as `apply` sends `x[feature] < threshold` left;
# - a leaf's list is `[parent]`: it gets the empty atom and stores its class index
#   (`outcome`, an index into `classlabels`, which is also the levelcode Lumen expects
#   since the classes are categorical with `levels = classlabels`).

# A tree that is a single leaf (only the root self-loop) gives one leaf node.
function _fillensemble(
    tree::MetaGraph{<:Int,<:SimpleGraph,<:Any,Node{F}},
    atoms::Vector{LumenAtom{R,T}},
    nodes::Vector{LumenNode{R}}
)::R where {R<:Unsigned,T<:AbstractFloat,F<:AbstractFloat}
    fadjlist = tree.graph.fadjlist
    nv = length(fadjlist)
    base = length(nodes)
    offset = R(base)
    lt = evalop(<)

    resize!(atoms, base + nv)
    resize!(nodes, base + nv)

    @inbounds for v in 1:nv
        node = tree[v]
        adj = fadjlist[v]
        id = base + v

        if length(adj) == 1
            atoms[id] = LumenAtom{R,T}()
            nodes[id] = LumenNode{R}(zero(R), zero(R), R(node.outcome))
        else
            atoms[id] = LumenAtom{R,T}(R(node.feature), T(node.threshold), lt)
            nodes[id] = LumenNode{R}(offset + R(adj[2]), offset + R(adj[3]), zero(R))
        end
    end

    return offset + one(R)
end

# ---------------------------------------------------------------------------------------- #
#                                       tie-breaking                                       #
# ---------------------------------------------------------------------------------------- #
# Lumen breaks a tied vote by calling `vote.aggregate(outcomes; kwargs...)` on the
# trees' leaf outcomes and taking the levelcode of the result. This reproduces
# `apply(rf, X; rule=SoleDecisionTrees.First)`: the class with the most votes, the
# lowest class index among the tied ones. `Rand` cannot be reproduced here, since its
# draw depends on the row's position in `X`.
function _firstvote(outcomes::AbstractVector{<:CategoricalValue}; kwargs...)
    counts = zeros(Int, length(CategoricalArrays.levels(first(outcomes))))
    for o in outcomes
        counts[levelcode(o)] += 1
    end
    c = argmax(counts)

    return outcomes[findfirst(o -> levelcode(o) == c, outcomes)]
end

# ---------------------------------------------------------------------------------------- #
#                                      LumenEnsemble                                       #
# ---------------------------------------------------------------------------------------- #
# the tree graphs of a model, in prediction order. `forest` and `graph` have abstract
# element types: `_fillensemble` is the function barrier.
@inline _graphs(d::SoleDecisionTree) = (d.graph,)
@inline _graphs(rf::SoleRandomForest) = rf.forest

# Only classification models: a Lumen leaf stores a class, not a regression value.
function LumenEnsemble(
    ::LumenConfig{R,T},
    model::Union{
        SoleDecisionTree{<:ClassificationLoss},
        SoleRandomForest{<:ClassificationLoss}
    }
) where {R<:Unsigned,T<:AbstractFloat}
    atoms = LumenAtom{R,T}[]
    nodes = LumenNode{R}[]
    roots = R[]

    for tree in _graphs(model)
        push!(roots, _fillensemble(tree, atoms, nodes))
    end

    # `classes[c]` is the class with levelcode `c`, i.e. `classlabels[c]`
    cv = categorical(model.classlabels; levels=model.classlabels)
    classes = Vector{typeof(cv[1])}(undef, length(cv))
    for c in eachindex(cv)
        classes[c] = cv[c]
    end
    vote = MajorityVote(classes, _firstvote)

    return LumenEnsemble(atoms, nodes, roots, vote)
end

# ---------------------------------------------------------------------------------------- #
#                                      lumen_shannon                                       #
# ---------------------------------------------------------------------------------------- #
# the order `decision_set` emits the rules in, as indices into `classnames`. SoleModels
# models give the first appearance of each class in their `supporting_labels`; these
# models keep no training labels, so rules come in class order, which is what
# SolePostHoc falls back to for a model without `supporting_labels`.
@inline _ruleorder(::AbstractSoleModel, classnames::AbstractVector) =
    collect(eachindex(classnames))

function lumen_shannon(
    config::LumenConfig{R,T},
    model::AbstractSoleModel,
    featurenames::Vector{Symbol},
    feat_idxs::Vector{R},
    classnames::Vector{String},
    class_idxs::Vector{R}
) where {R<:Unsigned,T<:AbstractFloat}
    ensemble = LumenEnsemble(config, model)

    thrs = ThresholdSpace(ensemble, feat_idxs, class_idxs, config.depth)

    hi = thrs.nlev
    lo = ones(R, length(hi))

    terms = _extract(config, thrs, ensemble, lo, hi)

    # leaves were minimised in isolation: a term of one leaf may be contained
    # in, or adjacent to, a term of a neighbouring leaf. Dropping the former
    # and merging the latter never changes coverage; they are the only
    # cross-leaf compactions that are safe without re-minimising.
    foreach(compact!, terms)

    return decision_set(
        terms, featurenames, categorical(classnames), _ruleorder(model, classnames))
end

function lumen_shannon(
    config::LumenConfig{R,T},
    model::AbstractSoleModel,
) where {R<:Unsigned,T<:AbstractFloat}
    featurenames, feat_idxs =
        assign(R, Symbol.(model.featurenames), false)
    # keep `classlabels` order, unsorted: a leaf's class is its index in
    # `classlabels`, and `terms[c]` and `classnames[c]` must name the same class
    classnames, class_idxs =
        assign(R, model.classlabels, false)

    lumen_shannon(
        config, model, featurenames, feat_idxs, classnames, class_idxs)
end

end
