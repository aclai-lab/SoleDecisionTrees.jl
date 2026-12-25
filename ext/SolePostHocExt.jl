module SolePostHocExt

using SoleDecisionTrees
using SoleDecisionTrees: AbstractSoleModel, AbstractLoss, 
    SoleDecisionTree, SoleRandomForest,
    ClassificationLoss, RegressionLoss, Rule, RuleCondition, listrules

using SolePostHoc.Lumen
using SolePostHoc.Lumen: LumenAtom, LumenNode, ThresholdSpace
    # MajorityVote, evalop
import SolePostHoc.Lumen: LumenEnsemble, lumen_shannon, _fillensemble

using SoleModels
using CategoricalArray

function _fillensemble(
    r::Vector{Rule{T,I}},
    # atoms::Vector{LumenAtom{R,T}},
    # nodes::Vector{LumenNode{R}},
    # classes::Vector{S}
) where {R<:Unsigned,T<:AbstractFloat,S,I}
    # root = R(length(nodes) + 1)
    # conj = LumenAtom{R,T}[]

    # for rule in SoleModels.rulebase(m)
    #     empty!(conj)
    #     _conjuncts!(conj, antecedent(rule))
    #     nconj = length(conj)

    #     # atom k sits at first + k - 1, the leaf right after the last atom,
    #     # and the next rule starts right after the leaf
    #     first = R(length(nodes) + 1)
    #     leafid = first + R(nconj)
    #     next = leafid + one(R)

    #     for k in 1:nconj
    #         left = k < nconj ? first + R(k) : leafid
    #         push!(atoms, conj[k])
    #         push!(nodes, LumenNode{R}(left, next, zero(R)))
    #     end

    #     _fillensemble(consequent(rule), atoms, nodes, classes)

    #     # a ⊤ rule always fires: the rules after it are unreachable
    #     nconj == 0 && return root
    # end

    # _fillensemble(SoleModels.defaultconsequent(m), atoms, nodes, classes)
    # return root
end

# the config form, as SolePostHoc has for `AbstractModel`: index and threshold
# types come from the config
@inline LumenEnsemble(
    ::LumenConfig{R,T},
    model::AbstractSoleModel
) where {R<:Unsigned,T<:AbstractFloat} = LumenEnsemble(model, R, T)

function LumenEnsemble(
    model::SoleRandomForest,
    R::Type{<:Unsigned},
    T::Type{<:AbstractFloat}
)
    atoms = LumenAtom{R,T}[]
    nodes = LumenNode{R}[]
    roots = R[]
    # a leaf's class is the levelcode of its outcome (see `_fillensemble`)
    classes = categorical(model.classlabels; levels=model.classlabels)

    rules = listrules(model)

    for r in rules
        # push!(roots, _fillensemble(m, atoms, nodes, classes))
        _fillensemble(r, atoms, nodes, classes)
    end

    # vote = MajorityVote(classes, SoleModels.weighted_aggregation(model))

    # return LumenEnsemble(atoms, nodes, roots, vote)
end

function lumen_shannon(
    config::LumenConfig{R,T},
    model::AbstractSoleModel,
    featurenames::Vector{Symbol},
    feat_idxs::Vector{R},
    classnames::Vector{String},
    class_idxs::Vector{R}
) where {R<:Unsigned,T<:AbstractFloat}
    ensemble = LumenEnsemble(config, model)

    # thrs = ThresholdSpace(ensemble, feat_idxs, class_idxs, config.depth)

    # hi = thrs.nlev
    # lo = ones(R, length(hi))

    # terms = _extract(config, thrs, ensemble, lo, hi)

    # # leaves were minimised in isolation: a term of one leaf may be contained
    # # in, or adjacent to, a term of a neighbouring leaf. Dropping the former
    # # and merging the latter never changes coverage; they are the only
    # # cross-leaf compactions that are safe without re-minimising.
    # foreach(compact!, terms)

    # return decision_set(
    #     terms, featurenames, categorical(classnames), _ruleorder(model, classnames))
end

function lumen_shannon(
    config::LumenConfig{R,T},
    model::AbstractSoleModel,
) where {R<:Unsigned,T<:AbstractFloat}
    featurenames, feat_idxs =
        assign(R, Symbol.(model.featurenames), false)
    classnames, class_idxs =
        assign(R, model.classlabels, true)

    lumen_shannon(
        config, model, featurenames, feat_idxs, classnames, class_idxs)
end

end