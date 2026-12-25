# ---------------------------------------------------------------------------------------- #
# Tests for ext/SolePostHocExt.jl: Lumen rule extraction straight from the tree graphs.
#
# 1. Same model, two routes. Every fitted graph is also rebuilt as the equivalent
#    SoleModels tree (`SM.Branch`/`SM.ConstantModel`), which goes through SolePostHoc's
#    own `_fillensemble` recursion. The extension must give exactly the same
#    `LumenAtom`s, `LumenNode`s and roots, and the same decision set.
# 2. Each decision set must predict what its model predicts, on every training row.
# 3. SoleDecisionTrees vs DecisionTree.jl: a DecisionTree.jl tree fitted under the same
#    stopping rules, converted with `solemodel`, goes through Lumen too. The two trees
#    are not identical (equally good splits may be chosen differently), so only their
#    agreement is checked.
#
# `SoleModels.apply` on a `DecisionSet` is broken upstream (`get_instance` undefined),
# so the rules are evaluated here by `ds_predict`.
# ---------------------------------------------------------------------------------------- #
using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using SolePostHoc
const LU = SolePostHoc.Lumen
using SolePostHoc.Lumen: LumenConfig, LumenEnsemble, lumen_shannon

using SoleModels
const SM = SoleModels
const SL = SoleModels.SoleLogics
const SD = SoleModels.SoleData

using DecisionTree
const DT = DecisionTree

using CategoricalArrays
using RDatasets
using DataFrames

const EXT = Base.get_extension(SDT, :SolePostHocExt)

# ---------------------------------------------------------------------------------------- #
#                                         helpers                                          #
# ---------------------------------------------------------------------------------------- #
# The SoleModels tree of a fitted graph, read with the same adjacency layout as `apply`
# (see docs/src/graph.md): a split `[parent, left, right]` becomes
# `V[feature] < threshold` with `left` as its positive consequent, a leaf `[parent]` a
# `ConstantModel` of its class.
function graph_to_solemodel(tree, classes, v::Int=1)
    node = tree[v]
    adj = tree.graph.fadjlist[v]
    length(adj) == 1 && return SM.ConstantModel(classes[Int(node.outcome)])

    cond = SD.ScalarCondition(SD.VariableValue(node.feature), <, node.threshold)
    return SM.Branch(
        SL.Atom(cond),
        graph_to_solemodel(tree, classes, adj[2]),
        graph_to_solemodel(tree, classes, adj[3]),
    )
end

graphs(d::SoleDecisionTree) = [d.graph]
graphs(rf::SoleRandomForest) = rf.forest

# The SoleModels ensemble of a model. Ties are broken by the extension's own rule
# (`First`, as `apply` does), so the two routes vote the same.
function to_solemodel(m)
    cv = categorical(m.classlabels; levels=m.classlabels)
    classes = [cv[c] for c in eachindex(cv)]
    return SM.DecisionEnsemble([graph_to_solemodel(g, classes) for g in graphs(m)],
        EXT._firstvote)
end

# atoms compared field by field: a leaf's empty atom has a `NaN` threshold, which `==`
# never matches
sameatoms(a, b) = length(a) == length(b) && all(zip(a, b)) do (x, y)
    x.feat == y.feat && x.op == y.op && isequal(x.thr, y.thr)
end

# the class of each row of `X` under decision set `ds`; a row covered by no rule, or by
# rules of different classes, gets a `"?"` entry, which never matches a label
holds(a::SL.Atom, x) = (c = SL.value(a);
    SD.test_operator(c)(x[SD.i_variable(SD.feature(c))], SD.threshold(c)))
holds(f::SL.LeftmostConjunctiveForm, x) = all(g -> holds(g, x), SL.children(f))
holds(f::SL.LeftmostDisjunctiveForm, x) = any(g -> holds(g, x), SL.children(f))

function ds_predict(ds, X::AbstractMatrix)
    rs = SM.rules(ds)
    return map(axes(X, 1)) do i
        x = @view X[i, :]
        hits = unique(string(SM.outcome(SM.consequent(r))) for r in rs
            if holds(SM.antecedent(r), x))
        length(hits) == 1 ? only(hits) : "?" * join(hits, ",")
    end
end

# ---------------------------------------------------------------------------------------- #
#                                           data                                           #
# ---------------------------------------------------------------------------------------- #
const R = UInt32
const T = Float32
cfg = LumenConfig()

iris = dataset("datasets", "iris")
Xdf = select(iris, Not(:Species))
X = Matrix{T}(Xdf)
y = String.(iris.Species)
featurenames = String.(names(Xdf))

# DecisionTree.jl defaults, so both libraries grow full trees under the same rules
full = (; loss=Gini, min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0)

models = [
    "tree, defaults"   => SoleDecisionTree(Classifier, X, y; featurenames),
    "tree, full depth" => SoleDecisionTree(Classifier, X, y; featurenames, full...),
    "forest, 10 trees" => SoleRandomForest(Classifier, X, y; featurenames, ntrees=10),
    "forest, 25 trees, full depth" =>
        SoleRandomForest(Classifier, X, y; featurenames, ntrees=25, full...),
]

# ---------------------------------------------------------------------------------------- #
#                                          tests                                           #
# ---------------------------------------------------------------------------------------- #
@testset "SolePostHocExt" begin
    @test !isnothing(EXT)

    @testset "graph vs SoleModels: $name" for (name, m) in models
        sm = to_solemodel(m)

        # the compiled arrays are the same, slot by slot
        e_sdt = LumenEnsemble(cfg, m)
        e_sm = LumenEnsemble(cfg, sm)
        @test e_sdt.roots == e_sm.roots
        @test e_sdt.nodes == e_sm.nodes
        @test sameatoms(e_sdt.atoms, e_sm.atoms)

        # and so is the decision set, given the same names
        fnames, fidxs = LU.assign(R, Symbol.(m.featurenames), false)
        cnames, cidxs = LU.assign(R, m.classlabels, false)
        ds_sdt = lumen_shannon(cfg, m, fnames, fidxs, cnames, cidxs)
        ds_sm = lumen_shannon(cfg, sm, fnames, fidxs, cnames, cidxs)
        @test string(ds_sdt) == string(ds_sm)

        # the 2-argument form names features and classes from the model
        @test string(lumen_shannon(cfg, m)) == string(ds_sdt)

        # the rules predict what the model predicts, ties included
        @test ds_predict(ds_sdt, X) == m.classlabels[SDT.apply(m, X)]
    end

    @testset "SoleDecisionTrees vs DecisionTree.jl" begin
        sdt = SoleDecisionTree(Classifier, X, y; featurenames, full...)
        ds_sdt = lumen_shannon(cfg, sdt)

        yc = categorical(y)
        dt = DT.build_tree(yc, X, 0, -1, 1, 2, 0.0)
        dt_sm = SM.solemodel(DT.wrap(dt, (featurenames=Symbol.(featurenames),)))
        ds_dt = lumen_shannon(cfg, dt_sm)

        # each decision set reproduces its own tree
        p_sdt = ds_predict(ds_sdt, X)
        p_dt = ds_predict(ds_dt, X)
        @test p_sdt == sdt.classlabels[SDT.apply(sdt, X)]
        @test p_dt == string.(DT.apply_tree(dt, X))

        # both trees fit iris almost perfectly, so the two rule sets mostly agree
        @test count(p_sdt .== p_dt) / length(y) ≥ 0.95
        @test count(p_sdt .== y) == count(p_dt .== y)
    end
end
