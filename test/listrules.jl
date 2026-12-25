using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using RDatasets

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))
X = Matrix{Float32}(Xdf)

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = Matrix{Float32}(select(boston, Not(:MedV)))

# every row satisfies exactly one rule, and its outcome is what `apply` predicts
function check_rules(rules, X, predictions)
    for i in axes(X, 1)
        x = @view X[i, :]
        matching = filter(r -> SDT.holds(r, x), rules)
        length(matching) == 1 || return false
        only(matching).outcome == predictions[i] || return false
    end
    return true
end

# ---------------------------------------------------------------------------------------- #
#                                      decision tree                                       #
# ---------------------------------------------------------------------------------------- #
ctree = SDT.SoleDecisionTree(SDT.DecisionTreeSetup(Classifier), Xdf, y)
crules = listrules(ctree)
@test crules isa Vector{<:SDT.Rule{Float32,Int}}
@test !isempty(crules)
@test issorted([r.leaf for r in crules])
@test check_rules(crules, X, apply(ctree, X))
@test all(r -> length(r.conditions) == ctree.graph[r.leaf].depth, crules)
@test all(r -> r.label == ctree.classlabels[r.outcome], crules)
@test all(
    c -> c.featurename == ctree.featurenames[c.feature],
    (c for r in crules for c in r.conditions)
)

rtree = SDT.SoleDecisionTree(SDT.DecisionTreeSetup(Regressor), Xr, yr)
rrules = listrules(rtree)
@test rrules isa Vector{<:SDT.Rule{Float32,Float32}}
@test check_rules(rrules, Xr, apply(rtree, Xr))
@test all(r -> isempty(r.label), rrules)

# a tree that is a single leaf gives one rule with no conditions
stump = SDT.SoleDecisionTree(SDT.DecisionTreeSetup(Classifier; min_samples_split=1000), Xdf, y)
srules = listrules(stump)
@test length(srules) == 1
@test isempty(only(srules).conditions)

# ---------------------------------------------------------------------------------------- #
#                                      random forest                                       #
# ---------------------------------------------------------------------------------------- #
cforest = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=10)
frules = listrules(cforest)
@test length(frules) == length(cforest.forest)
@test all(
    check_rules(frules[t], X, SDT.apply(SDT.Entropy, cforest.forest[t], X))
    for t in eachindex(frules)
)

rforest = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=5)
@test length(listrules(rforest)) == 5

# ---------------------------------------------------------------------------------------- #
#                                         printing                                         #
# ---------------------------------------------------------------------------------------- #
out = sprint(printrules, ctree)
@test count(==('\n'), out) == length(crules)
@test occursin("setosa", out)
@test occursin("PetalLength", out) || occursin("PetalWidth", out)

@test occursin("# tree 10", sprint(printrules, cforest))
@test occursin("⇒", sprint(show, first(crules)))
@test occursin(first(crules).label, sprint(show, first(crules)))
