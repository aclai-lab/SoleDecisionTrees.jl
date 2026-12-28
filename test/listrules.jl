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
@test crules isa SDT.RuleSet{<:SDT.Rule{Float32,Int}}
@test !isempty(crules)
@test issorted([r.leaf for r in crules])
@test check_rules(crules, X, apply(ctree, X))
@test all(r -> length(r.conditions) == ctree.graph[r.leaf].depth, crules)
@test crules.featurenames == ctree.featurenames
@test crules.classlabels == ctree.classlabels

rtree = SDT.SoleDecisionTree(SDT.DecisionTreeSetup(Regressor), Xr, yr)
rrules = listrules(rtree)
@test rrules isa SDT.RuleSet{<:SDT.Rule{Float32,Float32}}
@test check_rules(rrules, Xr, apply(rtree, Xr))
@test isempty(rrules.classlabels)

# a tree that is a single leaf gives one rule with no conditions
stump = SDT.SoleDecisionTree(SDT.DecisionTreeSetup(Classifier; min_samples_split=1000), Xdf, y)
srules = listrules(stump)
@test length(srules) == 1
@test isempty(only(srules).conditions)

# ---------------------------------------------------------------------------------------- #
#                                      random forest                                       #
# ---------------------------------------------------------------------------------------- #
cforest = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=10)
frules = SDT.collectrules(cforest)
@test length(frules) == length(cforest.forest)
@test all(
    check_rules(frules[t], X, SDT.apply(SDT.Entropy, cforest.forest[t], X))
    for t in eachindex(frules)
)

rforest = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=5)
@test length(SDT.collectrules(rforest)) == 5

# `listrules` concatenates the rules of the trees, in tree order
@test [r.leaf for r in listrules(cforest)] == [r.leaf for rs in frules for r in rs]
@test length(listrules(rforest)) == sum(length, SDT.collectrules(rforest))

# ---------------------------------------------------------------------------------------- #
#                                        printing                                          #
# ---------------------------------------------------------------------------------------- #
rules_text(rs; kw...) = sprint(show, MIME"text/plain"(), rs; context=IOContext(stdout, kw...))

named = SDT.RuleSet(
    [
        SDT.Rule([SDT.RuleCondition(2, 0.5f0, true), SDT.RuleCondition(1, 1.23456f0, false)], 3, 4),
        SDT.Rule(SDT.RuleCondition{Float32}[], 2, 1)
    ],
    ["a", "b"],
    ["1", "2", "10"]
)
@test rules_text(named) ==
    "RuleSet with 2 rules:\n 1. (b < 0.5) ∧ (a ≥ 1.235) ⇒ 10\n 2. ⊤ ⇒ 2"

# a regression rule prints its rounded value
value = SDT.RuleSet([SDT.Rule(SDT.RuleCondition{Float32}[], 1.23456f0, 1)], ["a"], String[])
@test rules_text(value) == "RuleSet with 1 rule:\n 1. ⊤ ⇒ 1.235"

# a limited display is cut to the screen, an unlimited one is not
frules_flat = listrules(cforest)
@test endswith(
    rules_text(frules_flat; :limit => true, :displaysize => (9, 80)),
    "⋮ ($(length(frules_flat) - 4) more)"
)
@test !occursin("⋮", rules_text(frules_flat; :limit => false))

# integer classes are not in string order: outcomes must still index `classlabels`
yi = [s == "setosa" ? 1 : s == "versicolor" ? 2 : 10 for s in y]
itree = SDT.SoleDecisionTree(SDT.DecisionTreeSetup(Classifier), Xdf, yi)
@test itree.classlabels == ["1", "2", "10"]
@test check_rules(listrules(itree), X, apply(itree, X))

