using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

@test_nowarn SDT.DecisionTreeConfig(SDT.Classifier)
@code_warntype SDT.DecisionTreeConfig(SDT.Classifier)

@test_nowarn SDT.DecisionTreeConfig(SDT.Regressor)
@code_warntype SDT.DecisionTreeConfig(SDT.Regressor)

@test_nowarn SDT.DecisionTreeConfig(SDT.Gini)
@code_warntype SDT.DecisionTreeConfig(SDT.Gini)

@test_nowarn SDT.DecisionTreeConfig(SDT.Anova)
@code_warntype SDT.DecisionTreeConfig(SDT.Anova)

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Gini)
@test d isa SDT.DecisionTreeConfig{SDT.Gini}
@code_warntype SDT.DecisionTreeConfig(SDT.Classifier, SDT.Gini)

d = SDT.DecisionTreeConfig(SDT.Anova)
@code_warntype SDT.DecisionTreeConfig(SDT.Anova)

@test_nowarn SDT.DecisionTreeConfig(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)

@code_warntype SDT.DecisionTreeConfig(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)