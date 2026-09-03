using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using InteractiveUtils

@test_nowarn SDT.DecisionTreeConfig(SDT.Classifier)
InteractiveUtils.@code_warntype SDT.DecisionTreeConfig(SDT.Classifier)

@test_nowarn SDT.DecisionTreeConfig(SDT.Regressor)
InteractiveUtils.@code_warntype SDT.DecisionTreeConfig(SDT.Regressor)

@test_nowarn SDT.DecisionTreeConfig(SDT.Classifier, SDT.Gini)
InteractiveUtils.@code_warntype SDT.DecisionTreeConfig(SDT.Classifier, SDT.Gini)

@test_nowarn SDT.DecisionTreeConfig(SDT.Regressor, SDT.Anova)
InteractiveUtils.@code_warntype SDT.DecisionTreeConfig(SDT.Regressor, SDT.Anova)

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Gini)
@test d isa SDT.DecisionTreeConfig{SDT.Gini}
InteractiveUtils.@code_warntype SDT.DecisionTreeConfig(SDT.Classifier, SDT.Gini)

d = SDT.DecisionTreeConfig(SDT.Regressor, SDT.Anova)
InteractiveUtils.@code_warntype SDT.DecisionTreeConfig(SDT.Regressor, SDT.Anova)

@test_nowarn SDT.DecisionTreeConfig(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)

InteractiveUtils.@code_warntype SDT.DecisionTreeConfig(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)