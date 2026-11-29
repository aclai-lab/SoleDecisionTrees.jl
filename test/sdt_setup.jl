using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using InteractiveUtils

@test_nowarn SDT.DecisionTreeSetup(SDT.Classifier)
InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(SDT.Classifier)

@test_nowarn SDT.DecisionTreeSetup(SDT.Regressor)
InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(SDT.Regressor)

@test_nowarn SDT.DecisionTreeSetup(SDT.Classifier, SDT.Gini)
InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(SDT.Classifier, SDT.Gini)

@test_nowarn SDT.DecisionTreeSetup(SDT.Regressor, SDT.Anova)
InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(SDT.Regressor, SDT.Anova)

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Gini)
@test d isa SDT.DecisionTreeSetup{SDT.Gini}
InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(SDT.Classifier, SDT.Gini)

d = SDT.DecisionTreeSetup(SDT.Regressor, SDT.Anova)
InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(SDT.Regressor, SDT.Anova)

@test_nowarn SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)

InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)

# ---------------------------------------------------------------------------------------- #
#                                          types                                           #
# ---------------------------------------------------------------------------------------- #
c_setup = SDT.DecisionTreeSetup(Classifier)
@test c_setup isa SDT.DecisionTreeSetup{Entropy,Float32}
r_setup = SDT.DecisionTreeSetup(Regressor)
@test r_setup isa SDT.DecisionTreeSetup{Anova,Float32}

# ---------------------------------------------------------------------------------------- #
#                                        check_loss                                        #
# ---------------------------------------------------------------------------------------- #
@testset "check_loss" begin
    # bare parametric losses get their default parameter, typed as T
    @test SDT.check_loss(SDT.Tsallis, Float32) === SDT.Tsallis{2.5f0}
    @test SDT.check_loss(SDT.Renyi, Float32) === SDT.Renyi{2.5f0}
    @test SDT.check_loss(SDT.Tweedie, Float32) === SDT.Tweedie{1.5f0}
    @test SDT.check_loss(SDT.Tsallis, Float64) === SDT.Tsallis{2.5}

    # explicit parameters are converted to T
    @test SDT.check_loss(SDT.Tsallis{2}, Float32) === SDT.Tsallis{2.0f0}
    @test SDT.check_loss(SDT.Renyi{0.5}, Float32) === SDT.Renyi{0.5f0}
    @test SDT.check_loss(SDT.Tweedie{1.2}, Float64) === SDT.Tweedie{1.2}
    @test SDT.check_loss(SDT.Tsallis(3), Float64) === SDT.Tsallis{3.0}

    # non-parametric losses pass through unchanged
    @test SDT.check_loss(SDT.Gini, Float32) === SDT.Gini
    @test SDT.check_loss(SDT.Entropy, Float64) === SDT.Entropy
    @test SDT.check_loss(SDT.Anova, Float32) === SDT.Anova

    # result type is inferred concretely
    @test (@inferred SDT.check_loss(SDT.Tsallis{2}, Float32)) === SDT.Tsallis{2.0f0}
    @test (@inferred SDT.check_loss(SDT.Gini, Float32)) === SDT.Gini

    # wired through DecisionTreeSetup
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis) isa
        SDT.DecisionTreeSetup{SDT.Tsallis{2.5f0},Float32}
    @test SDT.DecisionTreeSetup(
        SDT.Regressor, SDT.Tweedie{1.3}; float_resolution=Float64
    ) isa SDT.DecisionTreeSetup{SDT.Tweedie{1.3},Float64}
end
