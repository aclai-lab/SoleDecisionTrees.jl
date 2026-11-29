using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using InteractiveUtils

@test_nowarn SDT.RandomForestSetup(SDT.Classifier)
InteractiveUtils.@code_warntype SDT.RandomForestSetup(SDT.Classifier)

@test_nowarn SDT.RandomForestSetup(SDT.Regressor)
InteractiveUtils.@code_warntype SDT.RandomForestSetup(SDT.Regressor)

@test_nowarn SDT.RandomForestSetup(SDT.Classifier, SDT.Gini)
InteractiveUtils.@code_warntype SDT.RandomForestSetup(SDT.Classifier, SDT.Gini)

@test_nowarn SDT.RandomForestSetup(SDT.Regressor, SDT.Anova)
InteractiveUtils.@code_warntype SDT.RandomForestSetup(SDT.Regressor, SDT.Anova)

d = SDT.RandomForestSetup(SDT.Classifier, SDT.Gini)
@test d isa SDT.RandomForestSetup{SDT.Gini}
InteractiveUtils.@code_warntype SDT.RandomForestSetup(SDT.Classifier, SDT.Gini)

d = SDT.RandomForestSetup(SDT.Regressor, SDT.Anova)
@test d isa SDT.RandomForestSetup{SDT.Anova}
InteractiveUtils.@code_warntype SDT.RandomForestSetup(SDT.Regressor, SDT.Anova)

@test_nowarn SDT.RandomForestSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0,
    ntrees=10,
    fraction=0.5,
    seed=1
)

InteractiveUtils.@code_warntype SDT.RandomForestSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0,
    ntrees=10,
    fraction=0.5,
    seed=1
)

# ---------------------------------------------------------------------------------------- #
#                                          types                                           #
# ---------------------------------------------------------------------------------------- #
c_setup = SDT.RandomForestSetup(Classifier)
@test c_setup isa SDT.RandomForestSetup{Entropy,Float32}
@test c_setup.dtsetup isa SDT.DecisionTreeSetup{Entropy,Float32}
r_setup = SDT.RandomForestSetup(Regressor)
@test r_setup isa SDT.RandomForestSetup{Anova,Float32}
@test r_setup.dtsetup isa SDT.DecisionTreeSetup{Anova,Float32}

r64_setup = SDT.RandomForestSetup(Regressor; float_resolution=Float64)
@test r64_setup isa SDT.RandomForestSetup{Anova,Float64}
@test r64_setup.dtsetup isa SDT.DecisionTreeSetup{Anova,Float64}

# ---------------------------------------------------------------------------------------- #
#                                         fields                                           #
# ---------------------------------------------------------------------------------------- #
@testset "fields" begin
    # defaults
    s = SDT.RandomForestSetup(SDT.Classifier)
    @test s.ntrees == 100
    @test s.fraction == 0.7
    @test s.seed == 42
    @test s.dtsetup.max_depth == 30
    @test s.dtsetup.min_samples_leaf == 5
    @test s.dtsetup.min_samples_split == 20
    @test s.dtsetup.min_purity_increase == 0.01f0

    # tree keywords are forwarded to the inner DecisionTreeSetup
    s = SDT.RandomForestSetup(
        SDT.Classifier;
        max_depth=8,
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        ntrees=10,
        fraction=0.5,
        seed=1
    )
    @test s.ntrees == 10
    @test s.fraction == 0.5
    @test s.seed == 1
    @test s.dtsetup.max_depth == 8
    @test s.dtsetup.min_samples_leaf == 1
    @test s.dtsetup.min_samples_split == 2
    @test s.dtsetup.min_purity_increase == 0.0f0

    # fraction = 1 and a single tree are both allowed
    @test_nowarn SDT.RandomForestSetup(SDT.Classifier; fraction=1.0, ntrees=1)
end

# ---------------------------------------------------------------------------------------- #
#                                       validation                                         #
# ---------------------------------------------------------------------------------------- #
@testset "validation" begin
    @test_throws AssertionError SDT.RandomForestSetup(SDT.Classifier; max_depth=0)
    @test_throws AssertionError SDT.RandomForestSetup(SDT.Classifier; max_depth=31)
    @test_throws AssertionError SDT.RandomForestSetup(SDT.Classifier; fraction=0.0)
    @test_throws AssertionError SDT.RandomForestSetup(SDT.Classifier; fraction=1.5)
    @test_throws AssertionError SDT.RandomForestSetup(SDT.Classifier; ntrees=0)

    # loss must match the task
    @test_throws Exception SDT.RandomForestSetup(SDT.Classifier, SDT.Anova)
    @test_throws Exception SDT.RandomForestSetup(SDT.Regressor, SDT.Gini)
end

# ---------------------------------------------------------------------------------------- #
#                                        check_loss                                        #
# ---------------------------------------------------------------------------------------- #
@testset "check_loss" begin
    # bare parametric losses get their default parameter, typed as T
    @test SDT.RandomForestSetup(SDT.Classifier, SDT.Tsallis) isa
        SDT.RandomForestSetup{SDT.Tsallis{2.5f0},Float32}
    @test SDT.RandomForestSetup(SDT.Classifier, SDT.Renyi) isa
        SDT.RandomForestSetup{SDT.Renyi{2.5f0},Float32}
    @test SDT.RandomForestSetup(SDT.Regressor, SDT.Tweedie) isa
        SDT.RandomForestSetup{SDT.Tweedie{1.5f0},Float32}

    # explicit parameters are converted to T, in the forest and in the inner tree
    s = SDT.RandomForestSetup(SDT.Regressor, SDT.Tweedie{1.3}; float_resolution=Float64)
    @test s isa SDT.RandomForestSetup{SDT.Tweedie{1.3},Float64}
    @test s.dtsetup isa SDT.DecisionTreeSetup{SDT.Tweedie{1.3},Float64}

    s = SDT.RandomForestSetup(SDT.Classifier, SDT.Tsallis{2})
    @test s isa SDT.RandomForestSetup{SDT.Tsallis{2.0f0},Float32}
    @test s.dtsetup isa SDT.DecisionTreeSetup{SDT.Tsallis{2.0f0},Float32}
end

# ---------------------------------------------------------------------------------------- #
#                                          show                                            #
# ---------------------------------------------------------------------------------------- #
@testset "show" begin
    s = SDT.RandomForestSetup(SDT.Classifier, SDT.Gini; ntrees=10)
    @test sprint(show, s) == "RandomForestSetup{Gini,Float32}(loss=Gini, ntrees=10)"

    txt = sprint(show, MIME"text/plain"(), s)
    @test startswith(txt, "RandomForestSetup{Gini,Float32}")
    for field in ("loss", "ntrees", "fraction", "seed", "max_depth",
                  "min_samples_leaf", "min_samples_split", "min_purity_increase")
        @test occursin(field, txt)
    end
end
