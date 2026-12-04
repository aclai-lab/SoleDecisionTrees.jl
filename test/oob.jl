using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using Random
using RDatasets
using DataFrames
using CategoricalArrays

# ---------------------------------------------------------------------------------------- #
#                                          data                                            #
# ---------------------------------------------------------------------------------------- #
iris_df = dataset("datasets", "iris")
y_iris = iris_df.Species
X_iris = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
y_boston = boston.MedV
X_boston = select(boston, Not(:MedV))

# ---------------------------------------------------------------------------------------- #
#                                        out of bag                                        #
# ---------------------------------------------------------------------------------------- #
# @testset "out of bag, classification" begin
    setup = RandomForestSetup(Classifier; ntrees=30, oob_score=true, voting=Hard)
    rf = SoleRandomForest(setup, X_iris, y_iris)

    setup = RandomForestSetup(Classifier; ntrees=30, oob_score=true, voting=Soft)
    rf = SoleRandomForest(setup, X_iris, y_iris)

    setup = RandomForestSetup(Regressor; ntrees=30, oob_score=true)
    rf = SoleRandomForest(setup, X_boston, y_boston)

    setup = RandomForestSetup(Regressor; ntrees=30, oob_score=true)
    rf = SoleRandomForest(setup, X_boston, y_boston)

#     # noob counts the trees whose rows miss each sample
#     yc = last(SDT.assign(y))
#     plan = SDT.SamplingPlan(s, 400, yc)
#     expected = zeros(Int, 400)
#     for t in 1:30
#         rows = SDT.drawrows(Xoshiro(rf.seeds[t]), s, plan)
#         expected .+= .!in.(1:400, Ref(Set(rows)))
#     end
#     @test oob.noob == expected
#     @test 0.25 < sum(oob.noob) / (400 * 30) < 0.45    # ≈ e⁻¹ of the samples

#     covered = oob.noob .> 0
#     @test oob.error ≈ sum(oob.prediction[covered] .!= yc[covered]) / count(covered)
#     @test sum(oob.confusion) == count(covered)
#     @test all(sum(oob.proba[covered, :]; dims=2) .≈ 1)
#     @test oob.error < 0.15
#     @test length(oob.classerror) == 3

#     # recomputed after the fit, the same
#     again = oob_predict(rf, X, y)
#     @test again.proba == oob.proba && again.error == oob.error

#     soft = oob_predict(rf, X, y; voting=:soft)
#     @test soft.voting === :soft && abs(soft.error - oob.error) < 0.05

#     @test SoleRandomForest(csetup(), X, y).oob === nothing
#     @test_throws ArgumentError oob_predict(SoleRandomForest(csetup(bootstrap=false), X, y), X, y)
#     @test_throws ArgumentError oob_predict(rf, X, fill("zz", 400))
# # end

# # @testset "out of bag, regression" begin
#     rf = SoleRandomForest(rsetup(oob_score=true), X, yr)
#     oob = rf.oob
#     @test oob isa OOBRegression{Float32}
#     covered = oob.noob .> 0
#     @test oob.mse ≈ sum(abs2, oob.prediction[covered] .- yr[covered]) / count(covered) rtol=1e-4
#     @test all(isnan, oob.prediction[.!covered])
#     @test 0.8 < oob.rsq < 1
#     @test oob_predict(rf, X, yr).mse == oob.mse
# # end

# # ---------------------------------------------------------------------------------------- #
# #                                         accuracy                                         #
# # ---------------------------------------------------------------------------------------- #
# @testset "accuracy on real data" begin
#     rf = SoleRandomForest(RandomForestSetup(Classifier; oob_score=true), X_iris, y_iris)
#     @test rf.oob.error < 0.08

#     rfr = SoleRandomForest(RandomForestSetup(Regressor; oob_score=true), X_boston, y_boston)
#     @test rfr.oob.rsq > 0.8
# end
