using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

function run_tests(list)
    println("\n" * ("#"^50))
    for test in list
        println("TEST: $test")
        include(test)
    end
end

println("Julia version: ", VERSION)

test_suites = [
    ("Sort Helpers", ["sort.jl"]),
    ("SoleDecisionTree", ["soledecisiontree.jl"]),
    ("SoleRandomForest", ["solerandomforest.jl"]),
    ("Decision Tree Structures", ["data_structures.jl"]),
    ("Loss", ["loss.jl"]),
    ("Regression", ["regression.jl"]),
    ("Apply", ["benchmark_apply.jl"]),
    ("List Rules", ["listrules.jl"]),
    ("Max Features", ["max_features.jl"]),
    ("Weights", ["weigths.jl"]),
    ("SDT vs DT", ["dt_breiman.jl"]),
    ("SRF vs DT", ["rf_breiman.jl"]),
    ("SolePostHoc Ext", ["soleposthoc_ext.jl"]),
]

@testset "SoleDecisionTrees.jl" begin
    for ts in eachindex(test_suites)
        name = test_suites[ts][1]
        list = test_suites[ts][2]
        let
            @testset "$name" begin
                run_tests(list)
            end
        end
    end
    println()
end
