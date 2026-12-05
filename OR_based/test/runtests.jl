using Test
using OR_based
const ORB = OR_based

function run_tests(list)
    println("\n" * ("#"^50))
    for test in list
        println("TEST: $test")
        include(test)
    end
end

println("Julia version: ", VERSION)

test_suites = [
    ("Setup", ["setup.jl"]),
    ("Encodings", ["encodings.jl"]),
    ("Rules", ["rules.jl"]),
    ("Tree", ["tree.jl"]),
    ("Utils", ["utils.jl"]),
    ("Learn", ["learn.jl"]),
    ("Optimality", ["optimality.jl"]),
    ("Certification", ["certification.jl"]),
    ("Iris", ["iris.jl"]),
]

@testset "OR_based.jl" begin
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
