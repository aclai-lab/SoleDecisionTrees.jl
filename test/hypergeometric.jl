using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using StatsBase: mean

using Random

@testset "hypergeometric" begin
    rng1 = Xoshiro(1234)
    rng2 = Xoshiro(1234)

    # basic sanity checks for both small and large sample cases
    for (good, bad, sample) in [
        (5, 5, UInt16(3)),
        (20, 30, UInt16(8)),
        (50, 50, UInt16(25)),
        (100, 100, UInt16(60)),
    ]
        x1 = SDT.hypergeometric(good, bad, sample, rng1)
        x2 = SDT.hypergeometric(good, bad, sample, rng2)

        @test 0 ≤ x1 ≤ sample
        @test 0 ≤ x2 ≤ sample
        @test x1 == x2
    end

    # check that values stay within the valid support for repeated draws
    rng = Xoshiro(7)
    good, bad, sample = 40, 60, UInt16(20)
    vals = [SDT.hypergeometric(good, bad, sample, rng) for _ in 1:200]

    @test all(0 .<= vals .<= sample)
    @test all(vals .< sample .|| vals .== sample)

    # smoke test for distributional behavior: expected count should be roughly
    # around sample * good / (good + bad)
    expected = sample * good / (good + bad)
    mean_val = mean(vals)
    @test isapprox(mean_val, expected; atol=3.0)
end