using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

@testset "sort helpers" begin
    # basic sortedness check with index tracking
    X = [4.0, 1.0, 3.0, 2.0, 5.0]
    idxs = collect(1:length(X))
    Xcopy = copy(X)
    idxs_copy = copy(idxs)

    SDT.q_bi_sort!(Xcopy, idxs_copy, 1, length(Xcopy), 0)

    @test Xcopy == sort(X)
    @test idxs_copy == [2, 4, 3, 1, 5]

    # Check a larger example that exercises the recursive partitioning path
    X = [9.0, -1.0, 7.0, 4.0, 6.0, 2.0, 8.0, 3.0, 5.0, 0.0]
    idxs = collect(1:length(X))
    Xcopy = copy(X)
    idxs_copy = copy(idxs)

    SDT.q_bi_sort!(Xcopy, idxs_copy, 1, length(Xcopy), 0)

    @test Xcopy == sort(X)
    @test idxs_copy == sortperm(X)

    # Check that values and indices remain paired correctly
    X = [3.0, 3.0, 1.0, 2.0, 1.0, 2.0]
    idxs = collect(1:length(X))
    Xcopy = copy(X)
    idxs_copy = copy(idxs)

    SDT.q_bi_sort!(Xcopy, idxs_copy, 1, length(Xcopy), 0)

    @test issorted(Xcopy)
    @test Xcopy[1:2] == [1.0, 1.0]
    @test Xcopy[3:4] == [2.0, 2.0]
    @test Xcopy[5:6] == [3.0, 3.0]

    # Verify that the indices still refer to the correct values
    for i in eachindex(Xcopy)
        @test Xcopy[i] == X[idxs_copy[i]]
    end
end