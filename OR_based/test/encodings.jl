using Test
using OR_based
const ORB = OR_based

# --- Hierarchy ---
@testset "encoding hierarchy" begin
    for C in (Accuracy, Recall, Precision, F1)
        @test C <: ORB.AbstractMetric
        @test C <: ORB.AbstractEncoding
        @test isconcretetype(C)
        @test ORB.metric(C) === C
    end
    @test !(ORB.AbstractMetric <: Accuracy)
    @test Fixed <: ORB.AbstractEncoding
    @test !(Fixed <: ORB.AbstractMetric)
end

# --- Fixed metric ---
@testset "Fixed" begin
    for C in (Accuracy, Recall, Precision, F1), v in (0, 0.5, 0.95, 1)
        F = Fixed(C, v)
        @test F === Fixed{C,Float64(v)}
        @test F <: ORB.AbstractEncoding
        @test ORB.metric(F) === C
    end

    # the target is always Float64: equivalent calls give the same type
    @test Fixed(F1, 1) === Fixed(F1, 1.0) === Fixed(F1, 1 // 1)
    @test Fixed(Recall, 0.5f0) === Fixed(Recall, 0.5)

    @test_throws ArgumentError Fixed(Accuracy, -0.01)
    @test_throws ArgumentError Fixed(Accuracy, 1.01)
    @test_throws ArgumentError Fixed(F1, 2)
    # metrics only, no nested encodings
    @test_throws MethodError Fixed(Fixed(F1, 0.5), 0.3)
    @test_throws MethodError Fixed(Int, 0.5)

    @test ORB.check_target(0.7) === nothing
end

# --- Charnes–Cooper ---
@testset "charnes_cooper" begin
    nk = [2, 3, 5]

    U, nu, f = ORB.charnes_cooper(Precision, nk)
    @test U == ones(3)
    @test nu == zeros(Int, 3)
    @test f == 1

    U, nu, f = ORB.charnes_cooper(F1, nk)
    @test U ≈ [1 / 2, 1 / 3, 1 / 5]
    @test nu == nk
    @test f == 2
end

# --- Loss ---
@testset "loss" begin
    # 6 points, classes 4 + 2: baseline L̂ = 2
    Y = Bool[1 0; 1 0; 1 0; 1 0; 0 1; 0 1]
    # (2.19): (1 - acc)·n/L̂ = ΣL/L̂
    @test ORB.loss(Accuracy, 1.0, Y) == 0
    @test ORB.loss(Accuracy, 1 - 2 / 6, Y) ≈ 1
    @test ORB.loss(Accuracy, 1 - 1 / 6, Y) ≈ 0.5
    for C in (Recall, Precision, F1)
        @test ORB.loss(C, 0.8, Y) ≈ 0.2
    end
    # a single class: L̂ = 0, 1 is used to avoid dividing by zero
    @test ORB.loss(Accuracy, 1.0, fill(true, 4, 1)) == 0
end
