using Test
using OR_based
const ORB = OR_based

using Random

# --- Data ---
rng = Xoshiro(1)
# two classes separable with one split
X = rand(rng, 40, 2)
y = ifelse.(X[:, 1] .< 0.5, :a, :b)
# xor: two levels are needed
yxor = ifelse.(xor.(X[:, 1] .< 0.5, X[:, 2] .< 0.5), :p, :q)
# three classes separable with two splits
X3 = rand(rng, 45, 2)
y3 = [x[1] < 0.3 ? :a : x[2] < 0.5 ? :b : :c for x in eachrow(X3)]

const ENCODINGS = (Accuracy, Recall, Precision, F1)
acc(dt, X, y) = sum(predict(dt, X) .== y) / length(y)
nsplit(dt) = count(>(0), dt.feature)

# --- Encodings ---
@testset "encoding $C, separable" for C in ENCODINGS
    for D in (1, 2)
        dt = learn(C, X, y; D, α=0.01)
        @test dt isa ORB.ORTree{Float64,Symbol}
        @test length(dt.feature) == 2^D - 1
        @test length(dt.label) == 2^D
        @test predict(dt, X) == y
        # with α > 0 one split is enough, on the right feature
        @test nsplit(dt) == 1
        @test dt.feature[1] == 1
        @test 0.4 < dt.threshold[1] < 0.6
    end
end

@testset "encoding $C, xor" for C in ENCODINGS
    @test acc(learn(C, X, yxor; D=2), X, yxor) == 1
    @test acc(learn(C, X, yxor; D=1), X, yxor) < 1
end

@testset "encoding $C, three classes" for C in ENCODINGS
    dt = learn(C, X3, y3; D=2, α=0.01)
    @test predict(dt, X3) == y3
    @test nsplit(dt) == 2
    @test Set(dt.label) ⊆ Set(y3)
end

# --- Data types ---
@testset "label types" begin
    for (labels, L) in (([:a, :b], Symbol), (["no", "sì"], String), ([0, 1], Int),
                        ([false, true], Bool), (['x', 'y'], Char), ([1.5, 2.5], Float64))
        yl = ifelse.(X[:, 1] .< 0.5, labels[1], labels[2])
        dt = learn(Accuracy, X, yl; D=1)
        @test dt isa ORB.ORTree{Float64,L}
        @test predict(dt, X) == yl
    end
end

@testset "feature types" begin
    # integer, Float32 and view features: same tree on the data
    Xi = floor.(Int, 1000 .* X)   # x < 0.5 ⇔ floor(1000x) < 500
    @test predict(learn(Accuracy, Xi, y; D=1), Xi) == y
    @test predict(learn(Accuracy, Float32.(X), y; D=1), Float32.(X)) == y
    @test predict(learn(Accuracy, view(X, :, 1:2), y; D=1), X) == y

    # the resolution sets the threshold type, not the data type
    for T in (Float32, Float64)
        dt = learn(F1, X, y; D=1, resolution=T)
        @test dt isa ORB.ORTree{T,Symbol}
        @test predict(dt, X) == y
    end
end

@testset "constant and useless features" begin
    # a constant column and a noise column must not be chosen
    Xc = hcat(fill(3.0, 40), rand(Xoshiro(7), 40), X[:, 1])
    dt = learn(Accuracy, Xc, y; D=1)
    @test dt.feature == [3]
    @test predict(dt, Xc) == y
end

@testset "single class" begin
    y1 = fill(:a, 40)
    dt = learn(Accuracy, X, y1; D=1, α=0.01)
    @test nsplit(dt) == 0
    @test all(==(:a), predict(dt, rand(100, 2)))
end

# --- Parameters ---
# leaf of x, with the same logic as predict
function leafof(tr, x)
    nb, t = length(tr.feature), 1
    while t <= nb
        f = tr.feature[t]
        t = 2t + (f == 0 || x[f] >= tr.threshold[t])
    end
    return t
end

@testset "α" begin
    # large α: no split, the most frequent class is predicted
    yu = [i <= 28 ? :a : :b for i in 1:40]
    dt = learn(Accuracy, X, yu; D=2, α=10)
    @test nsplit(dt) == 0
    @test all(==(:a), predict(dt, X))

    # small α keeps accuracy but drops useless splits
    dt0 = learn(Accuracy, X, y; D=2, α=0)
    dt1 = learn(Accuracy, X, y; D=2, α=0.01)
    @test acc(dt0, X, y) == acc(dt1, X, y) == 1
    @test nsplit(dt1) <= nsplit(dt0)
end

@testset "Nmin" begin
    for Nmin in (1, 5, 12)
        dt = learn(Accuracy, X, yxor; D=2, Nmin)
        counts = Dict{Int,Int}()
        for x in eachrow(X)
            t = leafof(dt, x)
            counts[t] = get(counts, t, 0) + 1
        end
        # every nonempty leaf has at least Nmin points (2.8)
        @test all(≥(Nmin), values(counts))
    end
    # Nmin = 30 out of 40 points: only one leaf can be filled
    @test acc(learn(Accuracy, X, yxor; D=2, Nmin=30), X, yxor) < 1
end

@testset "larger D never lowers the metric" begin
    ynoisy = copy(y3)
    ynoisy[1:6] .= ynoisy[7:12]
    a = [acc(learn(Accuracy, X3, ynoisy; D), X3, ynoisy) for D in 1:3]
    @test issorted(a)
end

@testset "explicit setup and positional rules" begin
    setup = ORSetup(D=1, α=0.01)
    @test predict(learn(Accuracy, X, y, setup), X) == y
    rules = Rule.([:a => [[(1, <, 0.2)]]])
    @test predict(learn(Accuracy, X, y, rules, setup), X) == y
    # wrapper and positional call give the same tree
    dt1 = learn(Accuracy, X, y, rules, setup)
    dt2 = learn(Accuracy, X, y; D=1, α=0.01, rules=[:a => [[(1, <, 0.2)]]])
    @test predict(dt1, X) == predict(dt2, X)
end

@testset "time_limit and silent" begin
    @test predict(learn(Accuracy, X, y; D=1, time_limit=60), X) == y
    @test predict(learn(Accuracy, X, y; D=1, silent=true), X) == y
end

# --- Fixed metric ---
@testset "Fixed($C, v)" for C in ENCODINGS
    # metric 1 reachable with one split: the minimum depth is 1
    dt = learn(Fixed(C, 1.0), X, y; D=2)
    @test predict(dt, X) == y
    @test nsplit(dt) == 1

    # xor: 3 splits are needed to reach 1
    dt = learn(Fixed(C, 1.0), X, yxor; D=2)
    @test predict(dt, X) == yxor
    @test nsplit(dt) == 3

    # target 0 (trivial) for accuracy: no split
    C === Accuracy && @test nsplit(learn(Fixed(C, 0.0), X, y; D=2)) == 0

    # target out of reach with D = 1
    @test_throws ErrorException learn(Fixed(C, 1.0), X, yxor; D=1)
end

@testset "Fixed ignores α" begin
    @test nsplit(learn(Fixed(Accuracy, 1.0), X, y; D=2, α=100)) == 1
end

# --- Infeasible cases ---
@testset "infeasible" begin
    # precision: every class must be predicted, 3 classes do not fit in 2 leaves
    @test_throws ErrorException learn(Precision, X3, y3; D=1)
    # the other encodings accept a class that is never predicted
    for C in (Accuracy, Recall, F1)
        @test_nowarn learn(C, X3, y3; D=1)
    end
    # Nmin too large for two leaves
    @test_throws ErrorException learn(Fixed(Accuracy, 1.0), X, y; D=1, Nmin=25)
end

@testset "data errors" begin
    @test_throws DimensionMismatch learn(Accuracy, X, y[1:10])
    @test_throws ArgumentError learn(Accuracy, X, y; D=0)
    @test_throws ArgumentError learn(Accuracy, X, y; rules=[:a => [[(3, <, 0.5)]]])
    @test_throws ArgumentError learn(Accuracy, X, y; rules=[:z => [[(1, <, 0.5)]]])
    @test_throws MethodError learn(Accuracy, X, y; rules=[:a => [[(1, ≤, 0.5)]]])
    @test_throws MethodError learn(:accuracy, X, y)
    @test_throws MethodError learn(Accuracy, X, y; colore=:rosso)
end
