# Certification: the property must hold on the whole input space, not only on the
# training points. Checked on a dense grid reaching outside the data range, on random
# points, and on values exactly equal to the thresholds.

using Test
using OR_based
const ORB = OR_based

using Random

# --- Helpers ---
const GRID = vec([[u, v] for u in -0.5:0.01:1.5, v in -0.5:0.01:1.5])
const RANDPTS = [4 .* rand(Xoshiro(3), 2) .- 1.5 for _ in 1:20_000]

# does the rule's DNF hold at x?
holds(r::Rule, x) = any(all(l.lt ? x[l.j] < l.θ : x[l.j] > l.θ for l in q) for q in r.dnf)

# points on the rule thresholds and right next to them, where a one-ulp error shows
function edge_points(rules)
    θs = unique(l.θ for r in rules for q in r.dnf for l in q)
    vals = unique([θs; prevfloat.(θs); nextfloat.(θs); 0.0; 0.5; 1.0])
    return vec([[u, v] for u in vals, v in vals])
end

function certified(dt, rules)
    rs = Rule.(rules)
    pts = [GRID; RANDPTS; edge_points(rs)]
    return all(predict(dt, x) == r.class for r in rs for x in pts if holds(r, x))
end

acc(dt, X, y) = sum(predict(dt, X) .== y) / length(y)

# --- Data ---
rng = Xoshiro(1)
X = rand(rng, 40, 2)
y = ifelse.(X[:, 1] .< 0.5, :a, :b)

# --- Single literal ---
@testset "single literal" begin
    for rules in ([:a => [[(1, <, 0.3)]]],      # consistent with the data
                  [:b => [[(1, >, 0.7)]]],      # consistent with the data
                  [:b => [[(2, <, 0.2)]]],      # contradicts the data: accuracy drops
                  [:a => [[(2, >, 0.9)]]])
        dt = learn(Accuracy, X, y; D=2, rules)
        @test certified(dt, rules)
    end
    # a rule consistent with the data costs nothing
    @test acc(learn(Accuracy, X, y; D=1, rules=[:a => [[(1, <, 0.3)]]]), X, y) == 1
    # one that contradicts them does
    @test acc(learn(Accuracy, X, y; D=1, rules=[:b => [[(2, <, 0.2)]]]), X, y) < 1
end

# --- Conjunctions ---
@testset "conjunctions" begin
    for rules in ([:b => [[(1, <, 0.4), (2, <, 0.3)]]],             # only <
                  [:a => [[(1, >, 0.6), (2, >, 0.7)]]],             # only >
                  [:b => [[(1, <, 0.4), (2, >, 0.8)]]],             # mixed
                  [:b => [[(1, >, 0.1), (1, <, 0.3)]]],             # interval
                  [:a => [[(1, >, 0.6), (1, <, 0.8), (2, >, 0.5)]]])
        @test certified(learn(Accuracy, X, y; D=2, rules), rules)
    end
end

# --- DNF ---
@testset "DNF" begin
    rules = [:a => [[(1, <, 0.3)], [(1, <, 0.6), (2, >, 0.8)]]]
    @test certified(learn(Accuracy, X, y; D=2, rules), rules)

    rules = [:b => [[(2, <, 0.1)], [(2, >, 0.9)], [(1, >, 0.45), (1, <, 0.55)]]]
    @test certified(learn(Accuracy, X, y; D=2, rules), rules)

    # several rules with different classes and disjoint boxes
    rules = [:a => [[(1, <, 0.2)]], :b => [[(1, >, 0.8)], [(1, >, 0.5), (2, <, 0.05)]]]
    dt = learn(Accuracy, X, y; D=2, rules)
    @test certified(dt, rules)
    @test acc(dt, X, y) == 1
end

# --- All encodings ---
@testset "certification with $C" for C in (Accuracy, Recall, Precision, F1,
                                           Fixed(Accuracy, 0.8), Fixed(F1, 0.8))
    rules = [:a => [[(1, <, 0.3)], [(1, <, 0.6), (2, >, 0.8)]], :b => [[(2, <, 0.1), (1, >, 0.7)]]]
    @test certified(learn(C, X, y; D=2, rules), rules)
end

@testset "certification with resolution $T" for T in (Float32, Float64)
    # thresholds not exactly representable: rounding must not break the guarantee
    rules = [:a => [[(1, <, 0.3)], [(1, <, 0.6), (2, >, 0.7)]], :b => [[(1, >, 0.9)]]]
    dt = learn(Accuracy, X, y; D=2, rules, resolution=T)
    @test dt isa ORB.ORTree{T,Symbol}
    @test certified(dt, rules)
end

@testset "certification on other scales" begin
    # features in large, shifted units: thresholds are written on the original scale
    Xs = hcat(1000 .+ 500 .* X[:, 1], -3 .+ 0.01 .* X[:, 2])
    rules = [:a => [[(1, <, 1150.0)]], :b => [[(2, <, -2.999), (1, >, 1300.0)]]]
    dt = learn(Accuracy, Xs, y; D=2, rules)
    @test predict(dt, [1149.999, -2.0]) == :a
    @test predict(dt, [1300.001, -3.5]) == :b
    pts = [[1000 + 1000rand(rng) - 250, -3 + 0.02rand(rng) - 0.005] for _ in 1:20_000]
    @test all(predict(dt, x) == r.class for r in Rule.(rules) for x in pts if holds(r, x))
end

# --- Thresholds outside the data ---
@testset "thresholds outside the range" begin
    # θ below the minimum: the region holds no data, but the guarantee still applies
    rules = [:b => [[(1, <, -0.2)]]]
    dt = learn(Accuracy, X, y; D=2, rules)
    @test certified(dt, rules)
    @test predict(dt, [-0.3, 0.5]) == :b

    # θ above the maximum: all data satisfy the rule, only :a is predicted
    rules = [:a => [[(1, <, 5.0)]]]
    dt = learn(Accuracy, X, y; D=2, rules)
    @test certified(dt, rules)
    @test all(==(:a), predict(dt, X))
end

# --- Incompatible rules ---
@testset "incompatible rules" begin
    # overlapping boxes with different classes
    @test_throws ErrorException learn(Accuracy, X, y; rules=[:a => [[(1, <, 0.5)]], :b => [[(1, <, 0.4)]]])
    @test_throws ErrorException learn(Accuracy, X, y; rules=[:a => [[(1, >, 0.2), (2, <, 0.5)]], :b => [[(2, <, 0.3)]]])
    # D too small for three distinct regions
    X3 = rand(rng, 30, 1)
    y3 = [x < 0.3 ? :a : x < 0.7 ? :b : :c for x in X3[:, 1]]
    rules = [:a => [[(1, <, 0.2)]], :b => [[(1, >, 0.4), (1, <, 0.6)]], :c => [[(1, >, 0.8)]]]
    @test_throws ErrorException learn(Accuracy, X3, y3; D=1, rules)
    dt = learn(Accuracy, X3, y3; D=2, rules)
    @test certified(dt, rules)   # points have 2 coordinates, the tree uses only the first
    @test all(predict(dt, [x]) == :a for x in -1:0.001:0.199)
    @test all(predict(dt, [x]) == :b for x in 0.401:0.001:0.599)
    @test all(predict(dt, [x]) == :c for x in 0.801:0.001:2)
    # same class, overlapping boxes: no conflict
    @test_nowarn learn(Accuracy, X, y; rules=[:a => [[(1, <, 0.3)]], :a => [[(1, <, 0.4)]]])
end
