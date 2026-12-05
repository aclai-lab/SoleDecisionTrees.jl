# Optimality: on small datasets the returned tree must reach exactly the best value
# found by exhaustive enumeration of all possible trees.

using Test
using OR_based
const ORB = OR_based

using Random

# --- Helpers ---
# macro-averaged metrics; nothing if a class is never predicted (precision undefined)
function bf_metric(::Type{Accuracy}, ŷ, y, classes)
    return sum(ŷ .== y) / length(y)
end
function bf_metric(::Type{Recall}, ŷ, y, classes)
    return sum(sum((ŷ .== k) .& (y .== k)) / sum(y .== k) for k in classes) / length(classes)
end
function bf_metric(::Type{Precision}, ŷ, y, classes)
    any(k -> !any(==(k), ŷ), classes) && return nothing
    return sum(sum((ŷ .== k) .& (y .== k)) / sum(ŷ .== k) for k in classes) / length(classes)
end
function bf_metric(::Type{F1}, ŷ, y, classes)
    return sum(2sum((ŷ .== k) .& (y .== k)) / (sum(y .== k) + sum(ŷ .== k)) for k in classes) /
           length(classes)
end

# every partition x_j < v: the values present plus +Inf (which sends everything left)
bf_cuts(X, idx) = [(j, v) for j in axes(X, 2) for v in [unique(X[idx, j]); Inf]]

# best stump (D = 1) for a metric: split and labels of the two leaves
function bf_stump(::Type{C}, X, y) where {C}
    classes = sort(unique(y))
    best = -Inf
    for (j, v) in bf_cuts(X, eachindex(y)), kl in classes, kr in classes
        m = bf_metric(C, ifelse.(X[:, j] .< v, kl, kr), y, classes)
        isnothing(m) || (best = max(best, m))
    end
    return best
end

# most points a stump classifies correctly among points idx
function bf_correct1(X, y, idx)
    isempty(idx) && return 0
    maj(s) = isempty(s) ? 0 : maximum(count(==(k), y[s]) for k in unique(y[s]))
    return maximum(maj(filter(i -> X[i, j] < v, idx)) + maj(filter(i -> X[i, j] >= v, idx))
                   for (j, v) in bf_cuts(X, idx))
end

# optimal accuracy with D = 2: best root, then best stump on each side
function bf_accuracy2(X, y)
    idx = collect(eachindex(y))
    best = maximum(bf_correct1(X, y, filter(i -> X[i, j] < v, idx)) +
                   bf_correct1(X, y, filter(i -> X[i, j] >= v, idx))
                   for (j, v) in bf_cuts(X, idx))
    return best / length(y)
end

metric_of(C, dt, X, y) = bf_metric(C, predict(dt, X), y, sort(unique(y)))

# --- Data ---
# noise: no tree is perfect, so the optimum is not trivial
function noisy(rng, n, K)
    X = round.(rand(rng, n, 2); digits=2)
    y = [rand(rng) < 0.25 ? rand(rng, 1:K) : 1 + (x[1] > 0.4) + (K > 2) * (x[2] > 0.6) for x in eachrow(X)]
    return X, min.(y, K)
end

# --- D = 1 ---
@testset "optimal stump, $C" for C in (Accuracy, Recall, Precision, F1)
    for seed in 1:4, K in (2, 3)
        X, y = noisy(Xoshiro(seed), 24, K)
        best = bf_stump(C, X, y)
        # precision with K = 3 and 2 leaves is infeasible: tested separately
        isfinite(best) || continue
        dt = learn(C, X, y; D=1)
        @test metric_of(C, dt, X, y) ≈ best atol = 1e-6
    end
end

# --- D = 2 ---
@testset "optimal tree D = 2, Accuracy" begin
    for seed in 1:4, K in (2, 3)
        X, y = noisy(Xoshiro(10 + seed), 20, K)
        dt = learn(Accuracy, X, y; D=2)
        @test metric_of(Accuracy, dt, X, y) ≈ bf_accuracy2(X, y) atol = 1e-6
    end
end

@testset "fixed metric = fewest splits" begin
    for seed in 1:3
        X, y = noisy(Xoshiro(20 + seed), 20, 2)
        a1, a2 = bf_stump(Accuracy, X, y), bf_accuracy2(X, y)
        dt = learn(Fixed(Accuracy, a1), X, y; D=2)
        @test count(>(0), dt.feature) <= 1
        @test metric_of(Accuracy, dt, X, y) >= a1 - 1e-6
        if a2 > a1
            # a second level is needed
            dt = learn(Fixed(Accuracy, a2), X, y; D=2)
            @test count(>(0), dt.feature) >= 2
            @test metric_of(Accuracy, dt, X, y) ≈ a2 atol = 1e-6
        end
    end
end

@testset "each encoding optimizes its own metric" begin
    # each tree is the best for its metric, not necessarily for the others
    X, y = noisy(Xoshiro(99), 24, 3)
    trees = Dict(C => learn(C, X, y; D=2) for C in (Accuracy, Recall, F1))
    for C in (Accuracy, Recall, F1), C2 in (Accuracy, Recall, F1)
        @test metric_of(C, trees[C], X, y) >= metric_of(C, trees[C2], X, y) - 1e-6
    end
end
