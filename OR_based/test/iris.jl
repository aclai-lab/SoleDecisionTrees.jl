# Usage example on iris: every encoding, the fixed metric, property certification and
# the comparison with CART (DecisionTree.jl) at the same depth.

using Test
using OR_based
const ORB = OR_based

import DecisionTree as DT   # `import`: DecisionTree also exports `predict`

using RDatasets
using Random
using Printf

# --- Helpers ---
# macro-averaged metrics
function ir_metrics(ŷ, y)
    cl = unique(y)
    tp(c) = sum((ŷ .== c) .& (y .== c))
    return (acc=sum(ŷ .== y) / length(y),
            rec=sum(tp(c) / sum(y .== c) for c in cl) / length(cl),
            prec=sum(tp(c) / max(sum(ŷ .== c), 1) for c in cl) / length(cl),
            f1=sum(2tp(c) / (sum(y .== c) + sum(ŷ .== c)) for c in cl) / length(cl))
end

nsplit(dt) = count(>(0), dt.feature)

function ir_report(name, dt, t)
    a, b = ir_metrics(predict(dt, Xtr), ytr), ir_metrics(predict(dt, Xte), yte)
    @printf("%-22s split=%d  time=%6.1fs  train acc=%.3f | test acc=%.3f rec=%.3f prec=%.3f F1=%.3f\n",
            name, nsplit(dt), t, a.acc, b.acc, b.rec, b.prec, b.f1)
    return a, b
end

# --- Data ---
iris = dataset("datasets", "iris")
X = Matrix{Float64}(iris[:, 1:4])       # SepalLength, SepalWidth, PetalLength, PetalWidth
y = String.(iris.Species)

# stratified 70/30 split
rng = Xoshiro(42)
tr = reduce(vcat, [shuffle(rng, findall(==(c), y))[1:35] for c in unique(y)])
te = setdiff(1:length(y), tr)
Xtr, ytr, Xte, yte = X[tr, :], y[tr], X[te, :], y[te]

@test size(Xtr) == (105, 4)
@test size(Xte) == (45, 4)
@test all(count(==(c), ytr) == 35 for c in unique(y))

# --- Encodings ---
# Precision and F1 on iris take HiGHS minutes to prove optimal: with time_limit we get the
# best solution found so far, which is a valid tree but can be poor (Precision after 30 s
# reaches ~0.58 train accuracy), so only the solved-to-optimality encodings are held to a level
const IR_LIMIT = Dict(Accuracy => Inf, Recall => Inf, Precision => 30, F1 => 30)

trees = Dict{Any,Any}()
@testset "iris, $C" for C in (Accuracy, Recall, Precision, F1)
    t = @elapsed dt = learn(C, Xtr, ytr; D=2, α=0.01, time_limit=IR_LIMIT[C])
    trees[C] = dt
    a, b = ir_report(string(C), dt, t)

    @test dt isa ORB.ORTree{Float64,String}
    @test Set(predict(dt, X)) ⊆ Set(y)
    @test nsplit(dt) <= 3
    # (2.23d): precision needs every class predicted on training, even in a timed-out tree
    C === Precision && @test Set(predict(dt, Xtr)) == Set(ytr)
    if isinf(IR_LIMIT[C])
        @test a.acc >= 0.9
        @test b.acc >= 0.85
    end
end

@testset "iris, D = 2 optimum" begin
    # with D = 2 the best possible on training is 100/105; classes are balanced (35 each),
    # so macro recall equals accuracy and has the same optimum
    for C in (Accuracy, Recall)
        @test sum(predict(trees[C], Xtr) .== ytr) == 100
    end
end

# --- CART comparison ---
@testset "iris, OCT vs CART" begin
    for D in (1, 2)
        cart = DT.build_tree(ytr, Xtr, 0, D)
        acc_cart = sum(DT.apply_tree(cart, Xtr) .== ytr) / length(ytr)
        acc_oct = sum(predict(learn(Accuracy, Xtr, ytr; D), Xtr) .== ytr) / length(ytr)
        @printf("D=%d  train acc  CART=%.3f  OCT=%.3f\n", D, acc_cart, acc_oct)
        # the optimal tree cannot do worse than the greedy one at the same depth
        @test acc_oct >= acc_cart - 1e-12
    end
end

# --- Fixed metric ---
@testset "iris, fixed metric" begin
    t = @elapsed dt = learn(Fixed(Accuracy, 0.95), Xtr, ytr; D=2)
    a, _ = ir_report("Fixed(Accuracy, 0.95)", dt, t)
    print(dt)
    @test a.acc >= 0.95
    # three classes: at least two splits are needed, and two are enough
    @test nsplit(dt) == 2

    # accuracy 1 is out of reach with D = 2 (timing out with no solution errors too)
    @test_throws ErrorException learn(Fixed(Accuracy, 1.0), Xtr, ytr; D=2, time_limit=60)
    # a low target needs a single split (setosa against the rest)
    @test nsplit(learn(Fixed(Accuracy, 0.6), Xtr, ytr; D=2)) == 1
end

# --- Certification ---
@testset "iris, certification" begin
    # PetalLength < 2.5 ⇒ setosa
    # (PetalWidth > 1.8 ∧ PetalLength > 4.8) ∨ (PetalLength > 5.5) ⇒ virginica
    rules = ["setosa" => [[(3, <, 2.5)]],
             "virginica" => [[(4, >, 1.8), (3, >, 4.8)], [(3, >, 5.5)]]]
    t = @elapsed dt = learn(F1, Xtr, ytr; D=2, α=0.01, rules)
    a, b = ir_report("F1 + regole", dt, t)
    print(dt)
    @test a.acc >= 0.9
    @test b.acc >= 0.9

    # the guarantee holds on the whole space, far from the data too
    Z = rand(Xoshiro(7), 10^6, 4) .* 12 .- 2
    ŷ = predict(dt, Z)
    @test all(ŷ[i] == "setosa" for i in axes(Z, 1) if Z[i, 3] < 2.5)
    @test all(ŷ[i] == "virginica" for i in axes(Z, 1) if (Z[i, 4] > 1.8 && Z[i, 3] > 4.8) || Z[i, 3] > 5.5)
    # and right at the thresholds
    @test predict(dt, [5.0, 3.0, prevfloat(2.5), 0.2]) == "setosa"
    @test predict(dt, [6.0, 3.0, nextfloat(5.5), 0.1]) == "virginica"

    # a rule against the data costs accuracy but is respected
    bad = ["setosa" => [[(4, >, 2.0)]]]
    dt = learn(Accuracy, Xtr, ytr; D=2, rules=bad)
    @test predict(dt, [6.0, 3.0, 5.0, 2.1]) == "setosa"
    @test sum(predict(dt, Xtr) .== ytr) / length(ytr) < 0.95

    # incompatible rules: error
    @test_throws ErrorException learn(Accuracy, Xtr, ytr; D=2, time_limit=60,
        rules=["setosa" => [[(3, <, 3.0)]], "versicolor" => [[(3, <, 2.0)]]])
end
