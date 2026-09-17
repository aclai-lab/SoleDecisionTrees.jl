using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

# a small, linearly separable toy set: SAT search stays fast, and a
# depth-2 tree is guaranteed to exist so `SATConfig` never has to fail.
X = Float32[
    0.0 0.0
    0.0 1.0
    1.0 0.0
    1.0 1.0
    0.2 0.1
    0.1 0.9
    0.9 0.2
    0.8 0.8
]
y = ["a", "a", "b", "b", "a", "a", "b", "b"]

# ---------------------------------------------------------------------------- #
#                                   configs                                    #
# ---------------------------------------------------------------------------- #
@test_nowarn SDT.SATConfig()
sat_config = SDT.SATConfig(; max_depth=4, silent=true)
@test sat_config isa SDT.SATConfig{UInt32,Float32}
@test_throws AssertionError SDT.SATConfig(; max_depth=0)

heuristic = SDT.DecisionTreeConfig(
    SDT.Classifier, SDT.Entropy;
    min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0
)
@test_nowarn SDT.HybridConfig(heuristic)
hybrid_config = SDT.HybridConfig(heuristic; threshold=0.6, sat_max_depth=4)
@test hybrid_config isa SDT.HybridConfig{SDT.Entropy,UInt32,Float32}
@test_throws AssertionError SDT.HybridConfig(heuristic; threshold=1.5)

# ---------------------------------------------------------------------------- #
#                              SAT-optimal fit                                 #
# ---------------------------------------------------------------------------- #
sat_tree = SDT.fit(sat_config, X, y)
@test sat_tree isa SDT.DecisionGraph{SDT.SATOptimal,UInt32,Float32}

sat_preds = SDT.apply(sat_tree, X)
classlabels, y_coded = SDT.assign(UInt32, y)
@test sat_preds == y_coded  # provably exact on the training set

# ---------------------------------------------------------------------------- #
#                                 hybrid fit                                   #
# ---------------------------------------------------------------------------- #
hybrid_tree = SDT.fit(hybrid_config, X, y)
@test hybrid_tree isa SDT.DecisionGraph{SDT.SATHybrid,UInt32,Float32}
@test_nowarn SDT.apply(hybrid_tree, X)
