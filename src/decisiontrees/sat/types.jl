# ---------------------------------------------------------------------------- #
#                          exact (SAT-based) strategies                        #
# ---------------------------------------------------------------------------- #
"""
    SATStrategy

Abstract supertype for tree-construction strategies that call a SAT solver,
as opposed to the greedy, loss-driven search behind [`DecisionTreeConfig`](@ref).

A `SATStrategy` fills the same type slot `L` that a loss occupies in
`DecisionGraph{L,R,T}`: it tells [`apply`](@ref) how to walk the fitted graph,
while [`fit`](@ref) itself dispatches on the *config* type, exactly as it
already does for [`DecisionTreeConfig`](@ref).
"""
abstract type SATStrategy end

"""
    SATOptimal <: SATStrategy

Marks a `DecisionGraph` produced by [`SATConfig`](@ref): every internal
node's split and every leaf's label were chosen jointly by a SAT solver, so
that the whole tree is of minimum depth among the trees that classify the
training set without error (Narodytska et al., "Learning Optimal Decision
Trees with SAT", 2018).
"""
struct SATOptimal <: SATStrategy end

"""
    SATHybrid <: SATStrategy

Marks a `DecisionGraph` produced by [`HybridConfig`](@ref): most of the tree
is grown greedily, as in [`DecisionTreeConfig`](@ref), but every branch is
handed off to the exact SAT solver as soon as its region becomes small
enough, giving optimal terminal subtrees at a fraction of the cost of
solving the whole dataset at once.
"""
struct SATHybrid <: SATStrategy end

# ---------------------------------------------------------------------------- #
#                            decoded SAT solution                              #
# ---------------------------------------------------------------------------- #
"""
    DecodedSAT{R,T}

Decoded parameters of a tree found by the SAT solver, read off a satisfying
assignment of the encoding built in [`sat_clauses`](@ref).

Node ids follow the usual complete-binary-tree, breadth-first numbering: the
root is `1`, and the children of node `t` are `2t` and `2t + 1`.

# Fields
- `beta::Dict{R,R}`: internal node id -> selected feature index.
- `alpha::Dict{R,T}`: internal node id -> split threshold.
- `theta::Dict{R,R}`: leaf id -> class index (matching how `y` was encoded).
- `depth::R`: depth of the tree this solution was found at.
- `accuracy::T`: fraction of the training rows classified correctly (`1`
  unless the caller solved a relaxed / best-effort formula).
"""
struct DecodedSAT{R<:Unsigned,T<:AbstractFloat}
    beta::Dict{R,R}
    alpha::Dict{R,T}
    theta::Dict{R,R}
    depth::R
    accuracy::T
end

# ---------------------------------------------------------------------------- #
#                        sat-based decision tree config                        #
# ---------------------------------------------------------------------------- #
"""
    SATConfig{R,T}

Configuration for [`fit`](@ref)ting a provably minimum-depth decision tree
with a SAT solver ([`SATOptimal`](@ref)).

Because the encoding is exponential in `max_depth` (a complete tree of depth
`d` has `2^d` leaves, one Boolean feature-selector per internal node per
feature, and one routing variable per sample per internal node), this is
only practical for small datasets, or as the terminal stage of a
[`HybridConfig`](@ref). Depth is found by iterative deepening: the solver is
asked for a tree of depth `1`, then `2`, and so on, and the first depth that
is satisfiable is returned.

# Fields
- `max_depth::R`: largest depth to try before giving up.
- `silent::Bool`: whether to suppress solver progress messages.
"""
struct SATConfig{R<:Unsigned,T<:AbstractFloat} <: AbstractConfig
    max_depth::R
    silent::Bool

    function SATConfig(;
        max_depth::Int=5,
        internal_resolution::Type=UInt32,
        float_resolution::Type=Float32,
        silent::Bool=true
    )
        @assert 1 ≤ max_depth ≤ 12 "max_depth must be between 1 and 12: " *
            "the SAT encoding is exponential in the depth."
        new{internal_resolution,float_resolution}(
            internal_resolution(max_depth), silent
        )
    end
end

@inline Base.show(io::IO, config::SATConfig{R,T}) where {R,T} =
    print(io, "SATConfig{$R,$T}(max_depth=", config.max_depth, ")")

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::SATConfig{R,T}
) where {R,T}
    println(io, "SATConfig{$R,$T}")
    println(io, "  strategy: :sat_optimal")
    println(io, "  max_depth:", config.max_depth)
    println(io, "  silent:   ", config.silent)
end

# ---------------------------------------------------------------------------- #
#                       hybrid (heuristic + sat) config                        #
# ---------------------------------------------------------------------------- #
"""
    HybridConfig{L,R,T}

Configuration for [`fit`](@ref)ting a tree that grows greedily, in the style
of [`DecisionTreeConfig`](@ref){L}, and calls the SAT solver on any region
whose sample count drops below a `threshold` fraction of the training set,
in the style of [`SATConfig`](@ref) ([`SATHybrid`](@ref)).

This mirrors `satTrees_hybrid` from `SATBasedDecisionTrees.jl`: most splits
come from a fast, greedy loss search, while the small, hard-to-separate
terminal regions --- the ones where a greedy rule is most likely to make an
avoidable mistake --- are solved to optimality.

# Fields
- `heuristic::DecisionTreeConfig{L,R,T}`: config for the greedy stage.
- `threshold::T`: fraction of the training set below which a region switches
  to the SAT solver.
- `sat_max_depth::R`: depth budget handed to the SAT solver for a
  sub-region, measured from that region's own root.
- `silent::Bool`: whether to suppress solver progress messages.
"""
struct HybridConfig{
    L<:ClassificationLoss,
    R<:Unsigned,
    T<:AbstractFloat
} <: AbstractConfig
    heuristic::DecisionTreeConfig{L,R,T}
    threshold::T
    sat_max_depth::R
    silent::Bool

    function HybridConfig(
        heuristic::DecisionTreeConfig{L,R,T};
        threshold::Real=0.015,
        sat_max_depth::Int=5,
        silent::Bool=true
    ) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat}
        @assert 0 < threshold < 1 "threshold must be a fraction of the " *
            "training set, in (0, 1)."
        @assert 1 ≤ sat_max_depth ≤ 12 "sat_max_depth must be between 1 " *
            "and 12: the SAT encoding is exponential in the depth."
        new{L,R,T}(heuristic, T(threshold), R(sat_max_depth), silent)
    end
end

@inline Base.show(io::IO, config::HybridConfig{L,R,T}) where {L,R,T} =
    print(
        io, "HybridConfig{$L,$R,$T}(threshold=", config.threshold,
        ", sat_max_depth=", config.sat_max_depth, ")"
    )

function Base.show(
    io::IO,
    ::MIME"text/plain",
    config::HybridConfig{L,R,T}
) where {L,R,T}
    println(io, "HybridConfig{$L,$R,$T}")
    println(io, "  strategy:     :sat_hybrid")
    println(io, "  threshold:    ", config.threshold)
    println(io, "  sat_max_depth:", config.sat_max_depth)
    println(io, "  silent:       ", config.silent)
    print(io, "  heuristic:    ")
    show(io, MIME"text/plain"(), config.heuristic)
end
