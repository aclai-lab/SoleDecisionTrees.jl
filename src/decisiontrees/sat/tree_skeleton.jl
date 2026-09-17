# ---------------------------------------------------------------------------- #
#                    complete binary tree skeleton (BFS ids)                   #
# ---------------------------------------------------------------------------- #
# the SAT encoding fixes the tree's *shape* before it fixes its splits: a
# complete binary tree of the depth under test, numbered breadth-first with
# root = 1 and children of node `t` at `2t` (left) and `2t + 1` (right).
# every id below `leaf_start(depth)` is internal, every id from
# `leaf_start(depth)` to `leaf_end(depth)` is a leaf.
#
# node ids stay plain `Int` here: they only ever index into SAT-variable
# arrays and small local `Dict`s, never into `X` or `y`, so there is no
# benefit to carrying the package's `R`/`T` type parameters through this
# file, and doing so would only get in the way of the solver library.

@inline leaf_start(depth::Int) = 2^depth
@inline leaf_end(depth::Int) = 2^(depth + 1) - 1

@inline internal_ids(depth::Int) = collect(1:(leaf_start(depth) - 1))
@inline leaf_ids(depth::Int) = collect(leaf_start(depth):leaf_end(depth))

"""
    ancestor_sets(leaves::Vector{Int}) -> (Al, Ar)

For each leaf `t`, compute the set of internal nodes it descends from on
their *left* branch (`Al[t]`) and on their *right* branch (`Ar[t]`).

Together, `Al[t]` and `Ar[t]` pin down the unique root-to-leaf routing path
for leaf `t`: a sample reaches `t` exactly when it is routed left at every
node in `Al[t]` and right at every node in `Ar[t]`. This lets the SAT
encoding state "sample `i` reaches leaf `t`" purely in terms of the
`s[i, node]` routing variables of `t`'s ancestors.
"""
function ancestor_sets(leaves::Vector{Int})
    Al = Dict{Int,Vector{Int}}()
    Ar = Dict{Int,Vector{Int}}()

    @inbounds for leaf in leaves
        al, ar = Int[], Int[]
        t = leaf
        while t > 1
            parent = t ÷ 2
            t == 2 * parent ? push!(al, parent) : push!(ar, parent)
            t = parent
        end
        Al[leaf] = al
        Ar[leaf] = ar
    end

    return Al, Ar
end
