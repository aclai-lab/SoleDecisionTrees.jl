# ---------------------------------------------------------------------------- #
#                            solution decoding                                 #
# ---------------------------------------------------------------------------- #
"""
    decode_sat_solution(
        a, s, z, g,
        X::Matrix{T}, y::Vector{Int},
        depth::Int, nclasses::Int,
        ::Type{R}
    ) where {T<:AbstractFloat,R<:Unsigned} -> DecodedSAT{R,T}

Read a satisfying assignment of [`sat_clauses`](@ref) off the SAT-variable
arrays `a`, `s`, `z`, `g` and turn it into a [`DecodedSAT`](@ref): a
feature and threshold per internal node, a class per leaf, and the
resulting training accuracy.
"""
function decode_sat_solution(
    a, s, z, g,
    X::Matrix{T},
    y::Vector{Int},
    depth::Int,
    nclasses::Int,
    ::Type{R}
) where {T<:AbstractFloat,R<:Unsigned}
    nsamples, nfeats = size(X)
    internals = internal_ids(depth)
    leaves = leaf_ids(depth)

    # β: feature selected by each internal node
    beta = Dict{R,R}()
    for t in internals
        for j in 1:nfeats
            if value(a[t, j]) == true
                beta[R(t)] = R(j)
                break
            end
        end
    end

    # α: split threshold of each internal node, the midpoint between the
    # largest value routed left and the smallest value routed right
    alpha = Dict{R,T}()
    for t in internals
        haskey(beta, R(t)) || continue
        j = Int(beta[R(t)])
        order = sortperm(view(X, :, j))

        found = false
        for k in 2:length(order)
            curr, prev = order[k], order[k - 1]
            if value(s[prev, t]) == true && value(s[curr, t]) == false
                alpha[R(t)] = T((X[prev, j] + X[curr, j]) / 2)
                found = true
                break
            end
        end

        if !found && !isempty(order)
            left_vals = [X[idx, j] for idx in order if value(s[idx, t]) == true]
            isempty(left_vals) || (alpha[R(t)] = T(maximum(left_vals)))
        end
    end

    # θ: class label of each leaf
    theta = Dict{R,R}()
    for l in leaves
        for c in 1:nclasses
            if value(g[l, c]) == true
                theta[R(l)] = R(c)
                break
            end
        end
    end

    # training accuracy of the decoded tree, as a sanity check
    correct = 0
    for i in 1:nsamples
        for l in leaves
            if value(z[i, l]) == true
                correct += (get(theta, R(l), zero(R)) == R(y[i])) ? 1 : 0
                break
            end
        end
    end

    return DecodedSAT{R,T}(beta, alpha, theta, R(depth), T(correct / nsamples))
end

# ---------------------------------------------------------------------------- #
#                     decoded solution -> DecisionGraph                        #
# ---------------------------------------------------------------------------- #
"""
    sat_step!(nodes, stack, sol, t, depth_offset, id, parent, side)

Write the single node `t` of decoded solution `sol` into `nodes` under
graph id `id`, and, if it is internal, push its two children onto `stack`
for later processing.

This is the single unit of work shared by [`sat_graph`](@ref) (building a
whole `DecisionGraph` from one [`DecodedSAT`](@ref)) and the hybrid fit in
`decisiontrees/sat/fit.jl` (splicing a `DecodedSAT`'s nodes into a tree
that is otherwise being grown greedily): it writes exactly one vertex,
exactly the way `decisiontrees/fit.jl`'s heuristic loop does for its own
nodes, so that either kind of node can share one `nodes`/`id` counter pair.

`depth_offset` is the depth, in the *enclosing* tree, of the position `sol`
was solved for -- `zero(R)` when `sol` is the whole tree, or the depth of
the region that triggered a SAT sub-solve inside a hybrid fit.
"""
function sat_step!(
    nodes::MetaGraph,
    stack::Vector{<:Tuple},
    sol::DecodedSAT{R,T},
    t::Int,
    depth_offset::R,
    id::R,
    parent::R,
    side::Symbol
) where {R<:Unsigned,T<:AbstractFloat}
    depth = depth_offset + R(floor(Int, log2(t)))

    if haskey(sol.theta, R(t))
        nodes[id] = Node(sol.theta[R(t)], depth, zero(T))
    else
        feature = get(sol.beta, R(t), one(R))
        threshold = get(sol.alpha, R(t), zero(T))
        nodes[id] = Node(feature, threshold, depth, zero(T))

        push!(stack, (sol, 2t + 1, depth_offset, id, :right))
        push!(stack, (sol, 2t, depth_offset, id, :left))
    end

    nodes[parent, id] = side
    return nothing
end

"""
    sat_graph(sol::DecodedSAT{R,T}) where {R,T} -> MetaGraph

Lay a whole [`DecodedSAT`](@ref) out into the same `MetaGraph`
representation [`make_tree_graph`](@ref) and `decisiontrees/fit.jl` build for
a heuristic tree, node ids assigned in the same depth-first, stack-driven
order, so that the existing [`apply`](@ref) walker works unmodified on a
SAT-grown tree.
"""
function sat_graph(sol::DecodedSAT{R,T}) where {R,T}
    nodes = make_tree_graph(R, T)
    stack = Tuple{DecodedSAT{R,T},Int,R,R,Symbol}[(sol, 1, zero(R), one(R), :root)]
    id = zero(R)

    @inbounds while length(stack) > 0
        s, t, depth_offset, parent, side = pop!(stack)
        id += one(R)
        sat_step!(nodes, stack, s, t, depth_offset, id, parent, side)
    end

    return nodes
end
