#=============================================================================
    SAT encoding (Narodytska et al., "Learning Optimal Decision Trees
    with SAT", 2018)

    variables
      a[t,j]  node t splits on feature j
      s[i,t]  sample i is routed left at node t
      z[i,l]  sample i is routed to leaf l
      g[l,c]  leaf l is labelled class c

    clauses enforce: exactly one feature per internal node; a routing order
    per feature that is consistent with the feature's own sorted values
    (equal values are routed the same way, and the routing threshold sits
    between the largest value sent left and the smallest sent right);
    that a sample reaches leaf l exactly when it obeys every one of l's
    ancestor constraints; exactly one label per leaf; and that every
    sample's own leaf carries its own class.
=============================================================================#

"""
    sat_clauses(X::Matrix{T}, y::Vector{Int}, nclasses::Int, depth::Int)
        -> (clauses, a, s, z, g)

Build the Boolean formula, as a vector of clauses, whose satisfying
assignments are exactly the depth-`depth` complete binary trees that
classify every row of `X` correctly. Returns the clauses together with the
four SAT-variable arrays, so a satisfying assignment can be decoded
afterwards with [`decode_sat_solution`](@ref).
"""
function sat_clauses(
    X::Matrix{T},
    y::Vector{Int},
    nclasses::Int,
    depth::Int
) where {T<:AbstractFloat}
    nsamples, nfeats = size(X)
    internals = internal_ids(depth)
    leaves = leaf_ids(depth)
    Al, Ar = ancestor_sets(leaves)

    @satvariable(a[internals, 1:nfeats], Bool)
    @satvariable(s[1:nsamples, internals], Bool)
    @satvariable(z[1:nsamples, leaves], Bool)
    @satvariable(g[leaves, 1:nclasses], Bool)

    clauses = BoolExpr[]

    # === internal nodes: exactly one feature, consistent routing =========
    for t in internals
        avars = [a[t, j] for j in 1:nfeats]
        push!(clauses, reduce(∨, avars))
        for i in eachindex(avars), j in (i + 1):length(avars)
            push!(clauses, ¬avars[i] ∨ ¬avars[j])
        end

        for j in 1:nfeats
            order = sortperm(view(X, :, j))
            bt = a[t, j]

            for k in 2:length(order)
                curr, prev = order[k], order[k - 1]
                scurr, sprev = s[curr, t], s[prev, t]

                if X[prev, j] != X[curr, j]
                    # distinct values: the smaller one may go left only if
                    # the larger one does too (routing tracks sorted order)
                    push!(clauses, ¬bt ∨ sprev ∨ ¬scurr)
                else
                    # tied values: must be routed the same way
                    push!(clauses, ¬bt ∨ ¬sprev ∨ scurr)
                    push!(clauses, ¬bt ∨ sprev ∨ ¬scurr)
                end
            end

            if !isempty(order)
                push!(clauses, ¬bt ∨ s[first(order), t])   # smallest -> left
                push!(clauses, ¬bt ∨ ¬s[last(order), t])   # largest  -> right
            end
        end
    end

    # === leaves: routing completeness, one label, correct label ==========
    for l in leaves
        for anc in Al[l], i in 1:nsamples
            push!(clauses, ¬z[i, l] ∨ s[i, anc])
        end
        for anc in Ar[l], i in 1:nsamples
            push!(clauses, ¬z[i, l] ∨ ¬s[i, anc])
        end

        for i in 1:nsamples
            violated = BoolExpr[]
            for anc in Al[l]
                push!(violated, ¬s[i, anc])
            end
            for anc in Ar[l]
                push!(violated, s[i, anc])
            end
            isempty(violated) || push!(clauses, z[i, l] ∨ reduce(∨, violated))
        end

        gvars = [g[l, c] for c in 1:nclasses]
        push!(clauses, reduce(∨, gvars))
        for p in eachindex(gvars), q in (p + 1):length(gvars)
            push!(clauses, ¬gvars[p] ∨ ¬gvars[q])
        end

        for i in 1:nsamples
            push!(clauses, ¬z[i, l] ∨ g[l, y[i]])
        end
    end

    # === every sample reaches exactly one leaf ============================
    for i in 1:nsamples
        zvars = [z[i, l] for l in leaves]
        push!(clauses, reduce(∨, zvars))
        for p in eachindex(zvars), q in (p + 1):length(zvars)
            push!(clauses, ¬zvars[p] ∨ ¬zvars[q])
        end
    end

    return clauses, a, s, z, g
end

"""
    solve_sat_tree(
        X::Matrix{T}, y::Vector{R}, nclasses::R, max_depth::R; silent=true
    ) where {R<:Unsigned,T<:AbstractFloat} -> Union{DecodedSAT{R,T},Nothing}

Iterative-deepening search for a decision tree that classifies every row of
`X` correctly: solve [`sat_clauses`](@ref) at depth `1`, `2`, ..., up to
`max_depth`, and return the first satisfying tree found, decoded into a
[`DecodedSAT`](@ref); `nothing` if no such tree exists by `max_depth`.

`y` is expected to already be encoded as class indices `1:nclasses`, as
produced by [`assign`](@ref) -- the same convention [`DecisionTreeConfig`](@ref)
fits against.
"""
function solve_sat_tree(
    X::Matrix{T},
    y::Vector{R},
    nclasses::R,
    max_depth::R;
    silent::Bool=true
) where {R<:Unsigned,T<:AbstractFloat}
    yi = Int.(y)
    nc = Int(nclasses)

    for depth in 1:Int(max_depth)
        silent || println("[SAT] attempting depth $depth...")

        clauses, a, s, z, g = sat_clauses(X, yi, nc, depth)
        formula = reduce(∧, clauses)

        status = try
            sat!(formula; solver=Z3())
        catch e
            silent || println("[SAT] solver error at depth $depth: $e")
            continue
        end

        if status == :SAT
            silent || println("[SAT] solution found at depth $depth.")
            return decode_sat_solution(a, s, z, g, X, yi, depth, nc, R)
        end

        silent || println("[SAT] no solution at depth $depth.")
    end

    silent || println(
        "[SAT] no tree of depth ≤ $(Int(max_depth)) classifies the data " *
        "exactly."
    )
    return nothing
end
