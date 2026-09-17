# ---------------------------------------------------------------------------- #
#                              input preparation                               #
# ---------------------------------------------------------------------------- #
# SAT-based fits have no loss, so they check dimensions directly rather than
# going through the `check_data(::Type{L}, ...)` methods in
# `decisiontrees/fit.jl`.
function check_data(
    X::Matrix{T},
    y::Vector{R},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {R<:Unsigned,T<:AbstractFloat}
    nobs, nfeats = R.(size(X))
    nclasses = length(classlabels)

    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    @assert nclasses ≥ 2 "need at least two classes to fit a tree."
    check_missing(X, y)

    return nobs, nfeats
end

# ---------------------------------------------------------------------------- #
#                    sat-based decision tree classification fit                #
# ---------------------------------------------------------------------------- #
function fit(
    config::SATConfig{R,T},
    X::Matrix{T},
    y::Vector{R};
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}
) where {R<:Unsigned,T<:AbstractFloat}
    check_data(X, y, vnames, classlabels)

    sol = solve_sat_tree(
        X, y, R(length(classlabels)), config.max_depth; silent=config.silent
    )
    sol === nothing && throw(ArgumentError(
        "no tree of depth ≤ $(config.max_depth) classifies the training " *
        "set exactly; raise `max_depth`, or switch to `HybridConfig` to " *
        "fall back to a greedy split once the SAT solver can't keep up."
    ))

    return DecisionGraph{SATOptimal,R,T}(
        sat_graph(sol), GraphConfig(vnames, classlabels)
    )
end

@inline fit(
    config::SATConfig{R,T},
    X::AbstractMatrix,
    y::AbstractVector{<:CLabel};
    kwargs...
) where {R<:Unsigned,T<:AbstractFloat} = begin
    classlabels, y_coded = assign(R, y)
    fit(
        config,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded;
        classlabels,
        kwargs...
    )
end

@inline fit(
    config::SATConfig{R,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) where {R<:Unsigned,T<:AbstractFloat} = begin
    classlabels, y_coded = assign(R, y)
    fit(config, Matrix{T}(Xdf), y_coded; vnames, classlabels, kwargs...)
end

# ---------------------------------------------------------------------------- #
#                    hybrid (heuristic + sat) classification fit               #
# ---------------------------------------------------------------------------- #
# grows the tree exactly as the heuristic fit in `decisiontrees/fit.jl`
# does -- same buffer, same stack, same `split!` -- except that, just before
# splitting a region, a region smaller than `config.threshold * nobs` is
# handed to the SAT solver first. on success, `sat_step!` splices the
# decoded subtree's nodes into the very same graph and id counter, so a
# hybrid tree costs nothing beyond a heuristic one to walk with `apply`.
# on failure (or above threshold), the region falls through to `split!` as
# usual, exactly as `satTrees_hybrid` falls back to its greedy stage.
function fit(
    config::HybridConfig{L,R,T},
    X::Matrix{T},
    y::Vector{R};
    w::Vector{T}=balance_weights(T, y),
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}
) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat}
    hconfig = config.heuristic
    nobs, nfeats = check_data(L, X, y, vnames, classlabels)
    nclasses = R(length(classlabels))
    sat_threshold = R(max(1, round(Int, Int(nobs) * config.threshold)))

    buffer = ClassificationBuffer{L,R,T}(nobs, nclasses, nfeats)
    nodes, stack, id = init(buffer.node)
    sat_stack = Tuple{DecodedSAT{R,T},Int,R,R,Symbol}[]

    @inbounds while length(stack) > 0 || length(sat_stack) > 0
        if length(sat_stack) > 0
            id += one(R)
            sol, t, depth_offset, parent, side = pop!(sat_stack)
            sat_step!(nodes, sat_stack, sol, t, depth_offset, id, parent, side)
            continue
        end

        buffer.node, parent, side = pop!(stack)
        buffer.node.node_id = id += one(R)

        sol = if length(buffer.node.region) < sat_threshold
            sub_idxs = buffer.idxs[buffer.node.region]
            solve_sat_tree(
                X[sub_idxs, :], y[sub_idxs], nclasses, config.sat_max_depth;
                silent=config.silent
            )
        end

        if sol !== nothing
            sat_step!(nodes, sat_stack, sol, 1, buffer.node.depth, id, parent, side)
        else
            is_node = split!(nodes, hconfig, buffer, X, y, w, classlabels)
            nodes[parent, id] = side

            if is_node
                fork!(buffer.node)
                push!(stack, (buffer.node.r, id, :right))
                push!(stack, (buffer.node.l, id, :left))
            end
        end
    end

    return DecisionGraph{SATHybrid,R,T}(nodes, GraphConfig(vnames, classlabels))
end

@inline fit(
    config::HybridConfig{L,R,T},
    X::AbstractMatrix,
    y::AbstractVector{<:CLabel};
    kwargs...
) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat} = begin
    classlabels, y_coded = assign(R, y)
    fit(
        config,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded;
        classlabels,
        kwargs...
    )
end

@inline fit(
    config::HybridConfig{L,R,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat} = begin
    classlabels, y_coded = assign(R, y)
    fit(config, Matrix{T}(Xdf), y_coded; vnames, classlabels, kwargs...)
end
