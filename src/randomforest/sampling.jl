# ---------------------------------------------------------------------------------------- #
#                                         sampling                                         #
# ---------------------------------------------------------------------------------------- #
#     SamplingPlan

# What a forest needs to draw the rows of a tree, fixed for a fit: the number of
# rows `nobs`, the size `m` of an unstratified sample, and for stratified sampling the
# rows of each class.
struct SamplingPlan
    nobs::Int
    m::Int
    byclass::Vector{Vector{Int}}
end

function SamplingPlan(setup::RandomForestSetup, nobs::Int, y::AbstractVector)
    ms = setup.frac_samples
    m = ms == 0 ? nobs : ms ≥ 1 ? Int(ms) : max(1, floor(Int, ms * nobs))
    if setup.bootstrap && !setup.replace && isempty(setup.sampsize) && m > nobs
        throw(ArgumentError(
            "max_samples = $m exceeds the $nobs rows, which sampling without " *
            "replacement cannot draw."
        ))
    end

    byclass = Vector{Int}[]
    if setup.bootstrap && !isempty(setup.sampsize)
        nclasses = maximum(y)
        length(setup.sampsize) == nclasses || throw(DimensionMismatch(
            "sampsize has $(length(setup.sampsize)) entries for $nclasses classes."
        ))
        y=y.refs
        byclass = [Any[] for _ in 1:nclasses]
        for (i, c) in enumerate(y)
            push!(byclass[c], i)
        end
        if !setup.replace
            for c in 1:nclasses
                setup.sampsize[c] ≤ length(byclass[c]) || throw(ArgumentError(
                    "sampsize[$c] = $(setup.sampsize[c]) exceeds the " *
                    "$(length(byclass[c])) samples of class $c, which sampling " *
                    "without replacement cannot draw."
                ))
            end
        end
    end

    return SamplingPlan(nobs, m, byclass)
end

# the rows a tree is grown on. a tree's generator draws them first, so `inbag!` can
# replay the draw from the tree's seed alone.
function drawrows(rng::AbstractRNG, setup::RandomForestSetup, plan::SamplingPlan)
    setup.bootstrap || return Vector(1:plan.nobs)

    if !isempty(plan.byclass)
        rows = Int[]
        sizehint!(rows, sum(setup.sampsize))
        for (c, members) in enumerate(plan.byclass)
            k = setup.sampsize[c]
            (k == 0 || isempty(members)) && continue
            if setup.replace
                for _ in 1:k
                    push!(rows, members[rand(rng, 1:length(members))])
                end
            else
                append!(rows, view(members, samplenoreplace(rng, length(members), k)))
            end
        end
        return rows
    end

    return setup.replace ?
        rand(rng, 1:plan.nobs, plan.m) :
        samplenoreplace(rng, plan.nobs, plan.m)
end

# `m` distinct values of `1:n` by a partial Fisher-Yates shuffle
function samplenoreplace(rng::AbstractRNG, n::Int, m::Int)
    v = Vector(1:n)
    @inbounds for k in 1:m
        j = rand(rng, k:n)
        v[k], v[j] = v[j], v[k]
    end
    return resize!(v, m)
end

# mark in `mask` the rows tree `t` was grown on
function inbag!(mask::BitVector, rf::SoleRandomForest, t::Int, plan::SamplingPlan)
    fill!(mask, false)
    rows = drawrows(Random.Xoshiro(rf.seeds[t]), rf.setup, plan)
    @inbounds for r in rows
        mask[r] = true
    end
    return mask
end

@inline treeseeds(setup::RandomForestSetup) =
    rand(Random.Xoshiro(setup.seed), UInt64, setup.ntrees)