"""
Optimal Classification Trees (Bertsimas & Dunn) as MILO, with the encodings from M. Perrotta's
thesis: metric to optimize, fixed metric and certification of DNF properties.

    dt = learn(F1, X, y; D=2)
    dt = learn(Fixed(Accuracy, 0.95), X, y)
    dt = learn(F1, X, y; rules=[:c => [[(1, <, 0.1), (2, >, 0.9)]]])
    predict(dt, X)
"""
module OR_based

using JuMP, HiGHS

export learn, predict, ORSetup, Rule
export Accuracy, Recall, Precision, F1, Fixed

# --- Encodings ---
abstract type AbstractEncoding end
abstract type AbstractMetric <: AbstractEncoding end

struct Accuracy <: AbstractMetric end    # (2.20)
struct Recall <: AbstractMetric end      # (2.22)
struct Precision <: AbstractMetric end   # (2.23)
struct F1 <: AbstractMetric end          # (2.24)

"""`Fixed(M, M̄)`: variant (2.25), fewest splits with metric `M` ≥ `M̄`."""
struct Fixed{M<:AbstractMetric,V} <: AbstractEncoding end
Fixed(::Type{M}, v::Real) where {M<:AbstractMetric} = (check_target(v); Fixed{M,Float64(v)})

metric(::Type{M}) where {M<:AbstractMetric} = M
metric(::Type{Fixed{M,V}}) where {M,V} = M

# --- Setup ---
abstract type AbstractORSetup end

struct ORSetup{T<:AbstractFloat,O} <: AbstractORSetup
    D::Int
    Nmin::Int
    α::T
    time_limit::T
    silent::Bool
    optimizer::O

    function ORSetup(;
        D::Integer=2,
        Nmin::Integer=1,
        α::Real=0.0,
        time_limit::Real=Inf,
        silent::Bool=true,
        optimizer=HiGHS.Optimizer,
        resolution::Type{<:AbstractFloat}=Float64
    )
        check_params(D, Nmin, α, time_limit)
        new{resolution,typeof(optimizer)}(D, Nmin, α, time_limit, silent, optimizer)
    end
end

# --- Rules ---
"""Literal `x_j < θ` (`lt = true`) or `x_j > θ` (`lt = false`), θ on the original scale."""
struct Literal{T<:AbstractFloat}
    j::Int
    lt::Bool
    θ::T
end
Literal(j::Integer, ::typeof(<), θ::Real) = Literal(Int(j), true, float(θ))
Literal(j::Integer, ::typeof(>), θ::Real) = Literal(Int(j), false, float(θ))

"""
Property `DNF ⇒ ŷ = class` (2.53)–(2.56). Built from `class => DNF`, where the DNF is a
vector of conjunctions and each conjunction a vector of literals `(j, <, θ)` or `(j, >, θ)`.
"""
struct Rule{L,T<:AbstractFloat}
    class::L
    dnf::Vector{Vector{Literal{T}}}
end
Rule(r::Pair) = Rule(r.first, [[Literal(l...) for l in q] for q in r.second])
Rule(r::Rule) = r

# --- Tree ---
abstract type AbstractORTree end

"""
Complete binary tree, nodes numbered breadth-first.
`feature[t] == 0`: node `t` does not split and every point goes right.
"""
struct ORTree{T<:AbstractFloat,L} <: AbstractORTree
    feature::Vector{Int}
    threshold::Vector{T}
    label::Vector{L}
end

function predict(tr::ORTree, x::AbstractVector)
    nb, t = length(tr.feature), 1
    while t <= nb
        f = tr.feature[t]
        t = 2t + (f == 0 || x[f] >= tr.threshold[t])
    end
    return tr.label[t-nb]
end

function predict(tr::ORTree{T,L}, X::AbstractMatrix) where {T,L}
    ŷ = Vector{L}(undef, size(X, 1))
    @inbounds for i in axes(X, 1)
        ŷ[i] = predict(tr, view(X, i, :))
    end
    return ŷ
end

function Base.show(io::IO, tr::ORTree)
    nb = length(tr.feature)
    function rec(t, ind)
        t > nb && return println(io, ind, "→ ", tr.label[t-nb])
        f = tr.feature[t]
        f == 0 && return rec(2t + 1, ind)
        θ = round(tr.threshold[t]; sigdigits=4)
        println(io, ind, "x", f, " < ", θ)
        rec(2t, ind * "  ")
        println(io, ind, "x", f, " ≥ ", θ)
        rec(2t + 1, ind * "  ")
    end
    rec(1, "")
end

# --- Checks ---
function check_params(D::Integer, Nmin::Integer, α::Real, time_limit::Real)
    D >= 1 || throw(ArgumentError("D = $D, must be ≥ 1"))
    Nmin >= 0 || throw(ArgumentError("Nmin = $Nmin, must be ≥ 0"))
    α >= 0 || throw(ArgumentError("α = $α, must be ≥ 0"))
    time_limit > 0 || throw(ArgumentError("time_limit = $time_limit, must be > 0"))
    return nothing
end

function check_target(v::Real)
    0 <= v <= 1 || throw(ArgumentError("fixed metric $v outside [0, 1]"))
    return nothing
end

function check_args(X::AbstractMatrix, y::AbstractVector, rules::AbstractVector{<:Rule})
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X has $n rows, y has $(length(y)) elements"))
    for r in rules
        r.class in y || throw(ArgumentError("rule class $(r.class) does not appear in y"))
        for q in r.dnf, l in q
            1 <= l.j <= p || throw(ArgumentError("feature $(l.j) outside 1:$p"))
        end
    end
    return nothing
end

# --- Utils ---
# ancestors of leaf t whose left (AL) and right (AR) branch the path follows
function ancestors(t::Int)
    AL, AR = Int[], Int[]
    while t > 1
        push!(iseven(t) ? AL : AR, t ÷ 2)
        t ÷= 2
    end
    return AL, AR
end

# features scaled to [0,1], with min and span to map back to the original scale
function normalize(X::AbstractMatrix, ::Type{T}) where {T<:AbstractFloat}
    n, p = size(X)
    Xn, lo, span = Matrix{T}(undef, n, p), Vector{T}(undef, p), Vector{T}(undef, p)
    @inbounds for j in 1:p
        a, b = extrema(view(X, :, j))
        lo[j], span[j] = a, a == b ? one(T) : b - a
        for i in 1:n
            Xn[i, j] = (X[i, j] - lo[j]) / span[j]
        end
    end
    return Xn, lo, span
end

# smallest nonzero gap between adjacent values of each feature (2.2)
function min_gaps(Xn::Matrix{T}) where {T<:AbstractFloat}
    n, p = size(Xn)
    ϵ, buf = ones(T, p), Vector{T}(undef, n)
    @inbounds for j in 1:p
        sort!(copyto!(buf, view(Xn, :, j)); alg=QuickSort)   # in place: the default allocates scratch
        for i in 2:n
            g = buf[i] - buf[i-1]
            0 < g < ϵ[j] && (ϵ[j] = g)
        end
    end
    return ϵ
end

# --- Metric constraints ---
# number of class-k points in leaf t (2.12)
N(z, Y::Matrix{Bool}, k::Int, t::Int) = sum(z[i, t] for i in axes(Y, 1) if Y[i, k])

function score!(::Type{Accuracy}, model::Model, z, c, Y::Matrix{Bool}, TL::UnitRange{Int})
    n, K = size(Y)
    @variable(model, L[TL] >= 0)
    @constraint(model, [k in 1:K, t in TL], L[t] >= sum(z[:, t]) - N(z, Y, k, t) - n * (1 - c[k, t]))  # (2.15)
    # (2.16) dropped: with (2.15) it forces every leaf to predict its majority class, which
    # contradicts rules imposing a minority class; minimizing already pushes L down to (2.15)
    return 1 - sum(L) / n
end

function score!(::Type{Recall}, model::Model, z, c, Y::Matrix{Bool}, TL::UnitRange{Int})
    n, K = size(Y)
    nk = vec(sum(Y; dims=1))
    # r = N·c linearized; continuous is enough: binary c and integer N make it integral
    @variable(model, 0 <= r[1:K, TL] <= n)
    @constraint(model, [k in 1:K, t in TL], r[k, t] <= n * c[k, t])                         # (2.22b)
    @constraint(model, [k in 1:K, t in TL], r[k, t] <= N(z, Y, k, t))                       # (2.22c)
    @constraint(model, [k in 1:K, t in TL], r[k, t] >= N(z, Y, k, t) - n * (1 - c[k, t]))   # (2.22e)
    return sum(sum(r[k, :]) / nk[k] for k in 1:K) / K
end

# Charnes–Cooper: bound of u_k and v_ik, n_k term in (2.24d), numerator factor
charnes_cooper(::Type{Precision}, nk::Vector{Int}) = (ones(length(nk)), zeros(Int, length(nk)), 1)
charnes_cooper(::Type{F1}, nk::Vector{Int}) = (1 ./ nk, nk, 2)

# e_ik = [x_i predicted k], u_k = 1/denominator, v_ik = e_ik·u_k linearized
function score!(::Type{M}, model::Model, z, c, Y::Matrix{Bool}, TL::UnitRange{Int}) where {M<:Union{Precision,F1}}
    n, K = size(Y)
    U, nu, f = charnes_cooper(M, vec(sum(Y; dims=1)))
    @variable(model, e[1:n, 1:K], Bin)
    @variable(model, 0 <= u[k in 1:K] <= U[k])
    @variable(model, 0 <= v[i in 1:n, k in 1:K] <= U[k])
    @constraint(model, [i in 1:n], sum(e[i, :]) == 1)                                       # (2.23b)
    @constraint(model, [i in 1:n, k in 1:K, t in TL], e[i, k] >= z[i, t] + c[k, t] - 1)    # (2.23c)
    @constraint(model, [k in 1:K], nu[k] * u[k] + sum(v[:, k]) == 1)                        # (2.23d)/(2.24d)
    @constraint(model, [i in 1:n, k in 1:K], v[i, k] <= u[k])
    @constraint(model, [i in 1:n, k in 1:K], v[i, k] <= U[k] * e[i, k])
    @constraint(model, [i in 1:n, k in 1:K], v[i, k] >= u[k] - U[k] * (1 - e[i, k]))
    return f * sum(v[i, k] for i in 1:n, k in 1:K if Y[i, k]) / K
end

# --- Objective ---
# error normalized by the baseline L̂ (2.19) for accuracy, 1 - metric for the others
function loss(::Type{Accuracy}, score, Y::Matrix{Bool})
    n = size(Y, 1)
    return n / max(n - maximum(sum(Y; dims=1)), 1) * (1 - score)
end
loss(::Type{<:AbstractMetric}, score, ::Matrix{Bool}) = 1 - score

objective!(::Type{M}, model::Model, score, d, Y::Matrix{Bool}, α::Real) where {M<:AbstractMetric} =
    @objective(model, Min, loss(M, score, Y) + α * sum(d))

function objective!(::Type{Fixed{M,V}}, model::Model, score, d, ::Matrix{Bool}, ::Real) where {M,V}
    @constraint(model, score >= V)   # (2.25b)
    @objective(model, Min, sum(d))   # (2.25a)
end

# --- Learn ---
"""
    learn(encoding, X, y; rules=(), D=2, Nmin=1, α=0.0, time_limit=Inf, silent=true, optimizer, resolution)
    learn(encoding, X, y, [rules,] setup::ORSetup)

`encoding` ∈ `Accuracy`, `Recall`, `Precision`, `F1` (macro-averaged metrics), or
`Fixed(M, M̄)` for the fixed-metric variant. `rules`: properties to certify, see [`Rule`](@ref).
"""
function learn(
    ::Type{C},
    X::AbstractMatrix{<:Real},
    y::AbstractVector,
    rules::AbstractVector{<:Rule},
    setup::ORSetup{T}
) where {C<:AbstractEncoding,T}
    check_args(X, y, rules)
    n, p = size(X)
    D, Nmin = setup.D, setup.Nmin

    Xn, lo, span = normalize(X, T)
    ϵ = min_gaps(Xn)
    ϵmax = maximum(ϵ)
    classes = sort(unique(y))
    K = length(classes)
    Y = [y[i] == classes[k] for i in 1:n, k in 1:K]    # (1 + Y_ik) / 2

    TB, TL = Base.OneTo(2^D - 1), (2^D):(2^(D+1)-1)
    A = Dict(t => ancestors(t) for t in TL)

    model = Model(setup.optimizer)
    setup.silent && set_silent(model)
    set_time_limit_sec(model, setup.time_limit)

    # structural constraints
    @variable(model, a[1:p, TB], Bin)
    @variable(model, 0 <= b[TB] <= 1)
    @variable(model, d[TB], Bin)
    @variable(model, z[1:n, TL], Bin)
    @variable(model, l[TL], Bin)
    @variable(model, c[1:K, TL], Bin)
    @constraint(model, [t in TB], sum(a[:, t]) == d[t])                       # (2.3)
    @constraint(model, [t in TB], b[t] <= d[t])                               # (2.4)
    @constraint(model, [t in TB; t > 1], d[t] <= d[t÷2])                      # (2.6)
    @constraint(model, [i in 1:n, t in TL], z[i, t] <= l[t])                  # (2.7)
    @constraint(model, [t in TL], sum(z[:, t]) >= Nmin * l[t])                # (2.8)
    @constraint(model, [i in 1:n], sum(z[i, :]) == 1)                         # (2.9)
    for t in TL, i in 1:n
        AL, AR = A[t]
        @constraint(model, [m in AL], sum(a[j, m] * (Xn[i, j] + ϵ[j]) for j in 1:p) <=
            b[m] + (1 + ϵmax) * (1 - z[i, t]))      # (2.10)
        @constraint(model, [m in AR], sum(a[j, m] * Xn[i, j] for j in 1:p) >=
            b[m] - (1 - z[i, t]))                   # (2.11)
    end
    @constraint(model, [t in TL; !isempty(A[t][1])], l[t] <= d[maximum(A[t][1])])  # (2.18)
    # (2.33) instead of (2.14): empty leaves get a class too, so the tree is total
    # (the optimum is unchanged: an empty leaf adds nothing to any metric)
    @constraint(model, [t in TL], sum(c[:, t]) == 1)

    score = score!(metric(C), model, z, c, Y, TL)
    objective!(C, model, score, d, Y, setup.α)

    # certification (2.53)–(2.56): for each rule and each of its conjunctions q
    cuts = Tuple{Matrix{VariableRef},Int,T}[]   # (w, λ, θ) of the `<` literals, for decoding
    for r in rules
        k = findfirst(==(r.class), classes)
        for q in r.dnf
            w = @variable(model, [1:length(q), TB], Bin)
            for (λ, lit) in enumerate(q)
                θ̂ = (lit.θ - lo[lit.j]) / span[lit.j]                         # (2.28)
                @constraint(model, [m in TB], w[λ, m] <= a[lit.j, m])         # (2.53)
                if lit.lt
                    @constraint(model, [m in TB], b[m] >= θ̂ * w[λ, m])                # (2.54)
                    push!(cuts, (w, λ, T(lit.θ, RoundUp)))   # rounded up: never below θ
                else
                    @constraint(model, [m in TB], b[m] <= 1 - (1 - θ̂) * w[λ, m])      # (2.55)
                end
            end
            # A_λ(t) (2.43): right ancestors for `<`, left ones for `>`
            @constraint(model, [t in TL], c[k, t] +
                sum(w[λ, m] for (λ, lit) in enumerate(q) for m in A[t][1+lit.lt]) >= 1)  # (2.56)
        end
    end

    optimize!(model)
    primal_status(model) == FEASIBLE_POINT ||
        error("no tree found: $(termination_status(model))")

    feature = [something(findfirst(j -> value(a[j, t]) > 0.5, 1:p), 0) for t in TB]
    # threshold lowered by ϵ/2 (left points have margin ϵ, (2.10)), so a point with x = b
    # stays right despite rounding and solver tolerances; never below the θ of the `<`
    # literals the node excludes (2.54), so certification stays exact
    thr(t, f) = max(lo[f] + (value(b[t]) - ϵ[f] / 2) * span[f],
        maximum((θ for (w, λ, θ) in cuts if value(w[λ, t]) > 0.5); init=typemin(T)))
    threshold = T[f == 0 ? 0 : thr(t, f) for (t, f) in zip(TB, feature)]
    label = [classes[argmax(k -> value(c[k, t]), 1:K)] for t in TL]
    return ORTree(feature, threshold, label)
end

@inline learn(C, X, y, setup::ORSetup) = learn(C, X, y, Rule[], setup)
@inline learn(C, X, y; rules=(), kwargs...) = learn(C, X, y, Rule[Rule(r) for r in rules], ORSetup(; kwargs...))

end
