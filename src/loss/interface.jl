# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
abstract type LossFunction end
abstract type ClassificationLoss <: LossFunction end
abstract type RegressionLoss <: LossFunction end

"""
    Gini <: ClassificationLoss

Gini impurity, `1 - Σₖ pₖ²`, the default splitting rule of CART.

Cheap — no transcendental functions — and in practice almost indistinguishable
from [`Entropy`](@ref) in accuracy. Prefer it when fit time matters.
"""
struct Gini <: ClassificationLoss end

"""
    Entropy <: ClassificationLoss

Shannon entropy, `-Σₖ pₖ log pₖ`, the splitting rule of C4.5 and ID3.

Slightly more expensive than [`Gini`](@ref) — one logarithm per class per
candidate split — and marginally more inclined to produce balanced trees.
"""
struct Entropy <: ClassificationLoss end

"""
    ZeroOne <: ClassificationLoss

Misclassification rate, `1 - maxₖ pₖ`.

Included for completeness. It is a poor *splitting* rule: it is piecewise linear
in the class proportions, so it frequently sees no improvement from a split that
nonetheless makes both children purer, and it therefore grows deep, erratic
trees. Use it to evaluate a tree, not to grow one.
"""
struct ZeroOne <: ClassificationLoss end

"""
    Twoing <: ClassificationLoss

Breiman's twoing rule: at each node, choose the split that best separates the
classes into two *superclasses*, scoring

    (w_l·w_r / w²) · (Σₖ |p_{k,l} - p_{k,r}|)² / 4

Unlike Gini and entropy this looks at the two sides' distributions jointly
rather than summing a per-side impurity, which makes it markedly better at
finding splits that isolate a group of classes at once. It tends to produce more
balanced, more interpretable trees on problems with many classes.

Because the score is not an additive impurity, the improvement used for the
`min_purity_increase` stopping rule is measured on the Gini scale, so that the
parameter keeps a single meaning across every rule in the package.
"""
struct Twoing <: ClassificationLoss end

"""
    Hellinger <: ClassificationLoss

Hellinger distance between the class-conditional distributions of the two
branches (Cieslak & Chawla, 2008).

Its defining property is *skew insensitivity*: the score normalises each class
by that class's own total, so it does not degrade as the class ratio becomes
extreme. On strongly imbalanced problems it routinely beats Gini and entropy,
which are pulled towards the majority class.

Two-class problems only — the distance is defined between a pair of
distributions and has no canonical multiclass form. Fitting it to more than two
classes throws an `ArgumentError` rather than returning a meaningless tree.
"""
struct Hellinger <: ClassificationLoss end

"""
    DKM <: ClassificationLoss

The Dietterich–Kearns–Mansour impurity, `2√(p(1-p))`.

Provably yields smaller trees than Gini or entropy for the same training
accuracy, and like [`Hellinger`](@ref) it is less sensitive to class imbalance.
Two-class problems only.
"""
struct DKM <: ClassificationLoss end

# ---------------------------------------------------------------------------- #
#                                  structs                                     #
# ---------------------------------------------------------------------------- #
# weighted per-class counts, plus their running total
mutable struct ClassCounts{T}
    nc::Vector{T}
    n::T
end

ClassCounts{T}(nclasses::R) where {R<:Unsigned, T<:AbstractFloat} =
    ClassCounts{T}(zeros(T, nclasses), zero(T))

ClassCounts(nc::Vector{T}) where {T<:AbstractFloat} =
    ClassCounts{T}(nc, sum(nc))

# @inline weight(s::ClassCounts) = s.n
# @inline nclasses(s::ClassCounts) = length(s.nc)

# @inline function reset!(s::ClassCounts{T}) where {T}
#     fill!(s.nc, zero(T))
#     s.n = zero(T)
#     return s
# end

# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
# targettype(::ClassificationLoss, ::Type{R}, ::Type{T}) where {R,T} = R
# targettype(::RegressionLoss, ::Type{R}, ::Type{T}) where {R,T} = T

# isbinaryonly(::Union{Hellinger,DKM}) = true