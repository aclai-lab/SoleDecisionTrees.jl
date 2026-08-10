# ---------------------------------------------------------------------------- #
#          decision tree evaluation, classification and regression             #
# ---------------------------------------------------------------------------- #
function evaluate(
    config::DecisionTree{Classifier},
    y::Vector{S},
    wt::Vector{T},
    n::Int,
) where {S,T}
    freq = zeros(config.nclass)
    @inbounds for i in 1:n
        freq[y[i]] += wt[i]
    end
    prob = dot(freq, config.prior)

    best = argmax(freq)
    dev = prob - freq[best] * config.prior[best]

    return [best; freq; prob], dev
end

function evaluate(
    ::DecisionTree{Regressor},
    y::Union{Vector{S},SubArray{S,1}},
    wt::Vector{T},
    n::Int,
) where {S,T}
    temp = zero(T)
    twt = zero(T)
    ss = zero(T)

    @inbounds for i in 1:n
        temp = muladd(y[i], wt[i], temp)
        twt  += wt[i]
    end
    mean = temp / twt

    @inbounds for i in 1:n
        d = y[i] - mean
        ss = muladd(d * d, wt[i], ss)
    end

    return [mean], ss
end