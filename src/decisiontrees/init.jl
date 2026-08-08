gini_impure1(p) = p * (1.0 - p)
gini_impure2(p) = p == 0 ? 0.0 : -p * log(p)

mutable struct GiniState
    numclass::Int
    prior::Vector{Float64}
    aprior::Vector{Float64}     # altered priors
    loss::Matrix{Float64}
    freq::Vector{Float64}       # scratch
    impurity::Function
end

function classifier_init(
    n,
    ydata,
    parms,
    wt
)
    numclass = maximum(Int(ydata[i][1]) for i in 1:n)

    # parms layout (matches R side): prior (numclass), loss (numclass²), split rule
    prior = parms[1:numclass]
    loss  = reshape(parms[numclass+1:numclass+numclass^2], numclass, numclass)
    impurity = parms[numclass + numclass^2 + 1] == 2 ? gini_impure2 : gini_impure1

    # class frequencies
    freq = zeros(numclass)
    twt = 0.0
    for i in 1:n
        freq[Int(ydata[i][1])] += wt[i]
        twt += wt[i]
    end
    freq ./= twt

    # altered priors
    aprior = zeros(numclass)
    temp = 0.0
    prior = copy(prior)
    for i in 1:numclass, j in 1:numclass
        temp      += loss[j, i] * prior[i]
        aprior[i] += loss[j, i] * prior[i]
    end
    for i in 1:numclass
        if freq[i] > 0
            prior[i]  /= freq[i]
            aprior[i] /= temp * freq[i]     # pi_i / n_i
        end
    end

    st = GiniState(numclass, prior, aprior, loss, zeros(numclass), impurity)
    return numclass + 2, st                 # num_resp = numclass + 2
end