# ---------------------------------------------------------------------------- #
#                               hypergeometric                                 #
# ---------------------------------------------------------------------------- #
# ported by Poom Chiarawongse <eight1911@gmail.com>

# this is the code for efficient generation
# of hypergeometric random variables ported from numpy.random

# HruaThreshold controls which sampling algorithm is used for generating
# hypergeometric random draws. For small sample sizes, the simpler
# hypothesis-based method is used; for larger samples, the more efficient
# HRUA algorithm is preferred.
const HruaThreshold = 10

# hypergeometric random variables describe the number of "good" items
# obtained when drawing a sample without replacement from a finite
# population that contains both "good" and "bad" items. In other words,
# if a pool has `good` successes and `bad` failures, and we draw
# `sample` items, the number of successes in that sample follows a
# hypergeometric distribution.
#
# in decision-tree training, this is useful for randomized sampling steps
# where we need to subsample observations or candidate splits while
# preserving the original class proportions. Unlike a binomial draw,
# the hypergeometric distribution correctly accounts for the fact that
# items are drawn without replacement, so the pool changes after each draw.
#
# in this context, it is typically not the core split criterion itself.
# instead, it is a helper for stochastic sampling procedures that may
# appear in tree or ensemble-style training.
function hypergeometric(good::Int, bad::Int, sample::UInt16, rng::AbstractRNG)
    # loggam computes the logarithm of the gamma function, i.e. log(Γ(x)).
    # hypergeometric sampler needs log-factorials to evaluate the probability
    # ratios inside the acceptance/rejection step.
    # it avoids explicitly computing very large factorials and improves
    # numerical stability.
    @inline function loggam(x::Real)
        x0 = x
        n = 0
        if (x == 1.0 || x == 2.0)
            return 0.0
        elseif x <= 7.0
            n = Int(floor(7 - x))
            x0 = x + n
        end
        x2 = 1.0 / (x0 * x0)
        xp = 6.2831853071795864769252867665590 # tau
        gl0 = -1.39243221690590e+00
        gl0 = gl0 * x2 + 1.796443723688307e-01
        gl0 = gl0 * x2 - 2.955065359477124e-02
        gl0 = gl0 * x2 + 6.410256410256410e-03
        gl0 = gl0 * x2 - 1.917526917526918e-03
        gl0 = gl0 * x2 + 8.417508417508418e-04
        gl0 = gl0 * x2 - 5.952380952380952e-04
        gl0 = gl0 * x2 + 7.936507936507937e-04
        gl0 = gl0 * x2 - 2.777777777777778e-03
        gl0 = gl0 * x2 + 8.333333333333333e-02
        gl = gl0 / x0 + 0.5 * log(xp) + (x0 - 0.5) * log(x0) - x0
        if x ≤ 7.0
            @inbounds for k in 1:n
                gl -= log(x0 - k)
            end
        end
        return gl
    end

    # hypotesis test
    @inline function hypergeometric_hyp(good::Int, bad::Int, sample::UInt16)
        d1 = bad + good - sample
        d2 = min(bad, good)

        Y = d2
        K = sample
        while Y > 0
            Y -= floor(UInt, rand(rng) + Y / (d1 + K))
            K -= 1
            if K == 0
                break
            end
        end

        Z = d2 - Y

        return good > bad ? sample - Z : Z
    end

    # hrua
    @inline function hypergeometric_hrua(good::Int, bad::Int, sample::UInt16)
        mingoodbad = min(good, bad)
        maxgoodbad = max(good, bad)
        popsize = good + bad
        m = min(sample, popsize - sample)
        d4 = mingoodbad / popsize
        d5 = 1.0 - d4
        d6 = m * d4 + 0.5
        d7 = sqrt((popsize - m) * sample * d4 * d5 / (popsize - 1) + 0.5)
        d8 = 1.7155277699214135 * d7 + 0.8989161620588988
        d9 = floor(UInt, (m + 1) * (mingoodbad + 1) / (popsize + 2))
        d10 = (
            loggam(d9 + 1) +
            loggam(mingoodbad - d9 + 1) +
            loggam(m - d9 + 1) +
            loggam(maxgoodbad - m + d9 + 1)
        )
        d11 = min(m + 1, mingoodbad + 1, floor(UInt, d6 + 16 * d7))

        while true
            X = rand(rng)
            Y = rand(rng)
            W = d6 + d8 * (Y - 0.5) / X

            (W < 0.0 || W ≥ d11) && continue
            Z = floor(Int, W)
            T = d10 - (
                loggam(Z + 1) +
                loggam(mingoodbad - Z + 1) +
                loggam(m - Z + 1) +
                loggam(maxgoodbad - m + Z + 1)
            )
            (X * (4.0 - X) - 3.0) ≤ T && break
            (X * (X - T) ≥ 1) && continue
            (2.0 * log(X) ≤ T) && break
        end

        good > bad && (Z = m - Z)

        return m < sample ? good - Z : Z
    end

    return sample > HruaThreshold ?
        hypergeometric_hrua(good, bad, sample) :
        hypergeometric_hyp(good, bad, sample)
end
