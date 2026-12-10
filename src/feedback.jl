"""
    feedback_test(d::AbstractIdData, n = 10; zeroD = true)

Test for the presence of output feedback in the data set `d` (a Granger-causality test).

In open loop, the input is generated independently of the noise acting on the output, and the outputs do not improve a prediction of ``u(t)`` from ``u(t-1), …, u(t-n)``. Under feedback, the input depends on the output. The test compares two linear regressions of each input channel ``u_i(t)``: one on an intercept and the past of all inputs ``u(t-1), …, u(t-n)``, and one in which all outputs ``y(t), y(t-1), …, y(t-n)`` are added as regressors.

For each input channel, the residual sums of squares of the two regressions are compared with an ``F``-test. For all input channels jointly, Wilks' likelihood-ratio statistic with Bartlett's correction is compared with a ``χ^2`` distribution. The degrees of freedom are computed from the ranks of the regressor matrices.

# Arguments
- `d`: Identification data [`iddata`](@ref)
- `n`: The number of lags of the inputs and outputs in the regressions. `n` must be large enough for the past inputs to describe the dynamics of the inputs themselves; otherwise, the past outputs, which depend on the past inputs, improve the prediction of the inputs also in open loop. The result should therefore not change when `n` is increased.
- `zeroD`: If `true`, the plant is assumed to have no direct feedthrough, and the current output ``y(t)`` is included in the regression to detect feedback without delay. If the plant has a direct feedthrough, ``y(t)`` depends on ``u(t)`` also in open loop, and `zeroD = false` must be used, which excludes ``y(t)``. Feedback is then detected only through the past outputs; feedback without delay may still be detected if the outputs are autocorrelated, and the test does not determine the delay of the feedback.

# Returns
A named tuple with the fields
- `p`: The p-value of the joint test for all input channels. A small p-value indicates feedback.
- `statistic`: The likelihood-ratio statistic of the joint test.
- `dof`: The degrees of freedom of the ``χ^2`` distribution of `statistic`.
- `p_channels`: A vector with the p-value of the ``F``-test for each input channel. If the inputs are correlated, feedback to one input channel may also make the outputs informative about another input channel, whose p-value is then small as well.
- `F_channels`: A vector with the ``F``-statistic for each input channel.

Feedback can be detected only through its effect on the noise: if the outputs are predicted exactly by the past inputs, closed-loop data are indistinguishable from open-loop data with colored inputs. The power of the test therefore decreases with the innovation variance of the noise.

The ``F``-tests assume that the innovations of the input given the regressors are normally distributed with constant variance; the joint test additionally relies on a large-sample approximation and requires that the number of samples is large compared with the number of regressors. If the variance of the signals changes over the data set, the false-alarm rate may be considerably larger than the nominal significance level. The signals are centered and scaled to unit standard deviation before the regressions, and an `ArgumentError` is thrown if an input or output channel is constant or if the input channels are not jointly excited.
"""
function feedback_test(d::AbstractIdData, n::Integer = 10; zeroD::Bool = true)
    d isa Union{InputOutputData, InputOutputStateData} || throw(ArgumentError("feedback_test requires time-domain data with inputs and outputs, got $(typeof(d))"))
    n >= 1 || throw(ArgumentError("The number of lags n must be at least 1, got $n"))
    u = time2(input(d))
    y = time2(output(d))
    size(u, 2) == size(y, 2) || throw(ArgumentError("The input and output must have the same number of samples"))
    _feedback_test(_standardize(u, "input"), _standardize(y, "output"), Int(n), zeroD)
end

# Center and scale each channel to unit standard deviation in Float64 arithmetic, so that
# the rank decisions are independent of offsets, scaling and the precision of the data.
function _standardize(x::AbstractMatrix, name)
    x = Float64.(x)
    for i in axes(x, 1)
        xi = @view x[i, :]
        m = maximum(abs, xi)
        isfinite(m) || throw(ArgumentError("The $name channel $i contains non-finite values"))
        m > 0 || throw(ArgumentError("The $name channel $i is constant"))
        xi ./= m # Avoids underflow and overflow in the sum of squares
        xi .-= mean(xi)
        σ = sqrt(sum(abs2, xi) / length(xi))
        σ > 100eps() || throw(ArgumentError("The $name channel $i is constant"))
        xi ./= σ
    end
    x
end

# Residuals of the least-squares fit of U on Φ, and the rank of Φ, from a QR factorization
# with column pivoting.
function _ls_residuals(Φ::Matrix{Float64}, U::Matrix{Float64})
    F = qr(Φ, ColumnNorm())
    R = abs.(diag(F.R))
    r = count(>(maximum(size(Φ)) * eps() * R[1]), R)
    Q = Matrix(F.Q)[:, 1:r]
    U - Q * (Q' * U), r
end

function _feedback_test(u::Matrix{Float64}, y::Matrix{Float64}, n::Int, zeroD::Bool)
    nu, N = size(u)
    t = n+1:N
    Neff = length(t)
    Neff > 0 || throw(ArgumentError("The data set must contain more than n = $n samples"))
    Φ0 = [ones(Neff) reduce(hcat, [u[:, t .- k]' for k in 1:n])]
    Φy = reduce(hcat, [y[:, t .- k]' for k in (zeroD ? (0:n) : (1:n))])
    Φ1 = [Φ0 Φy]
    U = Matrix(u[:, t]')
    E0, r0 = _ls_residuals(Φ0, U)
    E1, r1 = _ls_residuals(Φ1, U)
    q = r1 - r0
    dofE = Neff - r1
    q > 0 || throw(ArgumentError("The outputs add no linearly independent regressors to the past inputs"))
    dofE >= nu || throw(ArgumentError("Too few samples for n = $n; the number of residual degrees of freedom ($dofE) is smaller than the number of input channels ($nu)"))
    rss0 = vec(sum(abs2, E0, dims = 1))
    rss1 = vec(sum(abs2, E1, dims = 1))
    F_channels = ((rss0 .- rss1) ./ q) ./ (rss1 ./ dofE)
    p_channels = ccdf.(FDist(q, dofE), F_channels)
    # The input innovations must not vanish: an input channel that is exactly predicted by the
    # regressors, or a linear combination of input channels that is, makes the test meaningless.
    σE1 = svdvals(E1)
    minimum(σE1) > sqrt(eps()) * opnorm(U) || throw(ArgumentError("The inputs, or a linear combination of the input channels, are predicted exactly by the regressors; the inputs are not sufficiently excited"))
    logΛ = 2 * (sum(log, σE1) - sum(log, svdvals(E0)))
    statistic = -(dofE - (nu - q + 1) / 2) * logΛ
    dof = nu * q
    p = ccdf(Chisq(dof), statistic)
    (; p, statistic, dof, p_channels, F_channels)
end
