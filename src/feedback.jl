"""
    feedback_test(d::AbstractIdData, n = 10; zeroD = true)

Test for the presence of output feedback in the data set `d` (a Granger-causality test).

In open loop, the input is generated independently of the noise acting on the output, and the outputs do not improve a prediction of ``u(t)`` from ``u(t-1), …, u(t-n)``. Under feedback, the input depends on the output. The test compares two linear regressions of each input channel ``u_i(t)``: one on an intercept and the past of all inputs ``u(t-1), …, u(t-n)``, and one in which all outputs ``y(t), y(t-1), …, y(t-n)`` are added as regressors.

For each input channel, the residual sums of squares of the two regressions are compared with an ``F``-test. For all input channels jointly, Wilks' likelihood-ratio statistic with Bartlett's correction is compared with a ``χ^2`` distribution. The degrees of freedom are computed from the ranks of the regressor matrices.

# Arguments
- `d`: Identification data [`iddata`](@ref)
- `n`: The number of lags of the inputs and outputs in the regressions. `n` must be large enough for the past inputs to describe the dynamics of the inputs themselves; otherwise, the past outputs, which depend on the past inputs, improve the prediction of the inputs also in open loop. The result should therefore not change when `n` is increased.
- `zeroD`: If `true`, the plant is assumed to have no direct feedthrough, and the current output ``y(t)`` is included in the regression to detect feedback without delay. If the plant has a direct feedthrough, ``y(t)`` depends on ``u(t)`` also in open loop, and `zeroD = false` must be used, which excludes ``y(t)`` and detects only feedback with a delay of at least one sample.

# Returns
A named tuple with the fields
- `p`: The p-value of the joint test for all input channels. A small p-value indicates feedback.
- `statistic`: The likelihood-ratio statistic of the joint test.
- `dof`: The degrees of freedom of the ``χ^2`` distribution of `statistic`.
- `p_channels`: A vector with the p-value of the ``F``-test for each input channel. If the inputs are correlated, feedback to one input channel may also make the outputs informative about another input channel, whose p-value is then small as well.
- `F_channels`: A vector with the ``F``-statistic for each input channel.

Feedback can be detected only through its effect on the noise: if the outputs are predicted exactly by the past inputs, closed-loop data are indistinguishable from open-loop data with colored inputs. The power of the test therefore decreases with the innovation variance of the noise.
"""
function feedback_test(d::AbstractIdData, n::Integer = 10; zeroD::Bool = true)
    n >= 1 || throw(ArgumentError("The number of lags n must be at least 1, got $n"))
    T = float(promote_type(eltype(input(d)), eltype(output(d))))
    u = T.(time2(input(d)))
    y = T.(time2(output(d)))
    nu, N = size(u)
    t = n+1:N
    Neff = length(t)
    Neff > 0 || throw(ArgumentError("The data set must contain more than n = $n samples"))
    Φ0 = [ones(T, Neff) reduce(hcat, [u[:, t .- k]' for k in 1:n])]
    Φy = reduce(hcat, [y[:, t .- k]' for k in (zeroD ? (0:n) : (1:n))])
    Φ1 = [Φ0 Φy]
    U = u[:, t]'
    r0, r1 = rank(Φ0), rank(Φ1)
    q = r1 - r0
    dofE = Neff - r1
    q > 0 || throw(ArgumentError("The outputs add no linearly independent regressors to the past inputs"))
    dofE > 0 || throw(ArgumentError("Too few samples for n = $n; the regression has no residual degrees of freedom"))
    E0 = U - Φ0 * (Φ0 \ U)
    E1 = U - Φ1 * (Φ1 \ U)
    rss0 = vec(sum(abs2, E0, dims = 1))
    rss1 = vec(sum(abs2, E1, dims = 1))
    F_channels = ((rss0 .- rss1) ./ q) ./ (rss1 ./ dofE)
    p_channels = ccdf.(FDist(q, dofE), F_channels)
    logΛ = logdet(Symmetric(E1' * E1)) - logdet(Symmetric(E0' * E0))
    statistic = -(dofE - (nu - q + 1) / 2) * logΛ
    dof = nu * q
    p = ccdf(Chisq(dof), statistic)
    (; p, statistic, dof, p_channels, F_channels)
end
