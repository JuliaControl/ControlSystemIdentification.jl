using ControlSystemIdentification, Test, Random, Statistics, LinearAlgebra

# First-order plant x⁺ = 0.9x + u, y = x + v, with the input
# u(t) = -L y(t - delay) + r(t), and colored reference or input r.
function simulate_feedback(; N = 5000, L = 0.5, delay = 0, σv = 0.3, a_r = 0.0, D = 0.0, umean = 0.0, ymean = 0.0)
    w = randn(N)
    r = similar(w)
    r[1] = w[1]
    for k in 2:N
        r[k] = a_r * r[k-1] + w[k]
    end
    v = σv * randn(N)
    u = zeros(N)
    y = zeros(N)
    x = 0.0
    for k in 1:N
        yfb = k - delay >= 1 ? (delay == 0 ? x + v[k] : y[k-delay]) : 0.0
        u[k] = -L * yfb + r[k]
        y[k] = x + D * u[k] + v[k]
        x = 0.9x + u[k]
    end
    iddata(y' .+ ymean, u' .+ umean, 1)
end

@testset "SISO" begin
    Random.seed!(0)
    res = feedback_test(simulate_feedback(L = 0.5))
    @test res.p < 1e-6
    @test length(res.p_channels) == 1
    @test res.p_channels[1] < 1e-6
    @test res.dof == 11 # y(t), …, y(t-10)

    res = feedback_test(simulate_feedback(L = 0.5, delay = 1))
    @test res.p < 1e-6

    # Open loop, white and colored inputs
    @test feedback_test(simulate_feedback(L = 0.0)).p > 1e-3
    @test feedback_test(simulate_feedback(L = 0.0, a_r = 0.95)).p > 1e-3
    # Feedback with a colored reference
    @test feedback_test(simulate_feedback(L = 0.5, a_r = 0.95)).p < 1e-6

    # Nonzero means in open loop
    @test feedback_test(simulate_feedback(L = 0.0, umean = 1, ymean = 4)).p > 1e-3

    # Direct feedthrough in open loop: y(t) depends on u(t), and y(t) must be excluded
    d = simulate_feedback(L = 0.0, D = 1.0)
    @test feedback_test(d).p < 1e-6
    res = feedback_test(d; zeroD = false)
    @test res.p > 1e-3
    @test res.dof == 10

    # The joint test and the F-test agree approximately for a single input
    res = feedback_test(simulate_feedback(L = 0.05, N = 2000))
    @test log(res.p) ≈ log(res.p_channels[1]) rtol = 0.2

    # Noise-free plant y(t) = u(t-1): the outputs add a single linearly independent regressor
    u = randn(1, 1000)
    y = [0 u[:, 1:end-1]]
    res = feedback_test(iddata(y, u, 1))
    @test res.dof == 1
    @test all(isfinite, res.F_channels)

    @test_throws ArgumentError feedback_test(simulate_feedback(), 0)
    @test_throws ArgumentError feedback_test(simulate_feedback(N = 20), 10)
end

@testset "MIMO" begin
    Random.seed!(1)
    N = 5000
    # Two plants x₁⁺ = 0.9x₁ + u₁, x₂⁺ = 0.8x₂ + u₁ + u₂. The input u₁ is an AR(1) process,
    # and u₂ is correlated with u₁ and computed by feedback from y₁.
    function simulate_mimo(L)
        c = zeros(N)
        for k in 2:N
            c[k] = 0.9c[k-1] + randn()
        end
        u = zeros(2, N)
        y = zeros(2, N)
        x = zeros(2)
        for k in 1:N
            y[:, k] = x + 0.3randn(2)
            u[1, k] = c[k]
            u[2, k] = -L * y[1, k] + 0.5c[k] + randn()
            x = [0.9x[1] + u[1, k], 0.8x[2] + u[1, k] + u[2, k]]
        end
        iddata(y, u, 1)
    end

    res = feedback_test(simulate_mimo(0.5))
    @test res.p < 1e-6
    @test res.p_channels[1] > 1e-3
    @test res.p_channels[2] < 1e-6
    @test res.dof == 2 * 2 * 11

    res = feedback_test(simulate_mimo(0.0))
    @test res.p > 1e-3
    @test all(>(1e-3), res.p_channels)
end

@testset "Independent computation of the statistics" begin
    # Rectangular MIMO case with nu = 2, ny = 3, n = 2; the statistics are computed
    # with explicit loops, normal equations and determinants.
    Random.seed!(2)
    N, nu, ny, n = 400, 2, 3, 2
    u = randn(nu, N)
    y = randn(ny, N) .+ 0.3 .* [u[1:1, :]; u[2:2, :]; u[1:1, :]]
    res = feedback_test(iddata(y, u, 1), n)
    zs(x) = (x .- mean(x, dims = 2)) ./ std(x, dims = 2, corrected = false)
    us, ys = zs(u), zs(y)
    rows0 = [[1.0; [us[i, k-l] for l in 1:n for i in 1:nu]] for k in n+1:N]
    rows1 = [[r; [ys[i, k-l] for l in 0:n for i in 1:ny]] for (r, k) in zip(rows0, n+1:N)]
    X0 = reduce(vcat, permutedims.(rows0))
    X1 = reduce(vcat, permutedims.(rows1))
    U = us[:, n+1:N]'
    res0 = U - X0 * ((X0'X0) \ (X0'U))
    res1 = U - X1 * ((X1'X1) \ (X1'U))
    q = size(X1, 2) - size(X0, 2)
    dofE = size(X1, 1) - size(X1, 2)
    Fs = [((sum(abs2, res0[:, i]) - sum(abs2, res1[:, i])) / q) / (sum(abs2, res1[:, i]) / dofE) for i in 1:nu]
    stat = -(dofE - (nu - q + 1) / 2) * log(det(res1'res1) / det(res0'res0))
    @test res.F_channels ≈ Fs rtol = 1e-8
    @test res.statistic ≈ stat rtol = 1e-8
    @test res.dof == nu * q
end

@testset "Robustness" begin
    Random.seed!(3)
    d = simulate_feedback(L = 0.0, N = 2000)
    p = feedback_test(d).p
    # Invariance to offsets, scaling and precision
    @test feedback_test(iddata(d.y .+ 1e10, d.u .- 1e10, 1)).p ≈ p rtol = 1e-4
    @test feedback_test(iddata(1e-6 .* d.y, 1e6 .* d.u, 1)).p ≈ p rtol = 1e-6
    @test feedback_test(iddata(Float32.(d.y), Float32.(d.u), 1)).p ≈ p rtol = 1e-2
    @inferred feedback_test(d)

    # Constant channels and linearly dependent input channels
    @test_throws ArgumentError feedback_test(iddata(randn(1, 500), ones(1, 500), 1))
    @test_throws ArgumentError feedback_test(iddata(ones(1, 500), randn(1, 500), 1))
    u = randn(1, 500)
    @test_throws ArgumentError feedback_test(iddata(randn(1, 500), [u; u], 1))

    # Constant channel with a nonzero mean that is not represented exactly
    @test_throws ArgumentError feedback_test(iddata(randn(1, 1000), fill(0.1, 1, 1000), 1))
    # Input predicted exactly by its own past
    @test_throws ArgumentError feedback_test(iddata(randn(1, 1000), [(-1.0)^k for k in 1:1000]', 1))
    # Nearly collinear input channels; the result must not depend on the order of the channels
    a, b = randn(1, 1000), randn(1, 1000)
    yr = randn(1, 1000)
    @test_throws ArgumentError feedback_test(iddata(yr, [a; a .+ 1e-10 .* b; b], 1))
    @test_throws ArgumentError feedback_test(iddata(yr, [a; b; a .+ 1e-10 .* b], 1))
    # Extreme scaling
    @test feedback_test(iddata(1e-170 .* d.y, d.u, 1)).p ≈ p rtol = 1e-6
    @test feedback_test(iddata(1e160 .* d.y, d.u, 1)).p ≈ p rtol = 1e-6
    # Data with measured state variables, and frequency-domain data
    @test feedback_test(iddata(d.y, d.u, d.y, 1)).p ≈ p
    @test_throws ArgumentError feedback_test(ControlSystemIdentification.InputOutputFreqData(d.y, d.u, collect(1.0:length(d))))

    # Rank-deficient square design: two identical outputs, n = 1, seven samples
    y = randn(1, 7)
    res = try
        feedback_test(iddata([y; y], randn(1, 7), 1), 1)
    catch e
        e
    end
    @test res isa NamedTuple || res isa ArgumentError
end
