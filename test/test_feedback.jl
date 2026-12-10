using ControlSystemIdentification, Test, Random, Statistics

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
