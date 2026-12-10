using ControlSystemIdentification, ControlSystemsBase
using Test, Random, LinearAlgebra, Statistics
using ControlSystemIdentification: pbsid

@testset "pbsid" begin
    @info "Testing pbsid"

    @testset "SISO identification" begin
        Random.seed!(42)
        a = 0.9
        b = 1.0
        G = tf(b, [1, -a], 1)
        nx = 1

        N = 500
        u = randn(1, N)
        y, _, _ = lsim(G, u, 1:N)
        yn = y + 0.01 * randn(size(y))

        d = iddata(yn, u, 1)
        res = pbsid(d, nx; f=10, p=10, verbose=false)

        @test res.sys.nx == nx

        # Check poles match
        true_pole = a
        est_pole = res.sys.A[1]
        @test est_pole ≈ true_pole atol=0.05

        # Check prediction performance
        yp = predict(res, d)
        vaf = 1 - sum(abs2, yn - yp) / sum(abs2, yn .- mean(yn))
        @test vaf > 0.99
    end

    @testset "MIMO identification" begin
        Random.seed!(123)

        nx = 2
        ny = 2
        nu = 2
        G = ssrand(ny, nu, nx, Ts=1, proper=true)

        # Generate data with white noise input
        N = 1000
        u = randn(nu, N)
        y, _, _ = lsim(G, u, 1:N)
        yn = y + 0.01 * randn(size(y))

        d = iddata(yn, u, 1)

        # Identify with pbsid
        res = pbsid(d, nx; f=10, p=10, verbose=false)

        @test res.sys.nx == nx

        # Check that the identified system is stable
        @test all(abs.(eigvals(res.sys.A)) .<= 1.0 + 1e-6)

        # Check prediction performance
        yp = predict(res, d)
        total_vaf = 1 - sum(abs2, yn - yp) / sum(abs2, yn .- mean(yn, dims=2))
        @test total_vaf > 0.99
    end

    @testset "recursive_weight" begin
        Random.seed!(456)

        nx = 2
        G = ssrand(1, 1, nx, Ts=1, proper=true)
        G = G / norm(G, Inf)  # Normalize

        N = 500
        u = randn(1, N)
        y, _, _ = lsim(G, u, 1:N)
        yn = y + 0.01 * randn(size(y))

        d = iddata(yn, u, 1)

        res0 = pbsid(d, nx; f=10, p=10, recursive_weight=false, verbose=false)
        res1 = pbsid(d, nx; f=10, p=10, recursive_weight=true, verbose=false)

        # Both should give good prediction
        yp0 = predict(res0, d)
        yp1 = predict(res1, d)

        vaf0 = 1 - sum(abs2, yn - yp0) / sum(abs2, yn .- mean(yn))
        vaf1 = 1 - sum(abs2, yn - yp1) / sum(abs2, yn .- mean(yn))

        @test vaf0 > 0.99
        @test vaf1 > 0.99
        # The weighting changes the decomposed matrix and therefore its singular values
        @test !(res0.s.S ≈ res1.s.S)
    end

    @testset "automatic order selection" begin
        Random.seed!(789)

        nx = 3
        G = ssrand(1, 1, nx, Ts=1, proper=true)
        G = G / norm(G, Inf)

        N = 500
        u = randn(1, N)
        y, _, _ = lsim(G, u, 1:N)
        yn = y + 0.001 * randn(size(y))  # Low noise

        d = iddata(yn, u, 1)

        res = pbsid(d, :auto; f=15, p=15, verbose=false)

        # Should select a positive order
        @test res.sys.nx >= 1
        # Check that the model is stable
        @test all(abs.(eigvals(res.sys.A)) .<= 1.0 + 1e-6)
    end


    @testset "Closed loop, delayed feedback, free D" begin
        # x⁺ = 0.9x + u + 0.4e, y = x + e, u(k) = -0.65y(k-1) + r(k)
        Random.seed!(1)
        N = 20000
        e = 0.6randn(N); r = 0.6randn(N)
        x = 0.0; yprev = 0.0
        y = zeros(N); u = zeros(N)
        for k in 1:N
            u[k] = -0.65yprev + r[k]
            y[k] = x + e[k]
            x = 0.9x + u[k] + 0.4e[k]
            yprev = y[k]
        end
        d = iddata(y', u', 1)
        for recursive_weight in (false, true)
            res = pbsid(d, 1; recursive_weight)
            @test res.A[1] ≈ 0.9 atol = 0.02
            @test dcgain(res.sys)[] ≈ 10 rtol = 0.1
            @test abs(res.D[]) < 0.05
            # Innovation-form identities S = KR and Q = KRK'
            @test res.S ≈ res.K * res.R rtol = 0.1
            @test res.Q ≈ res.K * res.R * res.K' rtol = 0.2
            @test isfinite(res.P[])
        end
    end

    @testset "Closed loop, instantaneous feedback, zeroD" begin
        # u(k) = -0.5y(k) + r(k), so u(k) is correlated with e(k)
        Random.seed!(2)
        N = 20000
        e = 0.3randn(N); r = randn(N)
        x = 0.0
        y = zeros(N); u = zeros(N)
        for k in 1:N
            y[k] = x + e[k]
            u[k] = -0.5y[k] + r[k]
            x = 0.9x + u[k] + 0.4e[k]
        end
        d = iddata(y', u', 1)
        res = pbsid(d, 1; zeroD = true)
        @test res.D[] == 0
        @test res.A[1] ≈ 0.9 atol = 0.02
        @test dcgain(res.sys)[] ≈ 10 rtol = 0.1
    end

    @testset "Rank-deficient regressors" begin
        Random.seed!(3)
        N = 2000
        y = zeros(N); u = zeros(N); x = 0.0
        e = 0.1randn(N)
        for k in 1:N
            y[k] = x + e[k]
            u[k] = -0.5y[k] + sin(k)
            x = 0.9x + u[k]
        end
        d = iddata(y', u', 1)
        @test_logs (:warn, r"rank") match_mode = :any pbsid(d, 1; zeroD = true, f = 5)
        # The default past horizon is limited to the lag order with linearly independent regressors
        @test ControlSystemIdentification.pbsid_full_rank_lag(d.y, d.u, 10) == 2
        @test ControlSystemIdentification.pbsid_horizons(d.y, d.u, 1) == (2, 2)
        @test_logs pbsid(d, 1; zeroD = true)
    end
end
