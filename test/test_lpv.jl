using ControlSystemIdentification, ControlSystemsBase
using Test, Random, LinearAlgebra, Statistics
using ComponentArrays

# Simulate from a known affine-in-λ LPV system. Returns (d, λ, sys_true_factory).
function simulate_affine_lpv(; T = 2000, Ts = 0.05, σy = 0.01, seed = 1)
    Random.seed!(seed)
    A0 = [0.85 0.10; -0.05 0.80]
    A1 = [0.05 0.00;  0.10 -0.05]
    B0 = reshape([0.10, 0.20], 2, 1)
    B1 = reshape([0.00, 0.05], 2, 1)
    C  = [1.0 0.0]
    A(λ) = A0 .+ λ .* A1
    B(λ) = B0 .+ λ .* B1
    λ_traj = 0.5 .* sin.(0.01 .* (1:T))
    u = randn(1, T)
    x = zeros(2)
    y = zeros(1, T)
    for t in 1:T
        y[:, t] = C * x
        x = A(λ_traj[t]) * x + B(λ_traj[t]) * u[:, t]
    end
    y_meas = y .+ σy .* randn(size(y))
    d = iddata(y_meas, u, Ts)
    return d, λ_traj, (; A0, A1, B0, B1, C, Ts)
end

@testset "LPVStateSpace basic" begin
    # Construct manually and check frozen evaluation
    nx, nu, ny, nb = 2, 1, 1, 2
    A_arr = randn(nx, nx, nb)
    B_arr = randn(nx, nu, nb)
    C_arr = randn(ny, nx, nb)
    D_arr = zeros(ny, nu, nb)
    θ = ComponentArray(A = A_arr, B = B_arr, C = C_arr, D = D_arr)
    K = zeros(nx, ny)
    basis = λ -> [1.0, λ]
    sys = LPVStateSpace(basis, nb, θ, K, 0.1, nx, nu, ny)
    s0 = sys(0.0)
    @test s0.A ≈ A_arr[:, :, 1]
    @test s0.B ≈ B_arr[:, :, 1]
    @test s0.C ≈ C_arr[:, :, 1]
    s1 = sys(1.0)
    @test s1.A ≈ A_arr[:, :, 1] .+ A_arr[:, :, 2]
end

@testset "LPV simulate/predict shapes" begin
    nx, nu, ny, nb = 2, 1, 1, 2
    θ = ComponentArray(
        A = cat([0.9 0.1; 0.0 0.8], zeros(2, 2); dims = 3),
        B = cat(reshape([0.1, 0.2], 2, 1), zeros(2, 1); dims = 3),
        C = cat([1.0 0.0], zeros(1, 2); dims = 3),
        D = zeros(1, 1, 2),
    )
    sys = LPVStateSpace(λ -> [1.0, λ], nb, θ, zeros(nx, ny), 0.05, nx, nu, ny)
    T = 100
    u = randn(1, T)
    λ = 0.1 .* sin.(1:T)
    y = ControlSystemIdentification.simulate(sys, u, λ)
    @test size(y) == (ny, T)
    d = iddata(y, u, sys.Ts)
    yh = ControlSystemIdentification.predict(sys, d, λ)
    @test size(yh) == (ny, T)
end

@testset "LPV warmstart returns the right shapes" begin
    d, λ, _ = simulate_affine_lpv(T = 1500)
    θ0 = lpv_warmstart(d, λ, 2; basis = [_ -> 1.0, λ -> λ])
    @test size(θ0.A) == (2, 2, 2)
    @test size(θ0.B) == (2, 1, 2)
    @test size(θ0.C) == (1, 2, 2)
    @test size(θ0.D) == (1, 1, 2)
    @test all(isfinite, θ0.A)
    @test all(isfinite, θ0.B)
    @test all(isfinite, θ0.C)
end

@testset "LPV PEM recovery beats LTI on varying-λ data" begin
    d, λ, _ = simulate_affine_lpv(T = 2000, σy = 0.005)
    basis = [_ -> 1.0, λ -> λ]

    # Single-LTI baseline
    sys_lti = subspaceid(d, 2)
    yh_lti = predict(sys_lti, d)
    e_lti = mean(abs2, d.y .- yh_lti)

    # LPV fit. K0 is pinned for determinism across Julia/Random versions.
    res = lpv_pem(d, λ, 2; basis,
                  K0 = 1e-6 .* ones(2, 1),
                  show_trace = false, store_trace = false,
                  iterations = 200, time_limit = 60)
    sys_lpv, x0h, _ = res

    yh_lpv = ControlSystemIdentification.predict(sys_lpv, d, λ; x0 = x0h)
    e_lpv = mean(abs2, d.y .- yh_lpv)

    @test e_lpv < e_lti  # LPV should be strictly better on truly varying-λ data
    @test e_lpv < 0.05   # Coarse absolute bound — adjust if seed/tolerances change
end

@testset "LPV PEM with zeroD" begin
    d, λ, _ = simulate_affine_lpv(T = 1500, σy = 0.005)
    basis = [_ -> 1.0, λ -> λ]
    res = lpv_pem(d, λ, 2; basis, zeroD = true,
                  K0 = 1e-6 .* ones(2, 1),
                  show_trace = false, store_trace = false,
                  iterations = 100, time_limit = 60)
    sys_lpv, _, _ = res
    @test all(iszero, sys_lpv.θ.D)
    # Predict should still work
    yh = ControlSystemIdentification.predict(sys_lpv, d, λ)
    @test size(yh) == (1, length(d))
end

@testset "LPV PEM multi-dataset" begin
    # Two experiments from the same affine-in-λ system but with different
    # scheduling trajectories and inputs. The joint fit should explain both.
    d1, λ1, _ = simulate_affine_lpv(T = 1200, σy = 0.005, seed = 1)
    d2, λ2, _ = simulate_affine_lpv(T = 1200, σy = 0.005, seed = 7)
    basis = [_ -> 1.0, λ -> λ]

    res = lpv_pem([d1, d2], [λ1, λ2], 2; basis,
                  K0 = 1e-6 .* ones(2, 1),
                  show_trace = false, store_trace = false,
                  iterations = 200, time_limit = 90)
    sys_joint, x0_mat, _ = res
    @test size(x0_mat) == (2, 2)
    @test all(isfinite, x0_mat)

    e1 = mean(abs2, d1.y .- ControlSystemIdentification.predict(sys_joint, d1, λ1; x0 = x0_mat[:, 1]))
    e2 = mean(abs2, d2.y .- ControlSystemIdentification.predict(sys_joint, d2, λ2; x0 = x0_mat[:, 2]))
    @test e1 < 0.05
    @test e2 < 0.05
end

@testset "LPV PEM basis-of-length-1 ≈ LTI" begin
    # When the basis has a single constant function, the LPV model is just LTI;
    # the result should match a plain LTI fit to within a moderate tolerance.
    Random.seed!(2)
    Ts = 0.05
    A = [0.85 0.10; -0.05 0.80]
    B = reshape([0.10, 0.20], 2, 1)
    C = [1.0 0.0]
    sys_true = ss(A, B, C, 0, Ts)
    T = 1500
    u = randn(1, T)
    y, _, _ = lsim(sys_true, u)
    y .+= 0.005 .* randn(size(y))
    d = iddata(y, u, Ts)
    λ = zeros(T)

    res = lpv_pem(d, λ, 2; basis = [_ -> 1.0],
                  K0 = 1e-6 .* ones(2, 1),
                  show_trace = false, store_trace = false,
                  iterations = 200, time_limit = 60)
    sys_lpv, x0h, _ = res
    yh = ControlSystemIdentification.predict(sys_lpv, d, λ; x0 = x0h)
    e = mean(abs2, d.y .- yh)
    @test e < 0.01
end

# ----------------------------------------------------------------------------
# Maximum-likelihood weighting and uncertainty
# ----------------------------------------------------------------------------

using ForwardDiff, MonteCarloMeasurements
using MonteCarloMeasurements: vecindex
const CSI = ControlSystemIdentification

# Two-output LPV system in innovation form with constant K and correlated innovations.
const lpv2 = (
    A0 = [0.85 0.10; -0.05 0.80], A1 = [0.05 0.00; 0.10 -0.05],
    B0 = [0.10; 0.20;;], B1 = [0.0; 0.05;;],
    C = [1.0 0.0; 0.3 1.0], K = [0.3 0.0; 0.1 0.2], L = [0.1 0; 0.04 0.02],
)
function simulate_lpv2(; T = 2000, seed = 1, λ = 0.5 .* sin.(0.01 .* (1:T)), x0 = zeros(2))
    rng = MersenneTwister(seed)
    (; A0, A1, B0, B1, C, K, L) = lpv2
    u = randn(rng, 1, T)
    e = L * randn(rng, 2, T)
    x = copy(x0)
    y = zeros(2, T)
    for t in 1:T
        y[:, t] = C * x + e[:, t]
        x = (A0 + λ[t] * A1) * x + (B0 + λ[t] * B1) * u[:, t] + K * e[:, t]
    end
    iddata(y, u, 0.05), λ
end
lpv2_p0() = ComponentArray(A = cat(lpv2.A0, lpv2.A1; dims = 3), B = cat(lpv2.B0, lpv2.B1; dims = 3),
                           C = cat(lpv2.C, zeros(2, 2); dims = 3))
const lpv2_opts = (; show_trace = false, store_trace = false, time_limit = 120)

@testset "LPV whitened loss, prediction errors and similarity directions" begin
    rng = MersenneTwister(37)
    basis = l -> [1.0, l]
    p = ComponentArray(
        A = cat([0.44 0.04; -0.11 0.32], [0.1 -0.07; 0.04 -0.05]; dims = 3),
        B = reshape([0.6, -0.45, 0.25, 0.1], 2, 1, 2),
        C = reshape([0.45, 0.52, -0.13, 0.22, 0.3, -0.1, 0.05, 0.2], 2, 2, 2),
        D = reshape([0.2, -0.15, 0.1, 0.05], 2, 1, 2),
        K = [0.22 0.05; -0.11 0.1],
        x0 = [0.6 -0.5; 0.3 0.9],
    )
    ns = (119, 153)
    us = [randn(rng, 1, n) for n in ns]
    ys = [randn(rng, 2, n) for n in ns]
    ds = [iddata(y, u, 0.2) for (y, u) in zip(ys, us)]
    λs = [2 .* rand(rng, n) .- 1 for n in ns]
    model(q) = LPVStateSpace(basis, 2, ComponentArray(A = q.A, B = q.B, C = q.C, D = q.D), collect(q.K), 0.2, 2, 1, 2)
    errs(q, λs) = CSI._lpv_errors(q, basis, λs, ys, us, Val(false), Val(true))

    E = reduce(hcat, [ds[i].y .- CSI.predict(model(p), ds[i], λs[i]; x0 = p.x0[:, i]) for i in 1:2])
    @test errs(p, λs) ≈ E
    # The whitening applies to the criterion only, not to the innovation in the state update.
    Li = Matrix(inv(LowerTriangular([0.8 0; 0.24 0.5])))
    loss = CSI._lpv_multi_loss_factory(Val(false), Val(true), basis, λs, ys, us, abs2, q -> 0, Li)
    @test loss(p) ≈ sum(abs2, Li * E)

    Z = CSI._lpv_similarity_directions(p, 2)
    @test rank(Z) == 4
    J = ForwardDiff.jacobian(q -> vec(errs(q, λs)), p)
    @test norm(J * Z) < 1e-12 * norm(J) * norm(Z)
    @test size(J, 2) - rank(J) == 4
    xmask = zero(p); xmask.x0 .= 1
    ix = findall(!iszero, collect(xmask))
    Σ = CSI.sandwich_parameter_covariance(q -> vec(errs(q, λs)), p, 2, Z, ix)[1]
    @test all(iszero, Σ[ix, :])
    # With a constant scheduling variable, the basis functions are linearly dependent along
    # the trajectory and the coefficients are not identifiable.
    λc = [fill(0.3, ns[1]), fill(0.3, ns[2])]
    @test_throws ErrorException CSI.sandwich_parameter_covariance(q -> vec(errs(q, λc)), p, 2, Z, ix)
end

@testset "LPV covariance with a constant basis equals the LTI covariance" begin
    # Same parameter point, nondiagonal weight: the covariance of the frequency response
    # computed by the LPV parametrization equals that of newpem's tridiagonal parametrization.
    rng = MersenneTwister(3)
    nx, nu, ny = 3, 1, 2
    A = [0.3 0.21 0; -0.06 0.4 0.18; 0 -0.16 0.45]
    B = [0.4; 0.7; -0.3;;]
    C = [0.6 0.3 -0.1; 0.16 0.44 0.11]
    D = [0.15; -0.27;;]
    K = [0.15 -0.09; 0.21 0.07; 0.05 -0.11]
    x0 = [0.4, -0.5, 0.13]
    Lw = LowerTriangular([0.8 0; 0.24 0.5])
    N = 173
    d = iddata(randn(rng, ny, N), randn(rng, nu, N), 0.2)
    l = zeros(N)
    ext(a) = reshape(a, size(a)..., 1)
    lp = ComponentArray(A = ext(A), B = ext(B), C = ext(C), D = ext(D), K = K, x0 = reshape(x0, :, 1))
    ltip = [CSI.trivec(A); vec(B); vec(C); vec(D); vec(K); x0]
    basis = _ -> [1.0]
    lpvmodel(q) = LPVStateSpace(basis, 1, ComponentArray(A = q.A, B = q.B, C = q.C, D = q.D), collect(q.K), 0.2, nx, nu, ny)
    err_lpv(q) = vec(CSI._lpv_errors(q, basis, [l], [d.y], [d.u], Val(false), Val(true)))
    lti(q) = CSI.vec2modal(q, ny, nu, nx, Discrete(0.2), false, true, D, K, 0)
    function err_lti(q)
        s, k, i, _ = lti(q)
        s_ob = ControlSystemsBase.observer_predictor(CSI.PredictionStateSpace(s, k, 0, 0))
        vec(lsim(s_ob, CSI.predictiondata(d); x0 = i).y - d.y)
    end
    Σ_lti = CSI.pem_parameter_covariance(err_lti, ltip, ny, nu, nx, false, 0, CSI.AutoForwardDiff(), Lw)[1]
    xmask = zero(lp); xmask.x0 .= 1
    Σ_lpv = CSI.sandwich_parameter_covariance(err_lpv, lp, ny, CSI._lpv_similarity_directions(lp, nx),
                                              findall(!iszero, collect(xmask)), CSI.AutoForwardDiff(), Lw)[1]
    fr(s) = (r = s.C * ((cis(0.4) * I - s.A) \ s.B) + s.D; [vec(real(r)); vec(imag(r))])
    T1 = ForwardDiff.jacobian(q -> fr(first(lti(q))), ltip)
    T2 = ForwardDiff.jacobian(q -> fr(lpvmodel(q)(0.0)), lp)
    c1, c2 = T1 * Σ_lti * T1', T2 * Σ_lpv * T2'
    @test c2 ≈ c1 rtol = 1e-8
end

@testset "LPV PEM ML weighting" begin
    d, λ = simulate_lpv2(T = 1500)
    basis = [_ -> 1.0, l -> l]
    p0 = lpv2_p0()
    res_id = lpv_pem(d, λ, 2; basis, zeroD = true, p0, K0 = lpv2.K, lpv2_opts...)
    res_ml = lpv_pem(d, λ, 2; basis, zeroD = true, p0, K0 = lpv2.K, weighting = :ml, lpv2_opts...)
    Λ = lpv2.L * lpv2.L'
    @test res_ml.sys.R ≈ Λ rtol = 0.15
    @test logdet(res_ml.sys.R) <= logdet(res_id.sys.R) + 1e-8
    @test keys(res_ml) == (:sys, :x0, :res)

    # Invariance to an invertible linear transformation of the outputs.
    M = [2.0 0.5; -1.0 3.0]
    dM = iddata(M * d.y, d.u, d.Ts)
    p0M = copy(p0)
    for k in 1:2
        p0M.C[:, :, k] .= M * p0.C[:, :, k]
    end
    res_mlM = lpv_pem(dM, λ, 2; basis, zeroD = true, p0 = p0M, K0 = lpv2.K / M, weighting = :ml, lpv2_opts...)
    yh = CSI.predict(res_ml.sys, d, λ; x0 = res_ml.x0)
    yhM = CSI.predict(res_mlM.sys, dM, λ; x0 = res_mlM.x0)
    @test yhM ≈ M * yh rtol = 1e-4
    @test res_mlM.sys.R ≈ M * res_ml.sys.R * M' rtol = 1e-4

    # With a single output, the weight is a scalar and the estimate is the unweighted one.
    d1 = d[1, :]
    p01 = ComponentArray(A = p0.A, B = p0.B, C = p0.C[1:1, :, :])
    r1 = lpv_pem(d1, λ, 2; basis, zeroD = true, p0 = p01, K0 = lpv2.K[:, 1:1], lpv2_opts...)
    r1ml = lpv_pem(d1, λ, 2; basis, zeroD = true, p0 = p01, K0 = lpv2.K[:, 1:1], weighting = :ml, lpv2_opts...)
    @test r1ml.sys.R ≈ r1.sys.R rtol = 1e-6

    @test_throws ArgumentError lpv_pem(d, λ, 2; basis, weighting = :ml, focus = :simulation, lpv2_opts...)
    @test_throws ArgumentError lpv_pem(d, λ, 2; basis, weighting = :ml, metric = abs, lpv2_opts...)
    @test_throws ArgumentError lpv_pem(d, λ, 2; basis, weighting = :foo, lpv2_opts...)
end

@testset "LPV PEM uncertainty" begin
    basis = [_ -> 1.0, l -> l]
    p0 = lpv2_p0()
    T1, T2 = 1500, 1100
    d1, λ1 = simulate_lpv2(T = T1, seed = 11, x0 = [0.5, -0.3])
    d2, λ2 = simulate_lpv2(T = T2, seed = 12, λ = 0.5 .* cos.(0.013 .* (1:T2)) .- 0.1, x0 = [-0.4, 0.2])
    out = lpv_pem([d1, d2], [λ1, λ2], 2; basis, zeroD = true, p0, K0 = lpv2.K, weighting = :ml,
                  uncertainty = Val(true), nparticles = 300, rng = MersenneTwister(5), lpv2_opts...)
    (; sys, sysp) = out
    @test keys(out) == (:sys, :x0, :res, :sysp)
    @test sysp isa LPVStateSpace
    @test sysp.R == sys.R
    @test eltype(sysp.θ) <: Particles
    @test eltype(sysp.K) <: Particles
    @test all(iszero, sysp.θ.D)
    # The particles are perturbations of the nominal estimate in its state basis.
    @test pmean.(sysp.θ.A) ≈ sys.θ.A atol = 0.05
    @test all(>(0), pstd.(sysp.θ.A))
    # Gauge-invariant check against the true system: frozen DC gains within 4 standard deviations.
    for l in (-0.4, 0.0, 0.4)
        Gp = sysp(l)
        G0 = ss(lpv2.A0 + l * lpv2.A1, lpv2.B0 + l * lpv2.B1, lpv2.C, 0, 0.05)
        np = nparticles(Gp.A[1])
        dcp = reduce(hcat, [vec(vecindex.(Gp.C, k) * ((I - vecindex.(Gp.A, k)) \ vecindex.(Gp.B, k))) for k in 1:np])
        dc0 = vec(dcgain(G0))
        @test all(abs.(mean(dcp, dims = 2)[:] .- dc0) .< 4 .* std(dcp, dims = 2)[:])
    end
    yp = CSI.simulate(sysp, d1.u, λ1; x0 = out.x0[:, 1])
    @test eltype(yp) <: Particles
    @test pmean.(yp) ≈ CSI.simulate(sys, d1.u, λ1; x0 = out.x0[:, 1]) rtol = 0.05

    # Single-dataset method forwards sysp; zeroD = false and the identity weighting.
    o1 = lpv_pem(d1, λ1, 2; basis, p0, K0 = lpv2.K, uncertainty = Val(true), nparticles = 50, lpv2_opts...)
    @test o1.x0 isa Vector
    @test o1.sysp isa LPVStateSpace
    @test any(!iszero, pstd.(o1.sysp.θ.D))

    @test_throws ArgumentError lpv_pem(d1, λ1, 2; basis, uncertainty = Val(true), focus = :simulation, lpv2_opts...)
    @test_throws ArgumentError lpv_pem(d1, λ1, 2; basis, uncertainty = Val(:foo), lpv2_opts...)
end

@testset "LPV PEM uncertainty rejects unidentifiable parameters in low precision" begin
    # Two identical input channels: only the sum of the two B coefficients is identifiable.
    for T in (Float32, Float64), seed in 1:3
        rng = MersenneTwister(seed)
        N = 120
        u1 = randn(rng, T, 1, N)
        e = T(0.2) * randn(rng, T, N)
        y = zeros(T, 1, N)
        x = T(0.7)
        for t in 1:N
            y[t] = x + e[t]
            x = T(0.45) * x + T(0.8) * u1[t] + T(0.16) * e[t]
        end
        d = iddata(y, vcat(u1, u1), 0.1)
        p0 = ComponentArray(A = fill(T(0.45), 1, 1, 1), B = reshape(T[0.25, 0.55], 1, 2, 1), C = ones(T, 1, 1, 1))
        @test_throws ErrorException lpv_pem(d, zeros(T, N), 1; basis = l -> [one(l)], p0, K0 = fill(T(0.16), 1, 1),
                                            x0 = [T(0.7)], zeroD = true, show_trace = false, store_trace = false,
                                            iterations = 200, uncertainty = Val(true), nparticles = 8)
    end
end
