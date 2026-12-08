using ControlSystemIdentification, ControlSystemsBase
using ControlSystemsBase: isdiscrete
using LinearAlgebra, Random, Test
wtest = exp10.(LinRange(-3, log10(pi), 30))
freqresptest(G, model) =
    maximum(abs, log10.(abs2.(freqresp(model, wtest))) - log10.(abs2.(freqresp(G, wtest))))

freqresptest(G, model, tol) = freqresptest(G, model) < tol

@testset "n4sid and era/okid" begin
    @info "Testing n4sid and era/okid"


    N = 500
    r = 2
    m = 2
    l = 2
    for r = 1:5, m = 1:2, l = 1:2
        Random.seed!(0)
        @show r, m, l
        A = Matrix{Float64}(I(r))
        A[1, 1] = 1.01
        G = ss(A, ones(r, m), ones(l, r), 0 * ones(l, m), 1)
        u = randn(m, N)
        x0 = randn(r)
        y, t, x = lsim(G, u, 1:N, x0 = x0)
        @test sum(!isfinite, y) == 0
        yn = y + 0.1randn(size(y))
        d = iddata(yn, u, 1)
        res = n4sid(d, r, γ = 0.99)
        @test maximum(abs, poles(res.sys)) <= 1.00001 * 0.99

        ys = simulate(res, d)
        # @show mean(abs2,y-ys) / mean(abs2,y)
        ys = simulate(res, d, stochastic = true)
        # @show mean(abs2,y-ys') / mean(abs2,y)

        yp = predict(res, d)
        # @show mean(abs2,y-yp') / mean(abs2,y)
        @test mean(abs2, y - yp) / mean(abs2, y) < 0.01


        res = n4sid(d, r, i = r + 1)
        freqresptest(G, res.sys) < 0.2 * m * l
        w = exp10.(LinRange(-5, log10(pi), 600))
        bodeplot(G, w)
        bodeplot!(res.sys, w)


        G = ss(0.2randn(r, r), randn(r, m), randn(l, r), 0 * randn(l, m), 1)
        u = randn(m, N)

        y, t, x = lsim(G, u, 1:N, x0 = randn(r))
        @assert sum(!isfinite, y) == 0
        ϵ = 0.001
        yn = y + ϵ * randn(size(y))
        d = iddata(yn, u)

        res = n4sid(d, r)
        @test res.sys.nx == r
        @test sqrt.(diag(res.R)) ≈ ϵ * ones(l) rtol = 0.5
        @test norm(res.S) < ϵ
        @test freqresptest(G, res.sys) < 0.2 * m * l


        d2 = iddata(y, u)
        iy, it, ix = impulse(G, 20)
        H = okid(d2, r, 20, p=1)
        # @show norm(iy - permutedims(H, (1, 3, 2)))
        @test norm(iy - permutedims(H, (1, 3, 2))) < 2e-2
        # plot([iy vec(H)])

        H = okid(d2, r, 20, p = 20)
        @test norm(iy - permutedims(H, (1, 3, 2))) < 1e-10

        sys = era(d2, r)
        @test sys.nx == r
        # @show freqresptest(G, sys)
        @test freqresptest(G, sys) < 1e-4

        res = ControlSystemIdentification.n4sid(d)
        @test res.sys.nx <= r # test that auto rank selection don't choose too high rank when noise is low
        kf = KalmanFilter(res)
        @test kf isa KalmanFilter
        @test kf.A == res.A
        @test kf.B == res.B
        @test kf.C == res.C

    end

    m = l = r = 1
    for a in LinRange(-0.99, 0.99, 10), b in LinRange(-5, 5, 10)
        G = tf(b, [1, -a], 1)
        u = randn(m, N)
        y, t, x = lsim(G, u, 1:N, x0 = randn(r))
        yn = y + 0.01randn(size(y))
        d = iddata(yn, u)
        res = n4sid(d, r)
        @test res.sys.A[1] ≈ a atol = 0.01
        @test numvec(tf(res.sys))[1][2] ≈ b atol = 0.01
        @test abs(numvec(tf(res.sys))[1][1]) < 1e-2
        @test freqresptest(G, res.sys) < 0.01
    end


end

@testset "subspaceid" begin
    @info "Testing subspaceid"
    N = 500
    nx = 2
    m = 2
    l = 2
    for nx = 1:5, m = 1:2, l = 1:2
        Random.seed!(0)
        @show nx, m, l
        A = Matrix{Float64}(I(nx))
        A[1, 1] = 1.01
        G = ss(A, ones(nx, m), ones(l, nx), 0 * ones(l, m), 1)
        u = randn(m, N)
        x0 = randn(nx)
        y, t, x = lsim(G, u, 1:N, x0 = x0)
        @test sum(!isfinite, y) == 0
        yn = y + 0.1randn(size(y))
        d = iddata(yn, u, 1)
        res = subspaceid(d, nx, focus=:simulation, r = 2nx + 10) # the AIC-based default horizon is longer for this unstable system and gives a larger prediction error

        ys = simulate(res, d)
        # @show mean(abs2,y-ys) / mean(abs2,y)
        ys = simulate(res, d, stochastic = true)
        # @show mean(abs2,y-ys) / mean(abs2,y)

        yp = predict(res, d)
        # @show mean(abs2,y-yp') / mean(abs2,y)
        @test mean(abs2, y - yp) / mean(abs2, y) < 0.12 # no enforcement of stability in this method

        freqresptest(G, res.sys) < 0.2 * m * l
        w = exp10.(LinRange(-5, log10(pi), 600))
        bodeplot(G, w)
        bodeplot!(res.sys, w)


        G = ss(0.2randn(nx, nx), randn(nx, m), randn(l, nx), 0 * randn(l, m), 1)
        u = randn(m, N)

        y, t, x = lsim(G, u, 1:N, x0 = randn(nx))
        @assert sum(!isfinite, y) == 0
        ϵ = 0.001
        yn = y + ϵ * randn(size(y))
        d = iddata(yn, u, 1)

        for W in [:MOESP, :CVA, :N4SID, :IVM]
            # @show W
            res = subspaceid(d, nx; W)
            @test res.sys.nx == nx
            @test norm(res.S) < (W ∈ (:MOESP, :N4SID) ? 2ϵ : 5ϵ)
            @test freqresptest(G, res.sys) < 0.2 * m * l
        end


        res = ControlSystemIdentification.subspaceid(d)
        @test res.sys.nx <= nx + 2 # test that auto rank selection don't choose too high rank when noise is low
        kf = KalmanFilter(res)
        @test kf isa KalmanFilter
        @test kf.A == res.A
        @test kf.B == res.B
        @test kf.C == res.C

        sol = ControlSystemIdentification.LowLevelParticleFilters.forward_trajectory(kf, d)
        @test length(sol.x) == length(d)
        if pkgversion(ControlSystemIdentification.LowLevelParticleFilters) >= v"3.33.1" # Earlier versions dispatch smooth(::KalmanFilter, ::AbstractIdData) to their own method
            ssol = ControlSystemIdentification.LowLevelParticleFilters.smooth(kf, d)
            @test length(ssol.xT) == length(d)
        end

    end

    # Test u scaling
    G2 = c2d(DemoSystems.resonant() + 1, 0.02)
    u = randn(1, 1000)
    d2 = iddata(lsim(G2, u))
    res2 = subspaceid(d2, nx, focus=:simulation, scaleU = true)
    @test res2.sys.D[] ≈ 1 rtol=1e-8
    @test dcgain(res2.sys)[] ≈ dcgain(G2)[] rtol=1e-8

    m = 1; l = 1; r = 1
    a = -0.9; b = 1
    for a in LinRange(-0.99, 0.99, 10), b in LinRange(-5, 5, 10)
        G = tf(b, [1, -a], 1)
        u = randn(m, N)
        y, t, x = lsim(G, u, 1:N, x0 = randn(r))
        yn = y + 0.01randn(size(y))
        d = iddata(yn, u, 1)
        res = subspaceid(d, r, r=20, W=:MOESP, zeroD=true)
        @test res.sys.A[1] ≈ a atol = 0.01
        @test numvec(tf(res.sys))[1][end] ≈ b atol = 0.01 # might be bias due to no initial state when estimating B/D
        # @test abs(numvec(tf(res.sys))[1][1]) < 1e-2
        @test freqresptest(G, res.sys) < 0.01
    end
end



@testset "Balreal" begin
    @info "Testing Balreal"
    m = 1
    k = 100
    c = 1
    G = ss(tf(k/m, [1, c/m, k/m]))
    Q,R = [1 0.1; 0.1 2], I(1)
    K = kalman(G, Q, R) |> real
    sys = ControlSystemIdentification.PredictionStateSpace(G, K, Q, R)

    function cl_eig(G, K)
        A,B,C,D = ssdata(G)
        eigvals(A - K*C)
    end
    e0 = cl_eig(G, K)

    # test that the transformation of K leaves the closed-loop poles intact
    Gb, gra, T = balreal(sys)
    @test cl_eig(Gb, Gb.K) ≈ e0 rtol=1e-6
    @test iscontinuous(Gb)

    # test that the transformation of Q is correct
    Kb = kalman(Gb.sys, Gb.Q, Gb.R)
    @test cl_eig(Gb, Kb) ≈ e0 rtol=1e-6

    Gr = baltrunc(sys, n=1)[1]
    @test Gr.nx == 1
    @test size(Gr.K) == (1,1)


    T = randn(2,2)
    syst = similarity_transform(sys, T)
    @test iscontinuous(syst)
    @test iscontinuous(syst.sys)
    @test tf(noise_model(sys)) ≈ tf(noise_model(syst))

    Kt = kalman(syst.sys, syst.Q, syst.R)
    @test Kt ≈ syst.K
    @test cl_eig(syst, Kt) ≈ e0 rtol=1e-6


    # Discrete
    m = 1
    G = c2d(ss(tf(k/m, [1, c/m, k/m])), 0.1)
    Q,R = [1 0.1; 0.1 2], I(1)
    K = kalman(G, Q, R) |> real
    e0 = cl_eig(G, K)
    sys = ControlSystemIdentification.PredictionStateSpace(G, K, Q, R)
    @test isdiscrete(sys)
    Gb, gra, T = balreal(sys)
    @test isdiscrete(Gb)
    @test Gb.Ts == 0.1

    # Test that the kalman gain is correctly transformed
    @test tf(noise_model(sys)) ≈ tf(noise_model(Gb))

        # test that the transformation of Q is correct
    Kb = kalman(Gb.sys, Gb.Q, Gb.R)
    @test cl_eig(Gb, Kb) ≈ e0 rtol=1e-6

    T = [1 0.1; 0.1 1]#randn(2,2)
    syst = similarity_transform(sys, T)
    @test isdiscrete(syst)
    @test isdiscrete(syst.sys)
    @test tf(noise_model(sys)) ≈ tf(noise_model(syst))

    Kt = kalman(syst.sys, syst.Q, syst.R)
    @test Kt ≈ syst.K
    @test cl_eig(syst, Kt) ≈ e0 rtol=1e-6

end

@testset "similarity transform" begin
    @info "Testing similarity transform"
    T = randn(3,3)
    sys1 = ssrand(1,1,3)
    sys2 = ControlSystemsBase.similarity_transform(sys1, T)
    T2 = ControlSystemIdentification.find_similarity_transform(sys1, sys2)
    @test T2 ≈ T atol=1e-8

    T3 = ControlSystemIdentification.find_similarity_transform(sys1, sys2, :ctrb)
    @test T3 ≈ T atol=1e-8

end

@testset "schur_stab" begin
    a = diagm([1.1, 0.999, 0.5, 0])
    Q = randn(4,4)
    A = Q\a*Q
    As = ControlSystemIdentification.schur_stab(A)
    @test all(abs.(eigvals(As)) .< 1)
    @test eigvals(As) ≈ reverse([0.99, 0.9, 0.5, 0]) atol=1e-8
end


## Freq domain
@testset "freq domain" begin
    @info "Testing subspaceid freq domain"

    N = 200
    ny,nu,nx = 2,3,4
    u = randn(nu, N)

    # BD/CD
    zeroD = false
    for zeroD = (true, false)
        @show zeroD
        G = ssrand(ny,nu,nx, Ts=1, proper=zeroD)
        y, t, x = ControlSystemsBase.lsim(G, u)

        w = exp10.(LinRange(-4, log10(2pi*0.5), 200))
        F = freqresp(G, w)
        Y, U, Ω = ControlSystemIdentification.ifreqresp(F, w)

        for j = 1:N
            for m = 0:nu-1
                @test Y[:,j+m*N] ≈ F[:,:,j]*U[:,j+m*N]
            end
        end

        λ = cis.(Ω)

        C,D,e = ControlSystemIdentification.find_CDf(G.A, G.B, U, Y, λ, zeros(G.nx), zeroD, \, false)

        @test sum(abs2, e) < eps()
        @test C ≈ G.C
        @test D ≈ G.D

        B,D,x0,e = ControlSystemIdentification.find_BDf(G.A, G.C, U, Y, λ, zeroD, \, false)
        
        @test sum(abs2, e) < eps()
        @test iszero(x0)
        @test B ≈ G.B
        @test D ≈ G.D


        frd = FRD(w, F)
        df = ControlSystemIdentification.ifreqresp(frd)
        
        Gh, x0 = subspaceid(frd, G.Ts, nx; r=2nx, zeroD, verbose=true)
        @test hinfnorm(G-Gh)[1] < 1e-11

        d = iddata(y, u, G.Ts)
        df = ControlSystemIdentification.fft(d)
        @test df.Ts == 1

        Gh, x0 = subspaceid(df, df.Ts, nx; r=2nx, estimate_x0=true, zeroD)
        @test hinfnorm(G-Gh)[1] < 1e-11


    end

    # Weights
    N = 200
    ny,nu,nx = 3,2,3
    u = randn(nu, N)
    G = ssrand(ny,nu,nx, Ts=1, proper=zeroD)
    y, t, x = ControlSystemsBase.lsim(G, u)
    
    w = exp10.(LinRange(-4, log10(2pi*0.5), 200))
    F = freqresp(G, w)
    F = F .+ 1 .* randn.(ComplexF64)
    
    frd = FRD(w, F)
    Gh,_ = ControlSystemIdentification.subspaceid(frd, G.Ts, nx; r=5nx, zeroD, verbose=true)
    
    weights = [ones(100); 10ones(100)]
    Ghw,_ = ControlSystemIdentification.subspaceid(frd, G.Ts, nx; r=5nx, zeroD, verbose=true, weights)
    
    isinteractive() && bodeplot([G, Gh, Ghw], w, plotphase=false)

end


using Statistics

@testset "muli_era" begin
    @info "Testing muli_era"

    ## era/okid on multiple experiements
    Ts = 0.1
    G = c2d(tf(1, [1,1,1]), Ts)

    # Create several "experiments"
    ds = map(1:5) do i
        u = randn(1, 1000)
        y, t, x = lsim(G, u)
        yn = y + 0.2randn(size(y))
        iddata(yn, u, Ts)
    end

    Ys = okid.(ds, 2, round(Int, 10/Ts)) # Estimate impulse response for each experiment
    Y = mean(Ys)   # Average all impulse responses

    f1 = plot(vec.(Ys), lab="Individual impulse-response estimates")
    plot!(vec(Y), l=(3, :black), lab="Mean")

    models = era.(Ys, Ts, 2, 50, 50)    # estimate models based on individual experiments
    meanmodel = era(Y, Ts, 2, 50, 50)   # estimate model based on mean impulse response

    f2 = bodeplot([G, meanmodel], lab=["True" "" "Combined estimate" ""], l=2)
    bodeplot!(models, lab="Individual estimates", c=:black, alpha=0.5, legend=:bottomleft)

    plot(f1, f2)

    @test meanmodel ≈ era(ds, 2, 50, 50, round(Int, 10/Ts), p=1)
    @test meanmodel ≈ era(ds, 2; m=50, n=50, l=round(Int, 10/Ts), p=1)
end

## What happens when there is a constant input offset?
@testset "constant bias input" begin
    @info "Testing constant bias input"
nu = 1
nx = 2
ny = 1
off = 10
N = 1000
u = [randn(nu, N); ones(1, N)*off]
sys = ssrand(ny, nu, nx, Ts=1, proper=true)
sys = ss(sys.A, sys.B .* [1 1], sys.C, 0, sys.Ts)
y, t, x = lsim(sys, u)
d = iddata(y, u[1:1, :], 1)
sys_id = subspaceid(d, nx+1)

# @test hinfnorm(sys[1,1] - sys_id.sys)[1] < 1e-10
@test observability(sys_id, atol=1e-6).isobservable
@test !controllability(sys_id, atol=1e-6).iscontrollable

# bodeplot([sys[1,1], sys_id.sys], exp10.(LinRange(-3, log10(pi), 100)), plotphase=false)

#=
With a constant input offset, subspace id can compensate exactly as long as the state dimension is increased by one.
Modal form of the estimated system gets one pole in 1, and the B and C matrix entries corresponding to this state dimension are zero.

The disturbance state is observable but not controllable
=#
end

@testset "subspaceid residual bootstrap" begin
    @info "Testing subspaceid residual bootstrap"
    using MonteCarloMeasurements: Particles, nparticles, vecindex
    using Statistics: mean, std
    particle_model(sysp, i) = ss(vecindex.(sysp.A, i), vecindex.(sysp.B, i), vecindex.(sysp.C, i), vecindex.(sysp.D, i), sysp.Ts)
    rng = MersenneTwister(0)
    Ts = 0.1
    G = c2d(tf(1, [1, 0.4, 1]), Ts) |> ss
    N = 2000
    u = randn(rng, 1, N)
    σ = 0.05
    y = lsim(G, u).y .+ σ .* randn(rng, 1, N)
    d = iddata(y, u, Ts)

    s0 = subspaceid(d, 2)
    sys, sysp = subspaceid(d, 2; uncertainty = Val(true), nboot = 50, rng = MersenneTwister(1))
    @test sys.A == s0.A && sys.B == s0.B && sys.C == s0.C && sys.D == s0.D && sys.K == s0.K
    @test subspaceid(d, 2; uncertainty = Val(false)).A == s0.A
    @test eltype(sysp.A) == Particles{Float64, 50}
    @test nparticles(sysp.A[1]) == 50
    @test size(sysp.A) == (2, 2) && size(sysp.B) == (2, 1) && size(sysp.C) == (1, 2) && size(sysp.D) == (1, 1)
    @test size(sysp.K) == (2, 1) && size(sysp.Q) == (2, 2) && size(sysp.R) == (1, 1) && size(sysp.P) == (2, 2)
    @test length(sysp.x) == 2
    # reproducible with a seeded random number generator
    _, sysp2 = subspaceid(d, 2; uncertainty = Val(true), nboot = 50, rng = MersenneTwister(1))
    @test vecindex.(sysp2.A, 7) == vecindex.(sysp.A, 7)

    # the particles are valid models of the system
    w = exp10.(range(-1, log10(0.9pi / Ts), length = 10))
    mags = reduce(hcat, [bodev(particle_model(sysp, i), w)[1] for i in 1:50])
    mag0 = bodev(sys, w)[1]
    σmag = vec(std(mags, dims = 2))
    @test all(σmag .> 0)
    @test all(abs.(vec(mean(mags, dims = 2)) .- mag0) .< 3σmag .+ 1e-3)
    @test all(isstable(particle_model(sysp, i)) for i in 1:50)
    @test all(0.5 < vecindex(sysp.R[1], i) / σ^2 < 2 for i in 1:50)

    # the noise covariance estimate does not scale with the length of the data
    R1 = subspaceid(iddata(y[:, 1:500], u[:, 1:500], Ts), 2).R[]
    @test 0.5 < R1 / σ^2 < 2
    @test 0.5 < sys.R[] / σ^2 < 2

    # stable = false disables eigenvalue reflection
    sun = subspaceid(d, 1; stable = false, Aestimator = (X, Y) -> fill(1.25, 1, 1))
    @test sun.A[] ≈ 1.25
    @test subspaceid(d, 1; Aestimator = (X, Y) -> fill(1.25, 1, 1)).A[] ≈ 0.8
    @test_throws ArgumentError subspaceid(d, 1; stable = false, Aestimator = (X, Y) -> fill(1.25, 1, 1), uncertainty = Val(true), nboot = 5)
    @test_throws ArgumentError subspaceid(d, 1; Aestimator = (X, Y) -> fill(1.0, 1, 1), uncertainty = Val(true), nboot = 5)

    # keyword arguments are forwarded to the bootstrap estimates
    _, spz = subspaceid(d, 2; zeroD = true, W = :CVA, uncertainty = Val(true), nboot = 5)
    @test all(iszero, spz.D)

    @test_throws ArgumentError subspaceid(d, 2; uncertainty = Val(:jackknife))
    @test_throws ArgumentError subspaceid(d, 2; uncertainty = Val(true), nboot = 1)

    # multiple inputs and outputs
    G2 = c2d(ss([tf(1, [1, 1]) tf(0.5, [1, 2]); tf(0.3, [1, 3]) tf(1, [1, 0.8, 1])]), Ts)
    u2 = randn(rng, 2, N)
    d2 = iddata(lsim(G2, u2).y .+ 0.05 .* randn(rng, 2, N), u2, Ts)
    s2, sp2 = subspaceid(d2, G2.nx; uncertainty = Val(true), nboot = 10, rng = MersenneTwister(2))
    @test size(sp2.B) == (G2.nx, 2) && size(sp2.D) == (2, 2) && size(sp2.K) == (G2.nx, 2) && size(sp2.R) == (2, 2)
    @test freqresptest(G2, particle_model(sp2, 3), 0.5)

    # data stored as vectors of samples
    dv = iddata(collect.(eachcol(d2.y)), collect.(eachcol(d2.u)), Ts)
    @test subspaceid(dv, G2.nx).A ≈ s2.A
    _, spv = subspaceid(dv, G2.nx; uncertainty = Val(true), nboot = 3)
    @test size(spv.B) == (G2.nx, 2)

    # the horizon of an automatically selected order must be sufficient for the bootstrap estimates
    da = iddata(randn(MersenneTwister(1), 4, 200), randn(MersenneTwister(2), 1, 200), 0.1)
    sa = subspaceid(da)
    if sa.nx > 10
        @test_throws ArgumentError subspaceid(da; uncertainty = Val(true), nboot = 2)
    end

    # numeric stability margin, as passed by newpem
    @test subspaceid(d, 2; stable = 0.05).nx == 2

    # the Riccati solution corresponds to the returned covariances
    P = ControlSystemIdentification.MatrixEquations.ared(copy(sys.A'), copy(sys.C'), Matrix(sys.R), Matrix(sys.Q), sys.S)[1]
    @test P ≈ sys.P rtol = 1e-6

    # default horizon for short records and nearly dependent outputs
    ds = iddata(randn(MersenneTwister(3), 2, 30), randn(MersenneTwister(4), 2, 30), 1)
    @test subspaceid(ds, 2).nx == 2
    yd = randn(MersenneTwister(5), Float32, 1, 400)
    ud = randn(MersenneTwister(6), Float32, 1, 400)
    dd = iddata([yd; yd .+ 1f-4 .* randn(MersenneTwister(7), Float32, 1, 400)], ud, 1)
    @test subspaceid(dd, 2).nx == 2

    # lag-order selection agrees with separate least-squares fits, also for linearly dependent regressors
    function aic_lag_reference(y, u, kmax)
        t = kmax+1:size(y, 2)
        aics = map(1:kmax) do k
            Φ = reduce(vcat, [[u[:, t]]; [[y[:, t .- j]; u[:, t .- j]] for j in 1:k]])
            E = y[:, t] - (y[:, t] * pinv(Φ)) * Φ
            length(t) * logdet(E * E' / length(t)) + 2size(y, 1) * size(Φ, 1)
        end
        argmin(aics)
    end
    ua = randn(MersenneTwister(8), 1, 500)
    ya = lsim(G, ua).y .+ 0.1 .* randn(MersenneTwister(9), 1, 500)
    @test ControlSystemIdentification.varx_aic_lag(ya, ua, 20) == aic_lag_reference(ya, ua, 20)
    @test ControlSystemIdentification.varx_aic_lag(ya, [ua; ua], 20) == aic_lag_reference(ya, [ua; ua], 20)
    @test_throws ArgumentError ControlSystemIdentification.varx_aic_lag(ya, ua, 0)
    @test_throws ArgumentError ControlSystemIdentification.varx_aic_lag(ya, ua, 400)

    # calibration: the bootstrap standard deviation of the magnitude of the frequency response is compared with the standard deviation over noise realizations
    M = 20
    wc = [0.3, 1.0, 3.0]
    res = map(1:M) do i
        r = MersenneTwister(100 + i)
        yi = lsim(G, u).y .+ σ .* randn(r, 1, N)
        si, spi = subspaceid(iddata(yi, u, Ts), 2; uncertainty = Val(true), nboot = 20, rng = r)
        bodev(si, wc)[1], vec(std(reduce(hcat, [bodev(particle_model(spi, j), wc)[1] for j in 1:20]), dims = 2))
    end
    emp = vec(std(reduce(hcat, first.(res)), dims = 2))
    pred = vec(sqrt.(mean(abs2, reduce(hcat, last.(res)), dims = 2)))
    @test all(0.5 .< pred ./ emp .< 2)
end
