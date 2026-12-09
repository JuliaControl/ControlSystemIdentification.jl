using ControlSystemIdentification, Optim, ControlSystemsBase
using ControlSystemsBase.DemoSystems: resonant
using Random, Test, Statistics, LinearAlgebra
Random.seed!(1)
T = 1000
sys = c2d(resonant(ω0 = 0.1) * tf(1, [0.1, 1]), 1)# generate_system(nx, nu, ny)
nx = sys.nx
nu = 1
ny = 1
x0 = zeros(nx)
sim(sys, u, x0 = x0) = lsim(sys, u, 1:T, x0 = x0)[1]
sysn = c2d(resonant(ω0 = 1) * tf(1, [0.1, 1]), 1)

σu = 1e-6
σy = 1e-6

u  = randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y  = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d  = iddata(yn, un, 1)

sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, show_every=100, safe=true)
@test freqresptest(sys, sysh.sys) < 1e-2
@test Optim.minimum(opt) < T*1e-4

# test longer prediction horizon
sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, show_every=100, h=2, safe=true)
@test freqresptest(sys, sysh.sys) < 1
@test Optim.minimum(opt) < T*1e-4

predplot(sysh, d; h=10)


# Test with output nonlinearity
ynn = abs.(yn) .- 1
unn = un .- 1
dn  = iddata(ynn, unn, 1)[1:200]
output_nonlinearity = (y, p) -> y .= abs.(y) .- p[1]
input_nonlinearity = (u, p) -> u .= u .- p[2]

nlp = [0.9, 0.9]

using Optim.LineSearches
bfgs = LBFGS(
    alphaguess = LineSearches.InitialStatic(alpha = 0.001),
    # linesearch = LineSearches.BackTracking(),
)

regularizer = (p, P) -> 0#0.0001*sum(abs2, p)


for optimizer = [NelderMead() bfgs]
    for i = 1:50
        sysh, x0h, opt, nlph = ControlSystemIdentification.newpem(dn, nx; show_every=5000, safe=true, input_nonlinearity, output_nonlinearity, nlp, optimizer, regularizer)

        local either_or
        try
            either_or = min(hinfnorm(sys-sysh.sys)[1], hinfnorm(sys+sysh.sys)[1])
        catch
            either_or = 1e10
        end

        if either_or < 1 && Optim.minimum(opt) < T*1e-3 && abs(nlph[1] - 1) < 0.1 && abs(nlph[2] - 1) < 0.1
            @test true
            break
        end
        i == 50 && @test false
    end
end

optimizer = NelderMead()
for i = 1:50
    sysh, x0h, opt, nlph = ControlSystemIdentification.newpem(dn, nx; show_every=5000, safe=true, input_nonlinearity, output_nonlinearity, nlp, focus=:simulation, optimizer, regularizer)

    local either_or
    try
        either_or = min(hinfnorm(sys-sysh.sys)[1], hinfnorm(sys+sysh.sys)[1])
    catch
        either_or = 1e10
    end

    if either_or < 1 && Optim.minimum(opt) < T*1e-3 && abs(nlph[1] - 1) < 0.1 && abs(nlph[2] - 1) < 0.1
        @test true
        break
    end
    i == 50 && @test false
end

# Test with some noise
# Only measurement noise
σu = 0.0
σy = 0.1
u = randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d = iddata(yn, un, 1)
# sysh, x0h, opt = pem(d, nx = nx, focus = :prediction)
sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, focus = :prediction, show_every=1000, safe=true)
@test Optim.minimum(opt) < T*2σy^2 * T # A factor of 2 margin

# Only input noise
σu = 0.1
σy = 0.0
u = randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d = iddata(yn, un, 1)
sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, focus = :prediction, show_every=1000, safe=true)
@test Optim.minimum(opt) < T*1e-3 # Should depend on system gramian, but too lazy to figure out
@test freqresptest(sys, sysh.sys) < 0.5

## Both noises
σu = 0.02
σy = 0.02

u = 10randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d = iddata(yn, u, 1)
sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx+1, focus = :simulation, show_every=100, iterations=3000, h=10, safe=true)

# yh = predict(sysh, d; h=100)
yh = simulate(sysh, d)
@test yh ≈ predict(sysh, d) # since we estiamted using simulation focus there is no predictor
fit = ControlSystemIdentification.modelfit(y, yh)[]
@test fit > 50
# plot([y' yh'], label=fit)
#

@test Optim.minimum(opt) < T*2σy^2  # A factor of 2 margin
@test norm(sys - sysh.sys) < 1e-1

##

# Simulation error minimization
σu = 0.01
σy = 0.01

u = randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d = iddata(yn, un, 1)
# @time sysh, x0h, opt = pem(d, nx = nx, focus = :simulation)
@time sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, focus = :simulation, show_every=100, safe=true)
@test sysh.C * x0h ≈ sys.C * x0 atol = 0.3
@test Optim.minimum(opt) < T*0.01
# @test freqresptest(sys, sysh) < 1e-1


## MIMO
@testset "MIMO" begin
    Random.seed!(0)
    G = DemoSystems.doylesat()
    T = 1000
    Ts = 0.01
    sys = c2d(G, Ts)
    nx = sys.nx
    nu = sys.nu
    ny = sys.ny
    x0 = zeros(nx)
    sim(sys, u, x0 = x0) = lsim(sys, u; x0)[1]

    σy = 1e-1

    u  = randn(nu, T)
    y  = sim(sys, u, x0)
    yn = y .+ σy .* randn.()
    d  = iddata(yn, u, Ts)

    sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, show_every=100, safe=true)
    @test iszero(sysh.D)
    @test Optim.minimum(opt) < 30
    @test freqresptest(sys, sysh) < 0.4

    # bodeplot([sys, sysh])
    # predplot(sysh, d, x0h)

    yh = predict(sysh, d, x0h)
    @test mean(ControlSystemIdentification.nrmse(y, yh)) > 97


    sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, show_every=100, safe=true, h=3)
    @test iszero(sysh.D)
    @test Optim.minimum(opt) < 30
    @test freqresptest(sys, sysh) < 0.4

    # Non-zero D

    sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, show_every=10, zeroD = false, safe=true)
    if opt isa Optim.OptimizationResults
        @test Optim.minimum(opt) < 30
    end
    @test !iszero(sysh.D)
    @test freqresptest(sys, sysh) < 0.4

    # bodeplot([sys, sysh])
    # predplot(sysh, d, x0h)

    yh = predict(sysh, d, x0h)
    @test mean(ControlSystemIdentification.nrmse(y, yh)) > 96

end
# @error("Add tests for ny,nu > 1, also for all different keyword arguments")


@testset "Innovation model" begin
    @info "Testing Innovation model"
    ## Simulate data from an innovation model ans see if estimation recovers the true Kalman gain up to a similarity transform
    G = ssrand(2,2,3, Ts=1)
    K = kalman(G, I(G.nx), I(G.ny))
    sys = add_input(G, K, I(G.ny))

    T = 10000
    u = randn(2, T)
    e = 0.1randn(2, T)
    y = lsim(sys, [u; e]).y
    d = iddata(y, u, G.Ts)
    Gh = subspaceid(d, G.nx)
    Tr = find_similarity_transform(Gh, G)
    Gh2 = similarity_transform(Gh, Tr) # This should transform the model to the same coordinates as the true system

    @test Gh2.A ≈ G.A atol=0.2 rtol=0.2
    @test Gh2.K ≈ K atol=0.2 rtol=0.2

    Gh3,_ = ControlSystemIdentification.newpem(d, G.nx; sys0=Gh2, zeroD=false)
    Tr = find_similarity_transform(Gh3, G)
    Gh4 = similarity_transform(Gh3, Tr)

    @test Gh4.A ≈ G.A atol=0.2 rtol=0.2
    @test Gh4.K ≈ K atol=0.2 rtol=0.2
    @test_skip norm(Gh4.K-K) < norm(Gh2.K-K) # This works about 4/5
end

##
@testset "old PEM" begin
    @info "Testing old PEM"



using ControlSystemIdentification, Optim
using ControlSystemsBase.DemoSystems: resonant
Random.seed!(1)
T = 1000
sys = c2d(resonant(ω0 = 0.1) * tf(1, [0.1, 1]), 1)# generate_system(nx, nu, ny)
nx = sys.nx
nu = 1
ny = 1
x0 = zeros(nx)
sim(sys, u, x0 = x0) = lsim(sys, u, 1:T, x0 = x0)[1]
sysn = c2d(resonant(ω0 = 1) * tf(1, [0.1, 1]), 1)

σu = 1e-6
σy = 1e-6

u  = randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y  = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d  = iddata(yn, un, 1)

# using BenchmarkTools
# @btime begin
# Random.seed!(0)
sysh, x0h, opt = pem(d, nx = nx, focus = :prediction, iterations=5000)
# sysh, opt = ControlSystemIdentification.newpem(d, nx, optimizer=LBFGS(), safe=true)
# bodeplot([sys,ss(sysh)], exp10.(range(-3, stop=log10(pi), length=150)), legend=false)
# end
# 462ms 121 29
# 296ms
# 283ms
# 173ms
@test sysh.C * x0h ≈ sys.C * x0 atol = 0.1
# @test freqresptest(sys, ss(sysh)) < 1e-2
# yh = sim(sysh, u, x0h)
@test Optim.minimum(opt) < 1e-2

# Test with some noise
# Only measurement noise
σu = 0.0
σy = 0.1
u = randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d = iddata(yn, un, 1)
sysh, x0h, opt = pem(d, nx = nx, focus = :prediction)
# sysh, opt = ControlSystemIdentification.newpem(d, nx, focus = :prediction, safe=true)
@test sysh.C * x0h ≈ sys.C * x0 atol = 0.1
@test Optim.minimum(opt) < 2σy^2 * T # A factor of 2 margin
# @test freqresptest(sys, sysh) < 1e-1

# Only input noise
σu = 0.1
σy = 0.0
u = randn(nu, T)
un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
y = sim(sys, un, x0)
yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)
d = iddata(yn, un, 1)
@time sysh, x0h, opt = pem(d, nx = nx, focus = :prediction)
# sysh, opt = ControlSystemIdentification.newpem(d, nx, focus = :prediction, safe=true)
@test sysh.C * x0h ≈ sys.C * x0 atol = 0.1
@test Optim.minimum(opt) < 1e-3*T # Should depend on system gramian, but too lazy to figure out

end


@testset "structured_pem" begin
    @info "Testing structured_pem"
    constructor = function (p)
        Mα, Mq, Mδe, Zα, Zq, Zδe = p
        V = 30.2
        A = [
            Mq Mα
            (1+Zq / V) Zα/V
        ]
        B = [Mδe; Zδe / V]
        return ss(A, B, I, 0)
    end

    # True Parameters
    Mα_true = -83.17457223750834
    Mq_true = -4.0485957994781785
    Mδe_true = -80.71377329163104
    Zα_true = -115.91677356408941
    Zq_true = -0.573560626095269
    Zδe_true = 32.13261325199936

    Ts = 0.01
    t = 0:Ts:10

    p_true = [Mα_true, Mq_true, Mδe_true, Zα_true, Zq_true, Zδe_true]
    p0 = [Mα_true, Mq_true, Mδe_true, Zα_true, Zq_true, Zδe_true] .* 1.2

    P_true = constructor(p_true)
    u = sign.(sin.((1 / 3 * t)')) .+ sign.(sin.((1 / 2 * t)'))
    res_true = lsim(P_true, u, t)
    d = iddata(res_true)

    nx = 2
    function regularizer(p, _)
        sum(abs2, p.K)
    end

    res = ControlSystemIdentification.structured_pem(d, nx; focus=:prediction, p0, constructor, regularizer, show_trace = false, show_every = 1, iterations=300)
    p_est = res.res.minimizer.p
    @test norm(p_est - p_true) < 1e-6

    # res = ControlSystemIdentification.structured_pem(d, nx; focus=:prediction, p0=0.98p_true, constructor, regularizer, show_trace = true, show_every = 1, iterations=300000, h=6, optimizer=NelderMead())
    # p_est = res.res.minimizer.p
    # @test norm(p_est - p_true)/norm(p_true) < 1e-2 # Severe convergence problems here, but it does eventually converge using NelderMead The test is deactivated since it takes a long time

    res = ControlSystemIdentification.structured_pem(d, nx; focus=:simulation, p0, constructor, regularizer, show_trace = false, show_every = 1, iterations=300)
    p_est = res.res.minimizer.p
    @test norm(p_est - p_true) < 1e-6

end


@testset "structured_pem covariance scaling" begin
    @info "Testing structured_pem covariance scaling against bootstrap (ny=1 and ny=3)"

    Ts_b = 0.1
    nT_b = 200
    t_b = 0:Ts_b:Ts_b*(nT_b-1)
    σ_b = 0.3
    N_reps = 50

    Random.seed!(0)
    u_b = randn(1, nT_b)

    function bootstrap_compare(constructor, p_true, seed_offset)
        y_clean = lsim(c2d(constructor(p_true), Ts_b), u_b, t_b).y
        p_ests   = zeros(length(p_true), N_reps)
        var_ests = zeros(length(p_true), N_reps)
        for rep in 1:N_reps
            Random.seed!(seed_offset + rep)
            d_rep = iddata(y_clean .+ σ_b .* randn(size(y_clean)), u_b, Ts_b)
            res = ControlSystemIdentification.structured_pem(
                d_rep, 1; focus=:simulation, p0=p_true, constructor,
                show_trace=false, iterations=100,
            )
            p_ests[:, rep]   = collect(res.res.minimizer.p)
            var_ests[:, rep] = diag(inv(res.Λ()))[1:length(p_true)]
        end
        vec(mean(var_ests, dims=2)), vec(var(p_ests, dims=2))
    end

    # --- ny = 1 (catches the missing factor of ½ — buggy formula would give ratio ≈ 0.5) ---
    constructor_1 = function (p)
        a, b = p
        ss(reshape([a], 1, 1), reshape([b], 1, 1), reshape([1.0], 1, 1), 0)
    end
    mean_est_1, emp_var_1 = bootstrap_compare(constructor_1, [-1.0, 1.0], 100)
    @test 0.6 < mean_est_1[1] / emp_var_1[1] < 1.7
    @test 0.6 < mean_est_1[2] / emp_var_1[2] < 1.7

    # --- ny = 3 (catches the T vs T·ny error — buggy formula would give ratio ≈ 1.5) ---
    C_3 = reshape([1.0, 0.5, -0.3], 3, 1)
    constructor_3 = function (p)
        a, b = p
        ss(reshape([a], 1, 1), reshape([b], 1, 1), C_3, zeros(3, 1))
    end
    mean_est_3, emp_var_3 = bootstrap_compare(constructor_3, [-1.0, 1.0], 200)
    @test 0.6 < mean_est_3[1] / emp_var_3[1] < 1.7
    @test 0.6 < mean_est_3[2] / emp_var_3[2] < 1.7
end


## Issue https://github.com/baggepinnen/ControlSystemIdentification.jl/issues/178

@testset "Issue 178" begin
    # Generate some data from the system
    Random.seed!(1)
    T = 200
    sys = c2d(resonant(ω0 = 0.1) * tf(1, [0.1, 1]), 1)# generate_system(nx, nu, ny)
    nx = sys.nx
    nu = 1
    ny = 1
    x0 = zeros(nx)
    sim(sys, u, x0 = x0) = lsim(sys, u, 1:T, x0 = x0)[1]
    sysn = c2d(resonant(ω0 = 1) * tf(1, [0.1, 1]), 1)

    σu = 1e-2 # Input noise standard deviation
    σy = 1e-3 # Output noise standard deviation

    u  = randn(nu, T)
    un = u + sim(sysn, σu * randn(size(u)), 0 * x0)
    y  = sim(sys, un, x0)
    yn = y + sim(sysn, σy * randn(size(u)), 0 * x0)

    # Nonlinear output transformation
    ynn = abs.(yn)
    d  = iddata(ynn, un, 1)
    output_nonlinearity = (y, p) -> y .= abs.(y)
    p0 = [0.4]
    input_nonlinearity = (u, p) -> u .= (u .> p[1]*p[1]).*(u .- p[1]*p[1])


    # Just test that the optimization does not error
    sysh, x0h, opt = newpem(d, nx; output_nonlinearity, input_nonlinearity, nlp=p0, show_trace=false, focus = :simulation)
    @test x0h isa Vector
end

@testset "newpem uncertainty" begin
    using MonteCarloMeasurements: Particles, pmean, pstd, vecindex, @unsafe
    Ts = 0.1
    G = ss(c2d(tf(1, [1, 0.4, 1]), Ts))
    N = 2000
    u = randn(MersenneTwister(0), 1, N)
    y = lsim(G, u).y .+ 0.05 .* randn(MersenneTwister(1), 1, N)
    d = iddata(y, u, Ts)

    r0 = newpem(d, 2; show_trace = false)
    r = newpem(d, 2; show_trace = false, uncertainty = Val(true), nparticles = 50, rng = MersenneTwister(2))
    @test keys(r) == (:sys, :x0, :res, :nlp, :sysp)
    sysh, x0h, opt = r # positional destructuring as for uncertainty = Val(false)
    @test sysh === r.sys
    # The nominal result is unchanged by the uncertainty computation
    @test r.sys.A == r0.sys.A && r.sys.B == r0.sys.B && r.sys.C == r0.sys.C && r.sys.K == r0.sys.K
    @test r.x0 == r0.x0
    @test Optim.minimizer(r.res) == Optim.minimizer(r0.res)

    sysp = r.sysp
    @test sysp isa ControlSystemIdentification.PredictionStateSpace
    @test eltype(sysp.A) == Particles{Float64, 50}
    @test size(sysp.A) == (2, 2) && size(sysp.B) == (2, 1) && size(sysp.C) == (1, 2) && size(sysp.K) == (2, 1)
    @test size(sysp.D) == (1, 1) && all(iszero, pmean.(sysp.D))
    @test sysp.R ≈ [0.05^2;;] rtol = 0.1 # the sample covariance of the prediction errors with the estimated initial state
    @test r.sys.R ≈ [0.05^2;;] rtol = 0.1 # the nominal innovation covariance is not inflated by the initial transient
    @test r.sys.R ≈ sysp.R
    @test all(pmean.(sysp.S) .≈ pmean.(sysp.K) * sysp.R)
    # The particles are perturbations of the nominal parametrization: A is tridiagonal and the mean is close to the nominal model
    @test maximum(abs, pmean.(sysp.A) - r.sys.A) < 0.01
    @test maximum(abs, pmean.(sysp.C) - r.sys.C) < 0.1 * maximum(abs, r.sys.C)
    A1 = vecindex.(sysp.A, 1)
    @test size(A1) == (2, 2)

    # Reproducibility with a seeded random number generator
    r2 = newpem(d, 2; show_trace = false, uncertainty = Val(true), nparticles = 50, rng = MersenneTwister(2))
    @test all(vecindex.(r2.sysp.A, 7) .== vecindex.(sysp.A, 7))
    @test all(vecindex.(r2.sysp.K, 7) .== vecindex.(sysp.K, 7))
    r3 = newpem(d, 2; show_trace = false, uncertainty = Val(true), nparticles = 50, rng = MersenneTwister(3))
    @test vecindex.(r3.sysp.A, 7) != vecindex.(sysp.A, 7)

    # The names of the returned fields are inferred from the type of `uncertainty`
    inferred_keys(U) = Base.unwrap_unionall(only(Base.return_types(Core.kwcall, Tuple{@NamedTuple{show_trace::Bool, uncertainty::U}, typeof(newpem), typeof(d), Int}))).parameters[1]
    @test inferred_keys(Val{true}) == (:sys, :x0, :res, :nlp, :sysp)
    @test inferred_keys(Val{false}) == (:sys, :x0, :res, :nlp)

    # Unsupported settings
    @test_throws ArgumentError newpem(d, 2; show_trace = false, uncertainty = Val(true), focus = :simulation)
    @test_throws ArgumentError newpem(d, 2; show_trace = false, uncertainty = Val(true), h = 2)
    @test_throws ArgumentError newpem(d, 2; show_trace = false, uncertainty = Val(true), metric = abs)
    @test_throws ArgumentError newpem(d, 2; show_trace = false, uncertainty = Val(1))
    @test_throws ArgumentError newpem(d, 2; show_trace = false, weighting = :foo)
    @test_throws ArgumentError newpem(d, 2; show_trace = false, weighting = :ml, focus = :simulation)
    @test_throws ArgumentError newpem(d, 2; show_trace = false, weighting = :ml, h = 2)
    @test_throws ArgumentError newpem(d, 2; show_trace = false, weighting = :ml, metric = abs)

    # For a single output, the maximum-likelihood weighting is a scalar and leaves the estimate unchanged
    rml = newpem(d, 2; show_trace = false, weighting = :ml)
    @test freqresptest(r.sys.sys, rml.sys.sys) < 1e-4
    @test rml.sys.R ≈ r.sys.R rtol = 1e-4

    # The prediction errors are invariant along the similarity directions, which are removed from the covariance
    let p = Optim.minimizer(r.res)
        Z = ControlSystemIdentification.tridiagonal_similarity_directions(p, 1, 1, 2, true, 0)
        @test size(Z, 2) == 3 * 2 - 2
    end

    # Multiple inputs and outputs, nonzero D
    Gm = ss(c2d(ss(tf(1, [1, 0.4, 1])) * [1 0.5] , Ts))
    Gm = [Gm; 0.5Gm]
    um = randn(MersenneTwister(4), 2, N)
    ym = lsim(Gm, um).y .+ 0.05 .* randn(MersenneTwister(5), 2, N)
    dm = iddata(ym, um, Ts)
    rm = newpem(dm, 2; show_trace = false, zeroD = false, uncertainty = Val(true), nparticles = 30, rng = MersenneTwister(6))
    @test size(rm.sysp.D) == (2, 2) && eltype(rm.sysp.D) == Particles{Float64, 30}
    @test all(pstd.(rm.sysp.D) .> 0)
    @test size(rm.sysp.K) == (2, 2)

    # Finite-difference Jacobian with autodiff = AutoFiniteDiff()
    rf = newpem(d, 2; show_trace = false, uncertainty = Val(true), nparticles = 50, rng = MersenneTwister(2), autodiff = ControlSystemIdentification.AutoFiniteDiff())
    @test eltype(rf.sysp.A) == Particles{Float64, 50}
    let p = Optim.minimizer(rf.res), errfun = p -> vec(lsim(ControlSystemsBase.observer_predictor(ControlSystemIdentification.PredictionStateSpace(ControlSystemIdentification.vec2modal(p, 1, 1, 2, Discrete(Ts), true, true, zeros(1, 1), zeros(2, 1), 0)[1:2]..., 0, 0)), ControlSystemIdentification.predictiondata(d); x0 = p[end-1:end]).y .- d.y)
        Σa = ControlSystemIdentification.pem_parameter_covariance(errfun, p, 1, 1, 2, true, 0)[1]
        Σf = ControlSystemIdentification.pem_parameter_covariance(errfun, p, 1, 1, 2, true, 0, ControlSystemIdentification.AutoFiniteDiff())[1]
        @test Σf ≈ Σa rtol = 1e-3
    end

    # Parameters that are not locally identifiable: an input gain that B compensates
    @test_throws ErrorException newpem(d, 2; show_trace = false, uncertainty = Val(true), input_nonlinearity = (u, p) -> u .*= p[1], nlp = [1.0], iterations = 50)

    # Multiple outputs with different noise levels: the covariance of the unweighted criterion, and the efficiency and covariance of the maximum-likelihood weighting
    let N = 2000, σ = [0.1, 1.0], G1 = ss(0.9, 1, [1; 1;;], 0, 1)
        u1 = randn(MersenneTwister(7), 1, N)
        poles_est, poles_std, poles_est_ml, poles_std_ml = (Float64[] for _ in 1:4)
        for i in 1:30
            y1 = lsim(G1, u1).y .+ σ .* randn(MersenneTwister(200 + i), 2, N)
            est = newpem(iddata(y1, u1, 1), 1; show_trace = false, uncertainty = Val(true), nparticles = 200, rng = MersenneTwister(i))
            push!(poles_est, est.sys.A[1])
            push!(poles_std, pstd(est.sysp.A[1]))
            est = newpem(iddata(y1, u1, 1), 1; show_trace = false, uncertainty = Val(true), nparticles = 200, rng = MersenneTwister(i), weighting = :ml)
            push!(poles_est_ml, est.sys.A[1])
            push!(poles_std_ml, pstd(est.sysp.A[1]))
        end
        ratio = sqrt(mean(abs2, poles_std)) / std(poles_est)
        ratio_ml = sqrt(mean(abs2, poles_std_ml)) / std(poles_est_ml)
        efficiency = std(poles_est_ml) / std(poles_est)
        @info "newpem uncertainty, two outputs with different noise levels, predicted / empirical pole standard deviation" ratio ratio_ml efficiency
        @test 0.7 < ratio < 1.4
        @test 0.7 < ratio_ml < 1.4
        @test efficiency < 0.7 # the noisy output receives a smaller weight
    end

    # A refit that does not converge terminates the reweighting with a warning
    @test_logs (:warn, r"refit") match_mode = :any newpem(dm, 2; show_trace = false, weighting = :ml, iterations = 1)

    # The innovation covariance includes the nonlinearities, also for focus = :simulation, where K = 0 and S = K*R
    let
        yo = d.y .+ 5
        rs = newpem(iddata(yo, d.u, Ts), 2; show_trace = false, focus = :simulation, sys0 = r.sys.sys, output_nonlinearity = (y, p) -> (y .+= 5))
        @test rs.sys.R[1] < 4 * 0.05^2
        @test all(iszero, rs.sys.K) && all(iszero, rs.sys.S)
    end

    # Maximum-likelihood weighting with correlated output noise: invariance to an invertible transformation of the outputs
    let N = 2000, Gm2 = [1; 0.5;;] * ss(c2d(tf(1, [1, 0.4, 1]), Ts))
        u2 = randn(MersenneTwister(8), 1, N)
        Ln = [0.05 0; 0.4 0.5]
        y2 = lsim(Gm2, u2).y .+ Ln * randn(MersenneTwister(9), 2, N)
        M = [1 0.5; 0 2]
        est = newpem(iddata(y2, u2, Ts), 2; show_trace = false, weighting = :ml)
        estM = newpem(iddata(M * y2, u2, Ts), 2; show_trace = false, weighting = :ml)
        @test estM.sys.R ≈ M * est.sys.R * M' rtol = 1e-3
        @test freqresptest(M * est.sys.sys, estM.sys.sys) < 1e-2
        # The one-step predictions, which depend on all of A, B, C, K and x0, transform with M
        yp = predict(est.sys, iddata(y2, u2, Ts), est.x0)
        ypM = predict(estM.sys, iddata(M * y2, u2, Ts), estM.x0)
        @test norm(ypM - M * yp) / norm(M * yp) < 1e-3
        # The covariance computation is invariant to a scaling of the output weight
        let p = Optim.minimizer(est.res)
            errfun = p -> begin
                s, k, x0, _ = ControlSystemIdentification.vec2modal(p, 2, 1, 2, Discrete(Ts), true, true, zeros(2, 1), zeros(2, 2), 0)
                vec(lsim(ControlSystemsBase.observer_predictor(ControlSystemIdentification.PredictionStateSpace(s, k, 0, 0)), ControlSystemIdentification.predictiondata(iddata(y2, u2, Ts)); x0).y .- y2)
            end
            Lw = cholesky(Hermitian(est.sys.R)).L
            Σ1 = ControlSystemIdentification.pem_parameter_covariance(errfun, p, 2, 1, 2, true, 0, ControlSystemIdentification.AutoForwardDiff(), Lw)[1]
            Σ2 = ControlSystemIdentification.pem_parameter_covariance(errfun, p, 2, 1, 2, true, 0, ControlSystemIdentification.AutoForwardDiff(), 3 * Lw)[1]
            Σ0 = ControlSystemIdentification.pem_parameter_covariance(errfun, p, 2, 1, 2, true, 0)[1]
            @test Σ2 ≈ Σ1
            @test tr(Σ1) < tr(Σ0) # the weight Λ⁻¹ gives the smallest asymptotic covariance
        end
        # The estimate has a smaller innovation covariance determinant than the unweighted estimate
        est0 = newpem(iddata(y2, u2, Ts), 2; show_trace = false)
        @test logdet(est.sys.R) < logdet(est0.sys.R)
    end

    # Calibration: the standard deviation of the magnitude of the frequency response predicted by the particles is compared to the standard deviation over noise realizations
    w = [0.3, 1.0, 3.0]
    M = 30
    results = map(1:M) do i
        yi = lsim(G, u).y .+ 0.05 .* randn(MersenneTwister(100 + i), 1, N)
        di = iddata(yi, u, Ts)
        est = newpem(di, 2; show_trace = false, uncertainty = Val(true), nparticles = 100, rng = MersenneTwister(i))
        mp = @unsafe bodev(est.sysp, w; balance = false)[1]
        (vec(bodev(est.sys, w)[1]), pstd.(vec(mp)))
    end
    emp = vec(std(reduce(hcat, first.(results)), dims = 2))
    pred = vec(sqrt.(mean(abs2, reduce(hcat, last.(results)), dims = 2)))
    ratio = pred ./ emp
    @info "newpem uncertainty calibration, predicted / empirical standard deviation" ratio
    @test all(0.7 .< ratio .< 1.4)
end
