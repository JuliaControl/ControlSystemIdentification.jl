using ControlSystemIdentification, Random, ControlSystemsBase, Test, Statistics, Plots

Random.seed!(1)
##
T           = 100000
h           = 1
t           = range(0, step = h, length = T)
sim(sys, u) = lsim(c2d(sys, h), u, t)[1]
σy          = 0.5
sys         = tf(1, [1, 2 * 0.1, 0.1])
ωn          = sqrt(0.3)
sysn        = tf(σy * ωn, [1, 2 * 0.1 * ωn, ωn^2])

u  = randn(1,T)
y  = sim(sys, u)
yn = y + sim(sysn, randn(size(u)))
d  = iddata(y, u, h)
dn = iddata(yn, u, 1)

# using BenchmarkTools
# @btime begin
# Random.seed!(0)
k = coherence(d)
@test mean(k.r) > 0.98

k = coherence(dn)
kcorr = coherence(dn, method=:corr, σ=0.01)

@test all(k.r[1:10] .> 0.9)
@test k.r[end-1] > 0.5

@test all(kcorr.r[1:10] .> 0.9)
@test kcorr.r[end-1000] > 0.3 # This series is much longer than with Welch method

i = findfirst(k.w .> ωn)
@test mean(k.r[i .+ (-2:5)]) < 0.6
G, N = tfest(dn, 0.02)
G2, N2 = tfest(dn, method=:welch)
@test ControlSystemsBase.issiso(G) 
noisemodel = innovation_form(ss(sys), syse = ss(sysn))
noisemodel.D .*= 0
bodeplot(
    [sys, sysn],
    exp10.(range(-3, stop = log10(pi), length = 200)),
    layout    = (1, 4),
    plotphase = false,
    subplot   = [1, 2],
    size      = (3 * 800, 600),
    linecolor = :blue,
)#, ylims=(0.1,300))

coherenceplot!(dn, subplot = 3)
crosscorplot!(dn, -10:100, subplot = 4)
plot!(G, subplot = 1, lab = "G Est", alpha = 0.3, title = "Process model")
plot!(√N, subplot = 2, lab = "N Est", alpha = 0.3, title = "Noise model")

plot!(G2, subplot = 1, lab = "G Est W", alpha = 0.3, title = "Process model")
plot!(√N2, subplot = 2, lab = "N Est W", alpha = 0.3, title = "Noise model")



@testset "multiple coherence" begin
    @info "Testing multiple coherence"
    nu = 2
    nx = 2
    ny = 1
    N = 10000
    u = randn(nu, N)
    sys = ssrand(ny, nu, nx, Ts=1, proper=true)
    sys.B .= I(nu)
    y, t, x = lsim(sys, u)
    y .+= sin.(1 .* t')
    d = iddata(y, u, 1)
    c = coherence(d)
    plot(c, yscale=:identity)
    coherenceplot(d)

    @test mean(c.r) > 0.95
    using ControlSystemIdentification: rad
    @test minimum(c[0.99rad:1.01rad].r) < 0.2 # low coherence at disturbance frequency
end




for op in (+, -, *, /)
    @test op(G, G) isa FRD
end



ω = exp10.(LinRange(-2, 2, 100))
P, C = tf(1.0, [1, 1]), pid(1, 1)
S, D, N, T = gangoffour(P, C)
S2, D2, N2, T2 = gangoffour(FRD(ω, P), FRD(ω, C))

@test ninputs(S2) == noutputs(S2) == 1
@test size(S2) == (1, 1)
@test S2 == S2
@test FRD(ω, S) ≈ S2
@test FRD(ω, D) ≈ D2
@test FRD(ω, N) ≈ N2
@test FRD(ω, T) ≈ T2

@test FRD(ω, P)*P ≈ FRD(ω, P)*FRD(ω, P)
@test FRD(ω, P)-P ≈ FRD(ω, P)-FRD(ω, P)
@test FRD(ω, P)+P ≈ FRD(ω, P)+FRD(ω, P)
@test FRD(ω, P)/ss(P) ≈ FRD(ω, P)/FRD(ω, P) 
@test FRD(ω, P)/P ≈ FRD(ω, P)/FRD(ω, P)

P = ss(P)
@test FRD(ω, P)*P ≈ FRD(ω, P)*FRD(ω, P)
@test FRD(ω, P)-P ≈ FRD(ω, P)-FRD(ω, P)
@test FRD(ω, P)+P ≈ FRD(ω, P)+FRD(ω, P)
@test FRD(ω, P)/ss(P) ≈ FRD(ω, P)/FRD(ω, P) 
@test FRD(ω, P)/P ≈ FRD(ω, P)/FRD(ω, P)


## Algebra
G = tf(1, [1, 2])
w = exp10.(LinRange(-2, 2, 20))
Gf = FRD(w, G)

@test feedback(Gf, 1) ≈ FRD(w, feedback(G, 1))
@test feedback(1, Gf) ≈ FRD(w, feedback(1, G))

@test feedback(Gf, Gf) ≈ FRD(w, feedback(G, G))

@test feedback(Gf, G) ≈ FRD(w, feedback(G, G))
@test feedback(G, Gf) ≈ FRD(w, feedback(G, G))


## Indexing
Gf[0.011rad:0.03rad] == Gf[2:3]
Gf[(0.011/2pi)Hz:(0.03/2pi)Hz] == Gf[2:3]


## MIMO
G = ss(tf(1, [1,1,1]))
G = let (A,B,C,D) = ssdata(G)
    ss(A,B,I(2),0)
end
G = c2d(G, 0.01)


T = 1000
u = randn(1,T)
res = lsim(G, u)
d = iddata(res)
H,N = tfest(d)
@test size(H.r,1) == 2
@test size(H.r,2) == 1
@test size(H.r,3) == T

@test !ControlSystemsBase.issiso(H)
plot(H, plotphase=true)

@test H.Ts == G.Ts
H5 = H[1:5]
@test H5.w == H.w[1:5]
@test H5.r == H.r[:,:,1:5]


## MIMO
ny,nu,nx = 2,3,4                     # number of outputs, inputs and states
Ts = 1                                  # Sample time
G = ssrand(ny,nu,nx; Ts, proper=true);  # Generate a random system

N = 200                                 # Number of frequency points
w = range(1e-6, stop=pi/Ts-1/N, length=N)  # Frequency vector

frd = FRD(w, G);                        # Build a frequency-response data object
@test frd.r == freqresp(G, w)
@test frd.w == w
@test size(frd) == (ny, nu)

@test bode(frd) == bode(G, w)
@test nyquist(frd) == nyquist(G, w)
@test ControlSystemsBase.iscontinuous(frd)
@test freqresp(frd, w; balance = false) == freqresp(frd)

@test size([frd frd]) == (ny, 2nu)
@test size([frd; frd]) == (2ny, nu)
@test size([frd frd; frd frd]) == (2ny, 2nu)
@test size([frd frd], 1) == ny
@test size([frd frd], 2) == 2nu
@test_throws ArgumentError size([frd frd], 3)

# Tests for FRD printing
littlefrd = FRD([1, 2], [im, 2*im])
@test_nowarn show(littlefrd)
@testset "Welch estimation over multiple data segments" begin
    @info "Testing Welch estimation over multiple data segments"
    Random.seed!(0)
    G = tf([1, 0.5], [1, -0.9, 0.5], 1)
    nw = 256
    kw = (; n = nw, noverlap = nw ÷ 2, window = DSP.hanning)

    # A single segment gives the same result as the single-dataset method
    u1 = randn(1, 3000)
    d1 = iddata(lsim(G, u1)[1] .+ 0.1 .* randn(1, 3000), u1, 1)
    H1, N1 = tfest(d1; method = :welch, kw...)
    Hv, Nv = tfest([d1]; kw...)
    @test Hv.w == H1.w
    @test Hv.r ≈ H1.r
    @test Nv.r ≈ N1.r
    @test coherence([d1]; kw...).r ≈ coherence(d1; kw...).r
    @test tfest([d1])[1].r ≈ tfest(d1, method = :welch)[1].r # default window length
    @test coherence([d1]).r ≈ coherence(d1).r

    # Several segments of different lengths give the result of summing the Welch windows
    # of all segments; a segment shorter than the window contributes nothing
    lengths = [3000, 1700, 900, 2600, nw - 1]
    ds = map(lengths) do N
        u = randn(1, N)
        iddata(lsim(G, u)[1] .+ 0.2 .* randn(1, N), u, 1)
    end
    sums = [CSI.wcfft(vec(d.y), vec(d.u); kw...) for d in ds[1:end-1]]
    Syy = sum(s[1] for s in sums)
    Suu = sum(s[2] for s in sums)
    Syu = sum(s[3] for s in sums)
    Ryy, Ruu, Ryu = CSI.wcfft([vec(d.y) for d in ds], [vec(d.u) for d in ds]; kw...)
    @test Ryy ≈ Syy
    @test Ruu ≈ Suu
    @test Ryu ≈ Syu
    H, N = tfest(ds; kw...)
    @test H.r ≈ Syu ./ Suu
    win = DSP.hanning(nw)
    nwin = sum(length(1:nw÷2:N-nw+1) for N in lengths[1:end-1])
    @test N.r ≈ (Syy .- abs2.(Syu) ./ Suu) ./ (nwin * sum(abs2, win))
    @test coherence(ds; kw...).r ≈ abs2.(Syu) ./ (Suu .* Syy)

    # A known transfer function is recovered from several noisy segments
    ds = map(1:20) do _
        N = rand(1000:4000)
        u = randn(1, N)
        iddata(lsim(G, u)[1] .+ 0.1 .* randn(1, N), u, 1)
    end
    H, N = tfest(ds; kw...)
    k = coherence(ds; kw...)
    band = findall(w -> 0 < w < 2, H.w) # the band where the output is dominated by the input
    Gtrue = vec(freqresp(G, H.w[band]))
    @test maximum(abs.(H.r[band] .- Gtrue) ./ abs.(Gtrue)) < 0.05
    @test minimum(k.r[band]) > 0.95

    # Multiple outputs are handled output by output
    dsm = [iddata([vec(d.y) vec(d.y)]', d.u, 1) for d in ds[1:3]]
    Hm, Nm = tfest(dsm; kw...)
    Hs, Ns = tfest(ds[1:3]; kw...)
    @test size(Hm.r) == (2, 1, length(Hs.w))
    @test Hm.r[2, 1, :] ≈ Hs.r

    # Plotting the pooled coherence
    @test_nowarn coherenceplot(ds, kw)
    @test_nowarn coherenceplot(ds, (; kw..., uncertainty = Val(:analytic)))
    @test_nowarn coherenceplot(dsm, kw) # multiple outputs, one series per output
    @test_throws ArgumentError coherenceplot(CSI.AbstractIdData[])

    # Errors
    @test_throws ArgumentError tfest(ds; method = :corr)
    @test_throws ArgumentError coherence(ds; method = :corr)
    @test_throws ArgumentError tfest([ds[1], iddata(ds[2].y, ds[2].u, 2)]; kw...)
    @test_throws ArgumentError tfest(ds[1:2]; n = 10^5)
end

@testset "Jackknife uncertainty of tfest and coherence" begin
    @info "Testing jackknife uncertainty of tfest and coherence"
    Random.seed!(0)
    G = tf([1, 0.5], [1, -0.9, 0.5], 1)
    nw = 256
    kw = (; n = nw, noverlap = nw ÷ 2, window = DSP.hanning)
    function simulate_data(N, σn)
        u = randn(1, N)
        iddata(lsim(G, u)[1] .+ σn .* randn(1, N), u, 1)
    end
    d = simulate_data(4000, 0.5)

    # The estimates are unaffected by the uncertainty option
    H0, N0 = tfest(d; method = :welch, kw...)
    H, N, σH = tfest(d; method = :welch, uncertainty = Val(true), kw...)
    @test H.r ≈ H0.r
    @test N.r ≈ N0.r
    @test σH.w == H.w
    @test eltype(σH.r) <: Real
    @test all(≥(0), σH.r)
    κ0 = coherence(d; kw...)
    κ, σκ = coherence(d; uncertainty = Val(true), kw...)
    @test κ.r ≈ κ0.r
    @test σκ.w == κ.w
    @test all(≥(0), σκ.r)
    @test tfest(d; method = :welch, uncertainty = Val(false), kw...) isa Tuple{FRD, FRD}
    @test coherence(d; uncertainty = Val(false), kw...) isa FRD

    # Manual delete-one jackknife over the Welch windows
    Pyy, Puu, Pyu = CSI.wcfft_windows([vec(d.y)], [vec(d.u)]; kw...)
    Syy, Suu, Syu = CSI.wcfft(vec(d.y), vec(d.u); kw...)
    @test vec(sum(Pyy, dims = 2)) ≈ Syy
    @test vec(sum(Pyu, dims = 2)) ≈ Syu
    K = size(Pyu, 2)
    Hj = [(Syu .- Pyu[:, k]) ./ (Suu .- Puu[:, k]) for k in 1:K]
    Hjm = mean(Hj)
    @test σH.r ≈ sqrt.((K - 1) / K .* sum(h -> abs2.(h .- Hjm), Hj))

    # The jackknife standard deviation agrees with the spread over independent realizations
    Hs = Vector{ComplexF64}[]
    σHs = Vector{Float64}[]
    κs = Vector{Float64}[]
    σκs = Vector{Float64}[]
    for i in 1:100
        di = simulate_data(4000, 0.5)
        Hi, _, σHi = tfest(di; method = :welch, uncertainty = Val(true), kw...)
        κi, σκi = coherence(di; uncertainty = Val(true), kw...)
        push!(Hs, Hi.r); push!(σHs, σHi.r); push!(κs, κi.r); push!(σκs, σκi.r)
    end
    inner = 2:length(H.w)-1 # the jackknife estimate of a real-valued periodogram is not representative at 0 and the Nyquist frequency
    Hm = reduce(hcat, Hs)
    σH_mc = vec(sqrt.(sum(abs2, Hm .- mean(Hm, dims = 2), dims = 2) ./ (size(Hm, 2) - 1)))
    rH = mean(σHs)[inner] ./ σH_mc[inner]
    @test 0.8 < median(rH) < 1.25
    @test all(r -> 0.6 < r < 1.6, rH)
    σκ_mc = vec(std(reduce(hcat, κs), dims = 2))
    rκ = mean(σκs)[inner] ./ σκ_mc[inner]
    @test 0.8 < median(rκ) < 1.25
    @test all(r -> 0.6 < r < 1.6, rκ)

    # The uncertainty decreases with the amount of data
    _, _, σH_long = tfest(simulate_data(40000, 0.5); method = :welch, uncertainty = Val(true), kw...)
    @test median(σH_long.r[inner] ./ σH.r[inner]) < 0.5

    # Multiple outputs
    dm = iddata([vec(d.y) vec(d.y)]', d.u, 1)
    Hm2, Nm2, σHm2 = tfest(dm; method = :welch, uncertainty = Val(true), kw...)
    @test size(σHm2.r) == (2, 1, length(H.w))
    @test σHm2.r[2, 1, :] ≈ σH.r
    @test Hm2.r[1, 1, :] ≈ H.r

    # Multiple data segments
    d2 = simulate_data(3000, 0.5)
    Hv, Nv, σHv = tfest([d, d2]; uncertainty = Val(true), kw...)
    @test Hv.r ≈ tfest([d, d2]; kw...)[1].r
    _, σH1 = tfest([d]; uncertainty = Val(true), kw...)[[1, 3]]
    @test σH1.r ≈ σH.r
    κv, σκv = coherence([d, d2]; uncertainty = Val(true), kw...)
    @test κv.r ≈ coherence([d, d2]; kw...).r
    @test coherence([d]; uncertainty = Val(true), kw...)[2].r ≈ σκ.r

    # Multiple inputs
    u2 = randn(2, 4000)
    y2 = lsim(ss(G), u2[1:1, :])[1] .+ 0.5 .* lsim(ss(G), u2[2:2, :])[1] .+ randn(1, 4000)
    dmi = iddata(y2, u2, 1)
    κmi, σκmi = coherence(dmi; uncertainty = Val(true), n = nw)
    @test κmi.r ≈ coherence(dmi; n = nw).r
    @test all(≥(0), σκmi.r)
    @test 0 < median(σκmi.r) < 0.2

    # A dominant window does not cause cancellation in the delete-one sums
    ud = [1e9, 0, 1, 0, 1, 0]
    yd = [1e9, 0, 1, 0, 3, 0]
    dd = iddata(yd, ud, 1)
    Hd, _, σHd = tfest(dd; method = :welch, uncertainty = Val(true), n = 2, noverlap = 0, window = nothing)
    Hdj = [2.0, 1.0, 1.0] # transfer estimates with window 1, 2 and 3 deleted, at zero frequency
    @test σHd.r[1] ≈ sqrt(2 / 3 * sum(abs2, Hdj .- mean(Hdj)))
    @test all(isfinite, coherence(dd; uncertainty = Val(true), n = 2, noverlap = 0, window = nothing)[2].r)

    # Float32 data give the same estimates with and without the uncertainty option
    d32 = iddata(Float32.(d.y), Float32.(d.u), 1)
    @test tfest(d32; method = :welch, uncertainty = Val(true), kw...)[2].r ≈ tfest(d32; method = :welch, kw...)[2].r

    # Plotting with uncertainty
    @test_nowarn coherenceplot(d, (; kw..., uncertainty = Val(true)))

    # Multiple inputs with a rectangular window
    @test coherence(dmi; n = nw, window = nothing, uncertainty = Val(true))[1].r ≈ coherence(dmi; n = nw, window = nothing).r

    # Errors
    @test_throws ArgumentError coherence(d; uncertainty = Val(true), n = 2000, noverlap = 0) # two windows
    @test coherence(dmi; uncertainty = Val(true), n = 1000, noverlap = 0) isa Tuple # two inputs: four windows suffice, three do not
    @test_throws ArgumentError coherence(dmi; uncertainty = Val(true), n = 1300, noverlap = 0)
    @test_throws ArgumentError tfest(d; uncertainty = Val(true)) # default method = :corr, jackknife requires :welch
    @test_throws ArgumentError coherence(d; method = :corr, uncertainty = Val(true))
    @test_throws ArgumentError tfest(d; method = :welch, uncertainty = Val(true), n = 4000) # a single window
end

@testset "Normalization and range of Welch spectral estimates" begin
    @info "Testing normalization and range of Welch spectral estimates"
    Random.seed!(0)
    G = tf([1, 0.5], [1, -0.9, 0.5], 1)
    σn = 0.3
    T = 20000
    u = randn(1, T)
    d = iddata(lsim(G, u)[1] .+ σn .* randn(1, T), u, 1)

    # White noise of variance σn² gives a noise spectrum close to σn² for every window function
    inner(N) = N.r[2:end-1]
    dv = iddata(σn .* randn(1, T), u, 1)
    for kw in ((; n = 256), (; n = 256, window = nothing), (; n = 256, noverlap = 0, window = DSP.hanning))
        _, N = tfest(dv; method = :welch, kw...)
        @test mean(inner(N)) ≈ σn^2 rtol = 0.05
        _, Nv = tfest([dv[1:10000], dv[10001:end]]; kw...)
        @test mean(inner(Nv)) ≈ σn^2 rtol = 0.05
    end
    # The same holds with a dynamic system if the window function suppresses leakage
    _, N = tfest(d; method = :welch, n = 256)
    @test mean(inner(N)) ≈ σn^2 rtol = 0.1
    # The correlogram method has the same units, its estimate is biased low by the smoothing of the lag window
    _, Nc = tfest(d; method = :corr)
    @test mean(inner(Nc)) ≈ σn^2 rtol = 0.25

    # Samples outside every window do not affect the noise spectrum
    nw = 256
    kw = (; n = nw, noverlap = 0, window = nothing)
    dsl = [d[1:2nw-1], d[2nw+1:4nw-1]] # each segment contains one window and nw - 1 unused samples
    @test tfest([d[1:nw], d[2nw+1:3nw]]; kw...)[2].r ≈ tfest(dsl; kw...)[2].r

    # A single window gives a non-negative noise spectrum and a coherence in [0, 1]
    _, N1 = tfest(d[1:nw]; method = :welch, n = nw)
    @test all(≥(0), N1.r)
    @test_nowarn sqrt(N1)
    κ1 = coherence(d[1:nw]; n = nw)
    @test all(k -> 0 ≤ k ≤ 1, κ1.r)
    @test all(k -> 0 ≤ k ≤ 1, coherence(d; method = :corr).r)

    # Frequency-domain data are rejected
    df = iddata(randn(1, 100), randn(1, 100), range(0, π, length = 100))
    @test_throws ArgumentError tfest(df; method = :welch, n = 20)
    @test_throws ArgumentError tfest(df)
    @test_throws ArgumentError coherence(df; n = 20)
    @test_throws ArgumentError tfest([df]; n = 20)
    @test_throws ArgumentError coherence([df]; n = 20)
end

@testset "Analytic uncertainty of tfest and coherence" begin
    @info "Testing analytic uncertainty of tfest and coherence"
    Random.seed!(0)
    G = tf([1, 0.5], [1, -0.9, 0.5], 1)
    T = 4000
    function simulate_data(N, σn)
        u = randn(1, N)
        iddata(lsim(G, u)[1] .+ σn .* randn(1, N), u, 1)
    end
    d = simulate_data(T, 1.0)
    kw = (; n = 256, window = DSP.hanning)

    # The estimates are unaffected by the uncertainty option
    H0, N0 = tfest(d; method = :welch, kw...)
    H, N, σH = tfest(d; method = :welch, uncertainty = Val(:analytic), kw...)
    @test H.r ≈ H0.r
    @test N.r ≈ N0.r
    @test σH.w == H.w
    @test all(≥(0), σH.r)
    κ, σκ = coherence(d; uncertainty = Val(:analytic), kw...)
    @test κ.r ≈ coherence(d; kw...).r
    @test all(≥(0), σκ.r)
    Hc, Nc, σHc = tfest(d; uncertainty = Val(:analytic)) # method = :corr
    @test Hc.r ≈ tfest(d)[1].r
    @test all(≥(0), σHc.r)
    @test coherence(d; method = :corr, uncertainty = Val(:analytic))[1].r ≈ coherence(d; method = :corr).r

    # Without overlap, σH² = R / ((K - 1) Suu)
    kw0 = (; n = 256, noverlap = 0, window = DSP.hanning)
    Syy, Suu, Syu = CSI.wcfft(vec(d.y), vec(d.u); kw0...)
    K = T ÷ 256
    _, _, σH0 = tfest(d; method = :welch, uncertainty = Val(:analytic), kw0...)
    @test σH0.r ≈ sqrt.((Syy .- abs2.(Syu) ./ Suu) ./ ((K - 1) .* Suu))

    # Without signal, the coherence estimate follows a Beta(1, K - 1) distribution at the interior frequencies
    @test CSI.coherence_std(1, K, 0.0, false) ≈ sqrt((K - 1) / (K^2 * (K + 1)))
    # The negative binomial mixture with θ → 0 approaches the Beta(1, K - 1) distribution
    @test CSI.coherence_std(1, K, 1e-9, false) ≈ CSI.coherence_std(1, K, 0.0, false) rtol = 1e-6

    # The analytic standard deviations agree with the spread over independent realizations
    for (name, est) in (("Welch, 50% overlap", (; method = :welch, kw...)),
                        ("Welch, 75% overlap", (; method = :welch, n = 256, noverlap = 192, window = DSP.hanning)),
                        ("correlogram", (; method = :corr)))
        Hs = Vector{ComplexF64}[]
        σHs = Vector{Float64}[]
        κs = Vector{Float64}[]
        σκs = Vector{Float64}[]
        for i in 1:100
            di = simulate_data(T, 1.0)
            Hi, _, σHi = tfest(di; est..., uncertainty = Val(:analytic))
            κi, σκi = coherence(di; est..., uncertainty = Val(:analytic))
            push!(Hs, Hi.r); push!(σHs, σHi.r); push!(κs, κi.r); push!(σκs, σκi.r)
        end
        Hm = reduce(hcat, Hs)
        σH_mc = vec(sqrt.(sum(abs2, Hm .- mean(Hm, dims = 2), dims = 2) ./ (size(Hm, 2) - 1)))
        # The mean predicted variance is compared with the empirical variance
        rH = sqrt.(mean(σ -> σ .^ 2, σHs)) ./ σH_mc
        rκ = sqrt.(mean(σ -> σ .^ 2, σκs)) ./ vec(std(reduce(hcat, κs), dims = 2))
        @test 0.85 < median(rH) < 1.15
        @test 0.85 < median(rκ) < 1.2
        @test all(r -> 0.6 < r < 1.6, rH)
        @test all(r -> 0.5 < r < 1.8, rκ)
    end

    # Multiple outputs, multiple segments and multiple inputs
    dm = iddata([vec(d.y) vec(d.y)]', d.u, 1)
    @test tfest(dm; method = :welch, uncertainty = Val(:analytic), kw...)[3].r[2, 1, :] ≈ σH.r
    @test tfest([d]; uncertainty = Val(:analytic), kw...)[3].r ≈ σH.r
    @test coherence([d]; uncertainty = Val(:analytic), kw...)[2].r ≈ σκ.r
    _, _, σHv = tfest([d[1:2000], d[2001:end]]; uncertainty = Val(:analytic), kw...)
    @test all(isfinite, σHv.r)
    u2 = randn(2, T)
    y2 = lsim(ss(G), u2[1:1, :])[1] .+ 0.5 .* lsim(ss(G), u2[2:2, :])[1] .+ randn(1, T)
    dmi = iddata(y2, u2, 1)
    κmi, σκmi = coherence(dmi; n = 256, uncertainty = Val(:analytic))
    @test κmi.r ≈ coherence(dmi; n = 256).r
    @test all(≥(0), σκmi.r)

    # High signal-to-noise ratio: bounded work and no cancellation
    @test CSI.coherence_std(1, 19, 1e8, false) < 1e-8
    @test (@elapsed CSI.coherence_std(1, 19, 1e8, false)) < 1
    θ = 1e5 # compare with the standard deviation of the complement 1 - κ² obtained from simulation of the Goodman distribution
    @test CSI.coherence_std(1, 19, θ, false) ≈ CSI.coherence_std(1, 19, θ * (1 + 1e-9), false) rtol = 1e-6
    # The discrete sum and the gamma approximation agree where they meet
    θs = 1e3 # mean 19θ with spread well beyond the discrete limit
    @test CSI.beta_mixture_std(1, 18, 19, θs) ≈ CSI.beta_mixture_std(1, 18, 19.0, θs) rtol = 1e-9
    σdisc = CSI.beta_mixture_std(1, 18, 19, 300.0) # discrete sum
    σgrid = CSI.beta_mixture_std(1, 18, 19, 3000.0) # gamma approximation
    @test σgrid < σdisc
    # Noiseless data give zero uncertainty
    dn0 = iddata(2 .* d.u, d.u, 1)
    _, _, σH_n0 = tfest(dn0; method = :welch, uncertainty = Val(:analytic), kw...)
    @test maximum(σH_n0.r) < 1e-12
    @test maximum(coherence(dn0; uncertainty = Val(:analytic), kw...)[2].r) < 1e-6
    # A frequency at which the input is not excited gives NaN at that frequency only
    ualt = repeat([1.0, -1.0], T ÷ 2)
    dalt = iddata(randn(T), ualt .+ 0 .* randn(T), 1)
    Halt, _, σHalt = tfest(dalt; method = :welch, uncertainty = Val(:analytic), n = 64, window = nothing)
    @test isnan(σHalt.r[1])
    @test all(isfinite, σHalt.r[end])
    κalt, σκalt = coherence(iddata(randn(T), ualt, 1); uncertainty = Val(:analytic), n = 64, window = nothing)
    @test isnan(σκalt.r[1])
    # No output power: the coherence and its uncertainty are undefined
    @test all(isnan, coherence(iddata(zeros(T), d.u, 1); uncertainty = Val(:analytic), kw...)[2].r)

    # Errors
    @test_throws ArgumentError tfest(d; method = :weclh, uncertainty = Val(:analytic))
    @test_throws ArgumentError coherence(d; method = :weclh)
    @test_throws ArgumentError coherence(dmi; method = :corr, n = 256)
    dmi3 = iddata(dmi.y[:, 1:66], dmi.u[:, 1:66], 1) # three heavily overlapping windows
    @test_throws ArgumentError coherence(dmi3; uncertainty = Val(:analytic), n = 64, noverlap = 63, window = nothing) # Keff ≤ number of inputs
    @test_throws ArgumentError tfest(d, 1e-4; uncertainty = Val(:analytic)) # too narrow lag window
    @test_throws ArgumentError tfest(d; uncertainty = Val(:bootstrap))
    @test_throws ArgumentError coherence(d; method = :corr, uncertainty = Val(:jackknife))
    @test_throws ArgumentError tfest(d; method = :welch, uncertainty = Val(:analytic), n = T) # a single window
end
