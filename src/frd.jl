import ControlSystemsBase: feedback

"""
    FRD(w, r)

Represents frequency-response data. `w` holds the frequency vector and `r` the response. Methods defined on this type include
- `+,-,*`
- `length, vec, sqrt`
- `plot`
- `feedback`
- [`freqvec`](@ref)
- [`tfest`](@ref) to estimate a rational model
- Indexing in the frequency domain using, e.g., `G[1Hz : 5Hz]`, `G[1rad : 5rad]`

If `r` represents a MIMO frequency response, the dimensions are `ny × nu × nω`.

An object `frd::FRD` can be plotted using `plot(frd, hz=false)` if `using Plots` has been called.
"""
struct FRD{WT<:AbstractVector{<:Real},RT<:AbstractArray} <: LTISystem{Continuous}
    w::WT
    r::RT
end
"Represents frequencies in Herz for indexing of `FRD` objects: `frd[2Hz:10Hz]`"
struct Hz <: Number
    i::Any
end
Base.:*(i, ::Type{Hz}) = Hz(i)

"Represents frequencies in rad/s for indexing of `FRD` objects: `frd[2rad:10rad]`"
struct rad <: Number
    i::Any
end
Base.:*(i, ::Type{rad}) = rad(i)
(::Colon)(start::Union{Hz,rad}, stop::Union{Hz,rad}) = (start, stop)

import Base: +, -, *, /, length, sqrt, getindex

"""
    FRD(w, sys::LTISystem)

Generate a frequency-response data object by evaluating the frequency response of `sys` at frequencies `w`.
"""
function FRD(w, s::LTISystem)
    if ControlSystemsBase.issiso(s)
        FRD(w, freqrespv(s, w))
    else
        FRD(w, freqresp(s, w))
    end
end
Base.vec(f::FRD) = f.r
*(f::FRD, f2)    = FRD(f.w, f.r .* vec(f2))
+(f::FRD, f2)    = FRD(f.w, f.r .+ vec(f2))
-(f::FRD, f2)    = FRD(f.w, f.r .- vec(f2))
/(f::FRD, f2)    = FRD(f.w, f.r ./ vec(f2))

# Below are required for ambiguities
*(f::FRD, f2::FRD) = FRD(f.w, f.r .* f2.r)
+(f::FRD, f2::FRD) = FRD(f.w, f.r .+ f2.r)
-(f::FRD, f2::FRD) = FRD(f.w, f.r .- f2.r)
/(f::FRD, f2::FRD) = FRD(f.w, f.r ./ f2.r)

*(f::FRD, f2::LTISystem) = *(f, FRD(f.w, f2))
+(f::FRD, f2::LTISystem) = +(f, FRD(f.w, f2))
-(f::FRD, f2::LTISystem) = -(f, FRD(f.w, f2))
/(f::FRD, f2::LTISystem) = /(f, FRD(f.w, f2))
/(f::FRD, f2::TransferFunction) = /(f, FRD(f.w, f2)) # Required for ambiguity

# Other direction
*(f::LTISystem, f2::FRD) = *(FRD(f2.w, f), f2)
+(f::LTISystem, f2::FRD) = +(FRD(f2.w, f), f2)
-(f::LTISystem, f2::FRD) = -(FRD(f2.w, f), f2)
/(f::LTISystem, f2::FRD) = /(FRD(f2.w, f), f2)

-(f::FRD) = FRD(f.w, -f.r)
length(f::FRD) = length(f.w)
function Base.size(f::FRD)
    noutputs(f), ninputs(f) # Size in the ControlSystemsBase sense
end
function Base.size(f::FRD, i::Int)
    if i == 1
        noutputs(f)
    elseif i == 2
        ninputs(f)
    else
        throw(ArgumentError("Index out of bounds"))
    end
end

# Base.convert(::Type{FRD}, sys::LTIsystem)  # This is not defined since the type does not store the frequency vector, and there is thus no way to convert to this type. Instead, arithmetic operations are defined since these take values rather than types

Base.lastindex(f::FRD) = length(f)
function Base.getproperty(f::FRD, s::Symbol)
    s === :Ts && return π / maximum(f.w)
    s === :timeevol && return Continuous()
    s === :nu && return ninputs(f)
    s === :ny && return noutputs(f)
    getfield(f, s)
end
Base.propertynames(f::FRD, private::Bool = false) = (fieldnames(typeof(f))..., :Ts, :timeevol, :nu, :ny)

function Base.show(io::IO, frd::FRD)
    write(io, "Frequency (rad/s)\n")
    write(io, "----------------\n")
    show(io, MIME("text/plain"), frd.w)
    write(io, "\n\n")
    write(io, "Response\n")
    write(io, "--------\n")
    show(io, MIME("text/plain"), frd.r)
end

ControlSystemsBase.noutputs(f::FRD) = f.r isa AbstractVector ? 1 : size(f.r, 1)
ControlSystemsBase.ninputs(f::FRD) = f.r isa AbstractVector ? 1 : size(f.r, 2)
ControlSystemsBase._default_freq_vector(f::Vector{<:FRD}, ::Any; kwargs...) = f[1].w
ControlSystemsBase._default_freq_vector(f::FRD, ::Any; kwargs...) = f.w
ControlSystemsBase.numeric_type(::Type{<:FRD{<:Any,RT}}) where RT = eltype(RT) # Used by, e.g., the nyquistplot recipe. FRD is not rational, so the recipe computes no poles or zeros
function ControlSystemsBase.bode(f::FRD, w::AbstractVector = f.w; unwrap=true, kwargs...) # kwargs such as balance do not apply to frequency-response data
    w == f.w || error("Frequency vector must match the one stored in the FRD")
    angles = angle.(f.r)
    angles = reshape(angles, f.ny, f.nu, :)
    unwrap && ControlSystemsBase.unwrap!(angles,3)
    @. angles = rad2deg(angles)
    reshape(abs.(f.r), f.ny, f.nu, :), angles, f.w
end

function ControlSystemsBase.freqresp(f::FRD, w::AbstractVector{W} = f.w; kwargs...) where W <: Real # kwargs such as balance do not apply to frequency-response data
    w == f.w || error("Frequency vector must match the one stored in the FRD")
    reshape(f.r, f.ny, f.nu, :)
end

sqrt(f::FRD) = FRD(f.w, sqrt.(f.r))
function getindex(f::FRD, i)
    if ControlSystemsBase.issiso(f)
        FRD(f.w[i], f.r[i])
    else
        FRD(f.w[i], f.r[:,:,i])
    end
end
getindex(f::FRD, i::Int) = f.r[i]
getindex(f::FRD, i::Int, j::Int) = (@assert(i == 1 && j == 1); f)
function getindex(f::FRD, r::Tuple{Hz,Hz})
    s = findfirst(2pi * r[1].i .< f.w)
    e = findlast(f.w .< 2pi * r[2].i)
    f[s:e]
end
function getindex(f::FRD, r::Tuple{rad,rad})
    s = findfirst(r[1].i .< f.w)
    e = findlast(f.w .< r[2].i)
    f[s:e]
end
getindex(f::Tuple{<:FRD, <:FRD}, r::Tuple) = (f[1][r], f[2][r])
Base.isapprox(f1::FRD, f2::FRD; kwargs...) =
    (f1.w == f2.w) && isapprox(f1.r, f2.r; kwargs...)
Base.:(==)(f1::FRD, f2::FRD) = (f1.w == f2.w) && ==(f1.r, f2.r)

function Base.hcat(f::FRD, f2::FRD...)
    all(f.w == f2.w for f2 in f2) || error("Frequency vectors must match")
    FRD(f.w, hcat(f.r, (f2.r for f2 in f2)...))
end

function Base.vcat(f::FRD, f2::FRD...)
    all(f.w == f2.w for f2 in f2) || error("Frequency vectors must match")
    FRD(f.w, vcat(f.r, (f2.r for f2 in f2)...))
end

sensitivity(P::FRD, K) = FRD(P.w, 1.0 ./ (1.0 .+ vec(P) .* vec(K)))
feedback(P::FRD, K) = FRD(P.w, vec(P) ./ (1.0 .+ vec(P) .* vec(K)))
feedback(P::FRD, K::Number=1) = FRD(P.w, vec(P) ./ (1.0 .+ vec(P) .* K))
feedback(P::Number, K::FRD) = FRD(K.w, P ./ (1.0 .+ P .* vec(K)))
feedback(P, K::FRD) = FRD(K.w, vec(P) ./ (1.0 .+ vec(P) .* vec(K)))
feedback(P::FRD, K::FRD) = feedback(P, vec(K))

feedback(P::FRD, K::LTISystem) = feedback(P, freqrespv(K, P.w))
feedback(P::LTISystem, K::FRD) = feedback(freqrespv(P, K.w), K)

"""
    freqvec(h, k)

Return a frequency vector of length `k` for systems with sample time `h`.
"""
freqvec(h, k::AbstractVector) = freqvec(h, length(k))
freqvec(h, k::Integer) = LinRange(0, π / h, k)

ControlSystemsBase.issiso(frd::FRD) = ndims(frd.r) == 1 || (size(frd.r, 1) == size(frd.r, 2) == 1)

"""
    c2d(w::AbstractVector{<:Real}, Ts; w_prewarp = 0)
    c2d(frd::FRD, Ts; w_prewarp = 0)

Transform continuous-time frequency vector `w` or frequency-response data `frd` from continuous to discrete time using a bilinear (Tustin) transform. This is useful in cases where a frequency response is obtained through frequency-response analysis, and the function [`subspaceid`](@ref) is to be used.
"""
function ControlSystemsBase.c2d(w::AbstractVector{<:Real}, Ts; w_prewarp=0)
    a = w_prewarp == 0 ? Ts/2 : tan(w_prewarp*Ts/2)/w_prewarp
    @. 2*atan(w*a)
end

ControlSystemsBase.c2d(f::FRD, Ts::Real; kwargs...) = FRD(c2d(f.w, Ts; kwargs...), f.r)


"""
    H, N = tfest(data, σ = 0.05; method = :corr)
    H, N, σH = tfest(data, σ = 0.05; method, uncertainty = Val(:analytic))
    H, N, σH = tfest(data; method = :welch, uncertainty = Val(:jackknife))

Estimate a transfer function model using the Correlogram approach (default) using the signal model ``y = H(iω)u + n``.

Both `H` and `N` are of type `FRD` (frequency-response data).

- `σ` determines the width of the Gaussian window applied to the estimated correlation functions before FFT. A larger `σ` implies less smoothing.
- `H` = Syu/Suu             Process transfer function
- `N` = Sy - |Syu|²/Suu     Estimated Noise PSD (also an estimate of the variance of ``H``). Note that a PSD is related to the "noise model" ``N_m`` used in the system identification literature as ``N_{psd} = N_m^* N_m``. The magnitude curve of the noise model can be visualized by plotting `√(N)`. `N` is a two-sided spectral density per sample, i.e., white noise of variance ``σ_n^2`` gives ``N ≈ σ_n^2``. With `method = :welch`, the spectral sums are normalized by the number of windows times the energy ``\\sum_t w_t^2`` of the window function ``w``. Negative values of the residual spectrum, caused by rounding errors, are replaced by zero.
- `method`: `:welch` or `:corr`. `:welch` uses the Welch method to estimate the power spectral density, while `:corr` (default) uses the Correlogram approach. If `method = :welch`, the additional keyword arguments `n`, `noverlap` and `window` determine the number of samples per segment (default 10% of data), the number of samples to overlap between segments (default 50%), and the window function to use (default `hamming`), respectively.
- `uncertainty`: `Val(false)` (default), `Val(:analytic)` or `Val(:jackknife)` (`Val(true)` is equivalent to `Val(:jackknife)`). Unless `Val(false)`, a third return value `σH` is returned, an `FRD` containing an estimate of the standard deviation of the complex-valued estimate `H` at each frequency, i.e., ``σ_H = \\sqrt{\\operatorname{Var}(\\operatorname{Re} H) + \\operatorname{Var}(\\operatorname{Im} H)}``. `Val(:analytic)` computes the standard deviation from the distribution of the estimate under the assumption of Gaussian noise and is available for both methods; `Val(:jackknife)` requires `method = :welch`. See Extended help.

A Welch estimate pooled over several data segments is obtained by passing a vector of data objects, see `tfest(ds::AbstractVector{<:AbstractIdData})`.

# Extended help
This estimation method is unbiased if the input ``u`` is uncorrelated with the noise ``n``, but is otherwise biased (e.g., for identification in closed loop).

## Analytic uncertainty estimate
With `uncertainty = Val(:analytic)`, the input is treated as known and the noise ``n`` as Gaussian and stationary, with a spectral density that varies slowly over the bandwidth of the window function. For the Welch method, with the transforms ``U_k, Y_k`` of window ``k = 1, …, K``, the model is ``Y_k = H U_k + V_k``. The estimate ``\\hat H = \\sum_k Y_k U_k^* / \\sum_k |U_k|^2`` is linear in the noise, so that, conditional on the input, ``\\hat H`` is complex Gaussian with variance

```math
σ_H^2 = σ_V^2 \\frac{u^H C u}{(u^H u)^2},
```

where ``u = (U_1, …, U_K)``, ``σ_V^2 = E|V_k|^2``, and ``C_{kj} = E[V_k V_j^*]/σ_V^2 = ρ(s_k - s_j) e^{iω(s_k - s_j)}`` accounts for the correlation between overlapping windows starting at samples ``s_k, s_j``, with ``ρ(Δ) = \\sum_t w_t w_{t+Δ} / \\sum_t w_t^2``. The noise variance is estimated without bias from the residual ``R = \\sum_k |Y_k - \\hat H U_k|^2`` as ``\\hat σ_V^2 = R / (K - q)``, with ``q = u^H C u / u^H u`` (``q = 1`` for windows that do not overlap). Windows in different data segments are uncorrelated. For the correlogram method, ``\\hat σ_H^2 = R / ((K_\\text{eff} - 1) S_{uu})`` with the spectral estimates ``S``, ``R = S_{yy} - |S_{yu}|^2/S_{uu}``, and the equivalent number of independent windows ``K_\\text{eff} = N / \\sum_τ w_τ^2`` of the lag window ``w``.

Since the noise variance is estimated, ``|\\hat H - H|^2 / \\hat σ_H^2`` follows an ``F(2, 2(K-1))`` distribution for windows that do not overlap, which can be used to form confidence regions for small ``K``. At the zero and Nyquist frequencies, where the transforms of real-valued data are real-valued, it follows an ``F(1, K-1)`` distribution. For the correlogram method, the estimate assumes an input spectrum that varies slowly over the bandwidth of the lag window, and requires a lag window that spans many lags. The distribution of the coherence estimated with a lag window is approximated by that of ``K_\\text{eff}`` independent windows, which tends to overestimate the standard deviation of the coherence where the coherence is high. With overlapping windows, the noise is assumed to be approximately white over the bandwidth of the window function. The analytic estimate is more accurate than the jackknife estimate when its assumptions hold, in particular for a small number of windows, while the jackknife estimate does not rely on the Gaussian assumption.

## Jackknife uncertainty estimate
With `uncertainty = Val(:jackknife)`, the uncertainty estimate is computed with a delete-one jackknife over the Welch windows: with ``K`` windows, ``K`` estimates ``H_{(k)}`` are formed from the spectral sums with the contribution of window ``k`` removed, and the variance is estimated as ``\\frac{K-1}{K} \\sum_k |H_{(k)} - \\bar H|^2``, where ``\\bar H`` is the mean of the ``H_{(k)}``. The estimate assumes that the windows are independent. Overlapping windows are correlated, the jackknife estimate is thus approximate and tends to underestimate the variance slightly for the default overlap of 50%. At least two windows are required, and the estimate is more reliable the more windows are used. The jackknife estimate does not account for bias, such as the bias caused by spectral leakage or by noise that is correlated with the input.
"""
function tfest(d::AbstractIdData, σ::Real = 0.05; method = :corr, n = length(d) ÷ 10, noverlap = n ÷ 2, window = hamming, uncertainty::Val{U} = Val(false)) where U
    check_time_domain(d)
    d.nu == 1 || error("Cannot perform tfest on multiple-input data. Consider using time-domain estimation or statespace estimation.")
    um = uncertainty_method(U)
    check_method(method)
    check_uncertainty_method(method, um)
    if d.ny > 1
        return stack_outputs([tfest(d[i,1], σ; method, n, noverlap, window, uncertainty) for i in 1:d.ny], Val(um === :none ? 2 : 3))
    end
    y, u, h = vec(output(d)), vec(input(d)), sampletime(d)
    if um === :jackknife
        return spectra2tfest_jackknife(wcfft_windows([y], [u]; n, noverlap, window)..., h)
    elseif um === :analytic
        if method === :welch
            return tfest_analytic(welch_analytic([y], [u]; n, noverlap, window, coherence = false), h)
        else
            return tfest_analytic(corr_analytic(y, u, σ; coherence = false), h)
        end
    end
    if method === :welch
        Syy, Suu, Syu, L = wcfft(y, u, n = n, noverlap = noverlap, window = window)
    elseif method === :corr
        Syy, Suu, Syu = fft_corr(y, u, σ)
        L = length(y)
    else error("Unknown method $method") end
    return spectra2tfest(Syy, Suu, Syu, h, L)
end

"""
    H, N = tfest(ds::AbstractVector{<:AbstractIdData}; n = minimum(length, ds) ÷ 10, noverlap = n ÷ 2, window = hamming)
    H, N, σH = tfest(ds::AbstractVector{<:AbstractIdData}; uncertainty = Val(:analytic), n, noverlap, window)

Estimate a transfer function using the Welch method, pooled over several data segments `ds` (for example, separate experiments or disjoint parts of one experiment). The segments may have different lengths, but must share the sample time and the numbers of inputs and outputs.

Every Welch window lies within a single segment. The cross- and auto-spectral sums are accumulated over the windows of all segments before `H` and `N` are formed, so that the result equals the Welch estimate over the union of the windows of all segments, rather than an average of per-segment estimates. A segment shorter than `n` contains no window and does not contribute. With a single segment, the result equals that of `tfest(ds[1]; method = :welch, n, noverlap, window)`.

The keyword arguments `n`, `noverlap` and `window` have the same meaning as for `tfest(d; method = :welch)`. The noise spectrum `N` is normalized by the number of windows times the energy ``\\sum_t w_t^2`` of the window function ``w``. Only `method = :welch` is supported for multiple segments.

If `uncertainty = Val(:analytic)` or `uncertainty = Val(:jackknife)`, an estimate `σH` of the standard deviation of `H` is returned as well, computed from the windows of all segments, see `tfest(d::AbstractIdData)`. Windows in different segments are treated as uncorrelated.

See also [`coherence`](@ref), which accepts a vector of data segments in the same way.
"""
function tfest(ds::AbstractVector{<:AbstractIdData}; method = :welch, n = minimum(length, ds) ÷ 10, noverlap = n ÷ 2, window = hamming, uncertainty::Val{U} = Val(false)) where U
    method === :welch || throw(ArgumentError("tfest with multiple data segments only supports method = :welch"))
    um = uncertainty_method(U)
    h, ny = check_segments(ds)
    if ny > 1
        return stack_outputs([tfest([d[i,1] for d in ds]; n, noverlap, window, uncertainty) for i in 1:ny], Val(um === :none ? 2 : 3))
    end
    ys = [vec(output(d)) for d in ds]
    us = [vec(input(d)) for d in ds]
    if um === :jackknife
        return spectra2tfest_jackknife(wcfft_windows(ys, us; n, noverlap, window)..., h)
    elseif um === :analytic
        return tfest_analytic(welch_analytic(ys, us; n, noverlap, window, coherence = false), h)
    end
    Syy, Suu, Syu, L = wcfft(ys, us; n, noverlap, window)
    return spectra2tfest(Syy, Suu, Syu, h, L)
end

"""
    H, N = spectra2tfest(Syy, Suu, Syu, h, L)

Form the transfer-function estimate `H` and the noise spectrum `N` from the spectral sums, where `L` is the normalization of the sums (the number of samples for the correlogram method, the number of windows times the window energy for the Welch method). Negative values of the residual spectrum, which arise from rounding errors (or, for the correlogram method, from the lag window), are replaced by zero.
"""
function spectra2tfest(Syy, Suu, Syu, h, L)
    w = freqvec(h, Syu)
    H = FRD(w, Syu ./ Suu)
    N = FRD(w, max.(real.(Syy .- abs2.(Syu) ./ Suu), 0) ./ L)
    return H, N
end

"""
    H, N, σH = spectra2tfest_jackknife(Pyy, Puu, Pyu, L, h)

Form `H` and `N` from the per-window periodograms `Pyy, Puu, Pyu` (frequency × window) and the normalization `L`, see [`wcfft_windows`](@ref), together with the delete-one jackknife estimate `σH` of the standard deviation of `H`.
"""
function spectra2tfest_jackknife(Pyy, Puu, Pyu, L, h)
    Syy, Suu, Syu = vec(sum(Pyy, dims = 2)), vec(sum(Puu, dims = 2)), vec(sum(Pyu, dims = 2))
    H, N = spectra2tfest(Syy, Suu, Syu, h, L)
    σH = jackknife_std(leave_one_out(Pyu) ./ leave_one_out(Puu))
    return H, N, FRD(H.w, σH)
end

"""
    R = leave_one_out(P::AbstractMatrix)

Sums over all columns of `P` except one, `R[:, k] = Σ_{j ≠ k} P[:, j]`. The sums are formed from prefix and suffix sums rather than by subtracting `P[:, k]` from the total, which avoids cancellation when a single column dominates the total.
"""
function leave_one_out(P::AbstractMatrix)
    K = size(P, 2)
    pre = cumsum(P, dims = 2)
    suf = reverse(cumsum(reverse(P, dims = 2), dims = 2), dims = 2)
    R = zero(P)
    for k in 1:K
        k > 1 && (R[:, k] .+= @view(pre[:, k-1]))
        k < K && (R[:, k] .+= @view(suf[:, k+1]))
    end
    R
end

"""
    σ = jackknife_std(θ::AbstractMatrix)

Delete-one jackknife estimate of the standard deviation of an estimator, given the delete-one estimates `θ[:, k]` (one column per deleted observation, one row per estimated quantity). For complex-valued `θ`, the result is the square root of the sum of the variances of the real and imaginary parts.
"""
function jackknife_std(θ::AbstractMatrix)
    K = size(θ, 2)
    check_window_count(K, 2)
    θ̄ = mean(θ, dims = 2)
    sqrt.((K - 1) / K .* vec(sum(abs2, θ .- θ̄, dims = 2)))
end

"""
    check_window_count(K, Kmin)

Throw an `ArgumentError` if the number of Welch windows `K` is smaller than the number `Kmin` required by the jackknife uncertainty estimate.
"""
check_window_count(K, Kmin) = K >= Kmin || throw(ArgumentError("The uncertainty estimate requires at least $Kmin Welch windows, but only $K are available. Decrease the window length `n`."))

"""
    uncertainty_method(U)

The uncertainty estimate requested by the keyword argument `uncertainty::Val{U}`: `:none`, `:jackknife` or `:analytic`.
"""
function uncertainty_method(U)
    U === false && return :none
    (U === true || U === :jackknife) && return :jackknife
    U === :analytic && return :analytic
    throw(ArgumentError("The keyword argument `uncertainty` must be one of Val(false), Val(:analytic), Val(:jackknife) or Val(true), got Val($(repr(U)))"))
end

check_method(method) = method in (:welch, :corr) || throw(ArgumentError("Unknown method $(repr(method)), expected :welch or :corr"))

function check_uncertainty_method(method, um)
    um === :jackknife && method !== :welch && throw(ArgumentError("The jackknife uncertainty estimate is only available for method = :welch, got method = $(repr(method)). The analytic estimate, uncertainty = Val(:analytic), is available for both methods."))
    nothing
end

"""
    stack_outputs(HNs, ::Val{M})

Combine a vector of `M`-tuples of single-output `FRD`s, one tuple per output, into an `M`-tuple of `FRD`s with response arrays of size `ny × 1 × nω`.
"""
function stack_outputs(HNs, ::Val{M}) where M
    ny = length(HNs)
    w = HNs[1][1].w
    ntuple(j -> FRD(w, reshape(reduce(vcat, [transpose(hn[j].r) for hn in HNs]), ny, 1, :)), Val(M))
end

"""
    check_time_domain(d)

Throw an `ArgumentError` if `d` is not time-domain input-output data. Spectral estimation treats the samples of `d` as a time series, which does not apply to frequency-domain data.
"""
check_time_domain(d::InputOutputFreqData) = throw(ArgumentError("Spectral estimation requires time-domain data, but frequency-domain data of type InputOutputFreqData was given. Frequency-response data can be represented as an FRD, see `FRD`."))
check_time_domain(d::AbstractIdData) = nothing

"""
    h, ny = check_segments(ds)

Verify that the data segments `ds` are non-empty, time-domain, single-input, and share the sample time and the number of outputs. Returns the common sample time and number of outputs.
"""
function check_segments(ds::AbstractVector{<:AbstractIdData})
    isempty(ds) && throw(ArgumentError("At least one data segment is required"))
    foreach(check_time_domain, ds)
    allequal(sampletime(d) for d in ds) || throw(ArgumentError("All data segments must have the same sample time"))
    allequal(noutputs(d) for d in ds) || throw(ArgumentError("All data segments must have the same number of outputs"))
    all(ninputs(d) == 1 for d in ds) || throw(ArgumentError("Spectral estimation with multiple data segments only supports single-input data"))
    sampletime(ds[1]), noutputs(ds[1])
end

function fft_corr(y, u, σ = 0.05)
    n = length(y)
    w = gaussian(2n - 1, σ)

    Syu = rfft(ifftshift(w .* xcorr(y, u)))
    Syy = rfft(ifftshift(w .* xcorr(y, y)))
    Suu = rfft(ifftshift(w .* xcorr(u, u)))
    Syy, Suu, Syu
end



"""
    κ² = coherence(d; n = length(d)÷10, noverlap = n÷2, window=hamming, method=:welch)
    κ², σκ² = coherence(d; uncertainty = Val(:analytic), n, noverlap, window)

Calculates the magnitude-squared coherence Function. κ² close to 1 indicates a good explainability of energy in the output signal by energy in the input signal. κ² << 1 indicates that either the system is nonlinear, or a strong noise contributes to the output energy.

- κ: Squared coherence function in the form of an [`FRD`](@ref).
- `method`: `:welch` or `:corr`. `:welch` uses the Welch method to estimate the power spectral density, while `:corr` uses the Correlogram approach . For `method = :corr`, the additional keyword argument `σ` determines the width of the Gaussian window applied to the estimated correlation functions before FFT. A larger `σ` implies less smoothing.
- `uncertainty`: `Val(false)` (default), `Val(:analytic)` or `Val(:jackknife)` (`Val(true)` is equivalent to `Val(:jackknife)`). Unless `Val(false)`, a second return value `σκ²` is returned, an `FRD` containing an estimate of the standard deviation of κ². `Val(:jackknife)` computes the delete-one jackknife estimate over the Welch windows and requires `method = :welch`. `Val(:analytic)` computes the standard deviation of the distribution of κ² under the assumption of Gaussian noise, see Extended help, and is available for both methods. For multiple inputs, the uncertainty of the multiple coherence is estimated in the same ways. See the extended help of [`tfest`](@ref) for the assumptions and limitations of both estimates.

A Welch estimate pooled over several data segments is obtained by passing a vector of data objects, see `coherence(ds::AbstractVector{<:AbstractIdData})`.

See also [`coherenceplot`](@ref)

# Extended help:
For the signal model ``y = Gu + v``, ``κ²`` is defined as
```math
κ(ω)^2 = \\dfrac{|S_{uy}|^2}{S_{uu} S_{yy}} = \\dfrac{|G(iω)|^2S_{uu}^2}{S_{uu} (|G(iω)|^2S_{uu} + S_{vv})} = \\dfrac{1}{1 + \\dfrac{S_{vv}}{S_{uu}|G(iω)|^2}}
```
from which it is obvious that ``0 ≤ κ² ≤ 1`` and that κ² is close to 1 if the noise energy ``S_{vv}`` is small compared to the output energy due to the input ``S_{uu}|G(iω)|^2``.

With `uncertainty = Val(:analytic)`, the input and the noise are treated as jointly Gaussian processes. For ``K`` independent windows and ``m`` inputs, the estimate ``\\hat κ^2`` conditional on the input follows a noncentral beta distribution with parameters ``m``, ``K - m`` and noncentrality ``2|G|^2 S_{uu} / σ_V^2``, where ``σ_V^2`` is the noise power of a window. For Gaussian input, ``S_{uu}`` is gamma distributed, which results in the distribution of Goodman (1963), see also Carter, Knapp and Nuttall (1973). The signal-to-noise ratio ``κ^2 / (1 - κ^2)`` is estimated from the data, without bias for independent windows before it is truncated at zero, and the standard deviation of the distribution at the estimated signal-to-noise ratio is returned. Overlapping windows are accounted for approximately by the equivalent number of windows ``K_\\text{eff} = K^2 / \\sum_{k,j} ρ_{kj}^2`` (Welch, 1967), where ``ρ_{kj}`` is the correlation between windows ``k`` and ``j``. Where the coherence is undefined (no output power, or no input excitation), the standard deviation is `NaN`. At the zero and Nyquist frequencies, the transforms are real-valued and the distribution with half the degrees of freedom is used. The distribution also shows that ``\\hat κ^2`` is biased upwards; for ``κ^2 = 0``, ``E[\\hat κ^2] = m / K``.
"""
function coherence(d::AbstractIdData; n = length(d) ÷ 10, noverlap = n ÷ 2, window = hamming, method=:welch, σ = 0.05, uncertainty::Val{U} = Val(false)) where U
    check_time_domain(d)
    noutputs(d) == 1 || throw(ArgumentError("coherence only supports a single output. Index the data object like `d[i,:]` to obtain the `i`:th output."))
    um = uncertainty_method(U)
    check_method(method)
    check_uncertainty_method(method, um)
    if ninputs(d) > 1
        method === :welch || throw(ArgumentError("coherence with multiple inputs only supports method = :welch"))
        return multiple_coherence(d; n, noverlap, window, σ, uncertainty)
    end
    y, u, h = vec(output(d)), vec(input(d)), sampletime(d)
    if um === :jackknife
        return spectra2coherence_jackknife(wcfft_windows([y], [u]; n, noverlap, window)..., h)
    elseif um === :analytic
        if method === :welch
            return coherence_analytic(welch_analytic([y], [u]; n, noverlap, window), h)
        else
            return coherence_analytic(corr_analytic(y, u, σ), h)
        end
    end
    if method === :welch
        Syy, Suu, Syu = wcfft(y, u, n = n, noverlap = noverlap, window = window)
    else
        Syy0, Suu0, Syu = fft_corr(y, u, σ)
        Syy = real(Syy0)
        Suu = real(Suu0)
    end
    return spectra2coherence(Syy, Suu, Syu, h)
end

"""
    κ² = coherence(ds::AbstractVector{<:AbstractIdData}; n = minimum(length, ds) ÷ 10, noverlap = n ÷ 2, window = hamming)
    κ², σκ² = coherence(ds::AbstractVector{<:AbstractIdData}; uncertainty = Val(:analytic), n, noverlap, window)

Calculate the magnitude-squared coherence function using the Welch method, pooled over several data segments `ds` of possibly different lengths. The cross- and auto-spectral sums are accumulated over the Welch windows of all segments, each window lying within a single segment, before the coherence is formed. A segment shorter than `n` does not contribute. With a single segment, the result equals that of `coherence(ds[1]; n, noverlap, window)`.

If `uncertainty = Val(:analytic)` or `uncertainty = Val(:jackknife)`, an estimate `σκ²` of the standard deviation of κ² is returned as well, computed from the windows of all segments, see `coherence(d::AbstractIdData)`.

Only single-input, single-output data and `method = :welch` are supported for multiple segments. See [`tfest`](@ref) for the corresponding transfer-function estimate.
"""
function coherence(ds::AbstractVector{<:AbstractIdData}; method = :welch, n = minimum(length, ds) ÷ 10, noverlap = n ÷ 2, window = hamming, uncertainty::Val{U} = Val(false)) where U
    method === :welch || throw(ArgumentError("coherence with multiple data segments only supports method = :welch"))
    h, ny = check_segments(ds)
    ny == 1 || throw(ArgumentError("coherence only supports a single output. Index the data objects like `d[i,:]` to obtain the `i`:th output."))
    um = uncertainty_method(U)
    ys = [vec(output(d)) for d in ds]
    us = [vec(input(d)) for d in ds]
    if um === :jackknife
        return spectra2coherence_jackknife(wcfft_windows(ys, us; n, noverlap, window)..., h)
    elseif um === :analytic
        return coherence_analytic(welch_analytic(ys, us; n, noverlap, window), h)
    end
    Syy, Suu, Syu = wcfft(ys, us; n, noverlap, window)
    return spectra2coherence(Syy, Suu, Syu, h)
end

function spectra2coherence(Syy, Suu, Syu, h)
    k = coherence_value.(Syy, Suu, Syu)
    FRD(freqvec(h, k), k)
end

"""
    κ² = coherence_value(Syy, Suu, Syu)

Squared coherence at one frequency, bounded to ``[0, 1]``. Values outside this interval arise from rounding errors, or, for the correlogram method, from the lag window.
"""
coherence_value(Syy, Suu, Syu) = clamp(abs2(Syu) / (Suu * Syy), 0, 1)

function spectra2coherence_jackknife(Pyy, Puu, Pyu, L, h)
    Syy, Suu, Syu = vec(sum(Pyy, dims = 2)), vec(sum(Puu, dims = 2)), vec(sum(Pyu, dims = 2))
    # With a single retained window, every delete-one coherence equals one
    check_window_count(size(Pyu, 2), 3)
    κ = spectra2coherence(Syy, Suu, Syu, h)
    σκ = jackknife_std(coherence_value.(leave_one_out(Pyy), leave_one_out(Puu), leave_one_out(Pyu)))
    return κ, FRD(κ.w, σκ)
end

"""
    Syy, Suu, Syu, L = wcfft(y, u; n = length(y) ÷ 10, noverlap = n ÷ 2, window = hamming)
    Syy, Suu, Syu, L = wcfft(ys::AbstractVector{<:AbstractVector}, us::AbstractVector{<:AbstractVector}; n, noverlap, window)

Sums of the windowed periodograms (Welch method) of the output `y` and input `u`: the auto-spectral sums `Syy`, `Suu` and the cross-spectral sum `Syu`, over the non-negative frequency bins. The sums are not normalized; `L` is the number of windows times the energy ``\\sum_t w_t^2`` of the window function ``w``, such that `Syy ./ L` is an estimate of the (two-sided) power spectral density of `y` per sample.

If vectors of signal segments `ys, us` are given, the sums are accumulated over the windows of all segments, with every window lying within a single segment. A segment shorter than `n` contributes no window.

See also [`wcfft_windows`](@ref), which returns the periodograms of the individual windows.
"""
wcfft(y::AbstractVector{<:Number}, u::AbstractVector{<:Number}; n = length(y) ÷ 10, kwargs...) =
    wcfft([y], [u]; n, kwargs...)

function wcfft(ys::AbstractVector{<:AbstractVector}, us::AbstractVector{<:AbstractVector}; n = minimum(length, ys) ÷ 10, noverlap = n ÷ 2, window = hamming)
    nf = nextfastfft(n) ÷ 2 + 1
    Syy = zeros(nf)
    Suu = zeros(nf)
    Syu = zeros(ComplexF64, nf)
    L = foreach_window(ys, us; n, noverlap, window) do xy, xu, _
        @. Syu += xy * conj(xu)
        @. Syy += abs2(xy)
        @. Suu += abs2(xu)
    end
    Syy, Suu, Syu, L
end

"""
    Pyy, Puu, Pyu, L = wcfft_windows(ys::AbstractVector{<:AbstractVector}, us::AbstractVector{<:AbstractVector}; n, noverlap, window)

Windowed periodograms of the individual Welch windows of the signal segments `ys, us`, as matrices of size (number of frequency bins) × (number of windows). The row sums and the normalization `L` equal those returned by [`wcfft`](@ref).
"""
function wcfft_windows(ys::AbstractVector{<:AbstractVector}, us::AbstractVector{<:AbstractVector}; n = minimum(length, ys) ÷ 10, noverlap = n ÷ 2, window = hamming)
    Pyy = Vector{Vector{Float64}}()
    Puu = Vector{Vector{Float64}}()
    Pyu = Vector{Vector{ComplexF64}}()
    L = foreach_window(ys, us; n, noverlap, window) do xy, xu, _
        # The products are formed in the precision of the transforms, as in wcfft
        push!(Pyy, abs2.(xy))
        push!(Puu, abs2.(xu))
        push!(Pyu, xy .* conj.(xu))
    end
    reduce(hcat, Pyy), reduce(hcat, Puu), reduce(hcat, Pyu), L
end

"""
    L = foreach_window(f, ys, us; n, noverlap, window)

Call `f(xy, xu, s)` with the discrete Fourier transforms (non-negative frequencies) of every windowed segment of length `n` of the output and input signals, for the windows of all signal segments in `ys, us`, and the start `s` of the window on a common time axis on which consecutive signal segments are separated by at least `n` samples, such that windows of different segments do not overlap. Every window lies within a single segment, and a segment shorter than `n` contributes no window. Returns the number of windows times the energy ``\\sum_t w_t^2`` of the window function.
"""
function foreach_window(f, ys::AbstractVector{<:AbstractVector}, us::AbstractVector{<:AbstractVector}; n, noverlap, window)
    length(ys) == length(us) || throw(DimensionMismatch("The numbers of output and input segments differ"))
    win, norm2 = DSP.Periodograms.compute_window(window, n)
    nfft = nextfastfft(n)
    nwin = 0
    offset = 0
    for (y, u) in zip(ys, us)
        length(y) == length(u) || throw(DimensionMismatch("Input and output segments have different lengths"))
        if length(y) >= n
            uw = arraysplit(u, n, noverlap, nfft, win)
            yw = arraysplit(y, n, noverlap, nfft, win)
            for i in eachindex(uw)
                f(rfft(yw[i]), rfft(uw[i]), offset + (i - 1) * (n - noverlap))
            end
            nwin += length(uw)
        end
        offset += length(y) + n
    end
    nwin > 0 || throw(ArgumentError("No data segment is at least as long as the window length n = $n"))
    nwin * norm2
end

"""
    r = welch_analytic(ys, us; n, noverlap, window)

Welch spectral sums of the signal segments `ys, us` together with the analytic estimates of the standard deviations of the transfer-function estimate and (if `coherence`) of the squared coherence, see the extended help of [`tfest`](@ref) and [`coherence`](@ref). Returns a named tuple with the fields `Syy, Suu, Syu, L, σH, σκ2`.
"""
function welch_analytic(ys, us; n, noverlap, window, coherence = true)
    win, _ = DSP.Periodograms.compute_window(window, n)
    nfft = nextfastfft(n)
    Xy = Vector{Vector{ComplexF64}}()
    Xu = Vector{Vector{ComplexF64}}()
    starts = Int[]
    L = foreach_window(ys, us; n, noverlap, window) do xy, xu, s
        push!(Xy, xy)
        push!(Xu, xu)
        push!(starts, s)
    end
    Y = reduce(hcat, Xy)
    X = reduce(hcat, Xu)
    nf, K = size(Y)
    check_window_count(K, 2)
    pairs, Keff = window_pairs(starts, win, n)
    check_effective_windows(Keff, 1)
    σH = zeros(nf)
    σκ2 = zeros(nf)
    for f in 1:nf
        r = analytic_frequency(reshape(X[f, :], K, 1), Y[f, :], pairs, 2π * (f - 1) / nfft, Keff, is_real_bin(f, nfft); coherence)
        σH[f] = sqrt(real(r.Σg[1, 1]))
        σκ2[f] = r.σγ2
    end
    Syy = vec(sum(abs2, Y, dims = 2))
    Suu = vec(sum(abs2, X, dims = 2))
    Syu = vec(sum(Y .* conj.(X), dims = 2))
    (; Syy, Suu, Syu, L, σH, σκ2)
end

"""
    r = corr_analytic(y, u, σ)

Correlogram spectral estimates together with the analytic estimates of the standard deviations of the transfer-function estimate and (if `coherence`) of the squared coherence, based on the equivalent number of independent windows ``K_\\text{eff} = N / \\sum_τ w_τ^2 (1 - |τ|/N)`` of the lag window ``w``. The estimates assume an input spectrum that varies slowly over the bandwidth of the lag window. Returns a named tuple with the fields `Syy, Suu, Syu, L, σH, σκ2`.
"""
function corr_analytic(y, u, σ; coherence = true)
    N = length(y)
    Syy0, Suu0, Syu = fft_corr(y, u, σ)
    Syy, Suu = real(Syy0), real(Suu0)
    # Squared lag window weighted by the number of products in each lag of the cross-correlation
    w2 = sum(abs2(w) * (1 - abs(τ) / N) for (w, τ) in zip(gaussian(2N - 1, σ), -(N - 1):(N - 1)))
    w2 >= 10 || throw(ArgumentError("The lag window is too narrow for the analytic uncertainty estimate (Σ_τ w_τ² = $(round(w2, sigdigits = 3)), at least 10 is required). Increase the width σ of the lag window."))
    Keff = N / w2
    check_effective_windows(Keff, 1)
    nf = length(Syu)
    σH = zeros(nf)
    σκ2 = fill(NaN, nf)
    for f in 1:nf
        explained = abs2(Syu[f]) / Suu[f]
        R = max(Syy[f] - explained, 0.0)
        σH[f] = sqrt(R / ((Keff - 1) * Suu[f]))
        coherence || continue
        # The transform length 2N - 1 is odd, only the zero frequency is real-valued
        realbin = f == 1
        Syy[f] > 0 || continue
        # The bias correction of snr_estimate assumes independent windows; for the lag window it
        # overcorrects, so the signal-to-noise ratio is estimated without it
        σκ2[f] = R > 0 ? coherence_std(1, Keff, max((Keff - 1) * explained / R - 1, 0.0) / Keff, realbin) : 0.0
    end
    (; Syy, Suu, Syu, L = N, σH, σκ2)
end

function tfest_analytic(r, h)
    H, N = spectra2tfest(r.Syy, r.Suu, r.Syu, h, r.L)
    H, N, FRD(H.w, r.σH)
end

function coherence_analytic(r, h)
    κ = spectra2coherence(r.Syy, r.Suu, r.Syu, h)
    κ, FRD(κ.w, r.σκ2)
end

"""
    is_real_bin(f, nfft)

Whether frequency bin `f` (one-based) of a real-valued transform of length `nfft` is the zero or Nyquist frequency, at which the transform of real-valued data is real-valued.
"""
is_real_bin(f, nfft) = f == 1 || 2(f - 1) == nfft

"""
    pairs, Keff = window_pairs(starts, win, n)

The pairs of overlapping windows of length `n` starting at the samples `starts` (in increasing order), as tuples `(k, j, ρ, Δ)` with `k < j`, the correlation `ρ = Σ_t w_t w_{t+|Δ|} / Σ_t w_t²` of the window function `win` (`nothing` for a rectangular window) and the offset `Δ = starts[k] - starts[j]`. `Keff = K² / Σ_{k,j} ρ_{kj}²` is the equivalent number of independent windows (Welch, 1967).
"""
function window_pairs(starts::AbstractVector{<:Integer}, win, n)
    w = win === nothing ? ones(n) : win
    e = sum(abs2, w)
    ρcache = Dict{Int, Float64}()
    ρ(Δ) = get!(() -> sum(w[t] * w[t+Δ] for t in 1:n-Δ; init = 0.0) / e, ρcache, Δ)
    K = length(starts)
    pairs = Tuple{Int, Int, Float64, Int}[]
    for k in 1:K
        for j in k+1:K
            Δ = starts[j] - starts[k]
            Δ < n || break
            push!(pairs, (k, j, ρ(Δ), -Δ))
        end
    end
    Keff = K^2 / (K + 2 * sum(p -> p[3]^2, pairs; init = 0.0))
    pairs, Keff
end

"""
    r = analytic_frequency(A, y, pairs, ω, Keff, realbin)

Analytic uncertainty at one frequency for the model `y = A g + v`, where row `k` of `A` (windows × inputs) and `y[k]` are the input and output transforms of window `k`, and the noise transforms are Gaussian with covariance `σ_V² C`, `C[k, j] = ρ exp(iωΔ)` for the overlapping `pairs` (see [`window_pairs`](@ref)) and `C[k, k] = 1`. Returns a named tuple with the least-squares estimate `g`, its covariance `Σg` conditional on the input, the squared (multiple) coherence `γ2` and its standard deviation `σγ2` for Gaussian input, see [`coherence_std`](@ref).
"""
function analytic_frequency(A::AbstractMatrix, y::AbstractVector, pairs, ω, Keff, realbin; coherence = true)
    K, m = size(A)
    S = A' * A
    F = cholesky(Hermitian(S); check = false)
    if !issuccess(F) # the input is not excited at this frequency
        return (; g = fill(complex(NaN), m), Σg = fill(complex(NaN), m, m), γ2 = NaN, σγ2 = NaN)
    end
    b = A' * y
    g = F \ b
    yy = sum(abs2, y)
    R = sum(abs2, y - A * g)
    explained = real(dot(b, g))
    M = Matrix{ComplexF64}(S)
    for (k, j, ρ, Δ) in pairs
        c = ρ * cis(ω * Δ)
        ak = @view A[k, :]
        aj = @view A[j, :]
        M .+= c .* conj.(ak) .* transpose(aj) .+ conj(c) .* conj.(aj) .* transpose(ak)
    end
    Si = inv(F)
    q = real(tr(Si * M))
    σv2 = R / (K - q)
    Σg = σv2 .* (Si * M * Si)
    if !coherence || yy == 0 # the coherence is undefined without output power
        return (; g, Σg, γ2 = NaN, σγ2 = NaN)
    end
    γ2 = clamp(explained / yy, 0.0, 1.0)
    σγ2 = R > 0 ? coherence_std(m, Keff, snr_estimate(explained / σv2, q, K, Keff - m, realbin), realbin) : 0.0
    (; g, Σg, γ2, σγ2)
end

"""
    θ = snr_estimate(r, q, K, ν, realbin)

Estimate of the signal-to-noise ratio ``θ = |G|^2 Φ_u / Φ_v`` from the ratio `r` between the explained output power and the estimated noise power of a window, where `q` is the expected explained power of the noise in units of the noise power of a window, `K` the number of windows, and `ν` the (effective) number of degrees of freedom of the residual. For independent windows, `r (ν - c) / ν - q` is an unbiased estimate of ``Kθ``, with `c = 1` for complex-valued and `c = 2` for real-valued transforms (`realbin`). The estimate is truncated at zero, and for overlapping windows, `ν` is approximated by the equivalent number of windows.
"""
function snr_estimate(r, q, K, ν, realbin)
    c = realbin ? 2 : 1
    factor = ν > c ? (ν - c) / ν : 1.0
    max(factor * r - q, 0.0) / K
end

"""
    check_effective_windows(Keff, m)

Throw an `ArgumentError` unless the equivalent number of independent windows `Keff` exceeds the number of inputs `m`.
"""
check_effective_windows(Keff, m) = Keff > m || throw(ArgumentError("The windows correspond to $(round(Keff, sigdigits = 3)) independent windows, which is not more than the number of inputs ($m). The analytic uncertainty estimate requires more data, a shorter window length `n`, or less overlap `noverlap`."))

"""
    coherence_std(m, Keff, θ, realbin)

Standard deviation of the squared (multiple) coherence estimate with `m` inputs and `Keff` independent windows, for jointly Gaussian input and output with the signal-to-noise ratio `θ = γ² / (1 - γ²)` of the output.

Conditional on the input, the estimate follows a noncentral beta distribution with parameters `m`, `Keff - m` and noncentrality `2δ`, where `δ = |G|² S_uu / σ_V²`, i.e., a Poisson(`δ`) mixture of beta distributions with parameters `m + j`, `Keff - m`. For Gaussian input, `δ / θ` is gamma distributed with shape parameter `Keff`, and the mixture weights are negative binomial with `Keff` trials and success probability `θ / (1 + θ)` (Goodman, 1963). For real-valued transforms (`realbin`), the degrees of freedom are halved.
"""
function coherence_std(m, Keff, θ, realbin)
    isfinite(θ) || return 0.0
    realbin ? beta_mixture_std(m / 2, (Keff - m) / 2, Keff / 2, θ) : beta_mixture_std(m, Keff - m, Keff, θ)
end

"""
    beta_mixture_std(a, b, r, θ)

Standard deviation of the mixture of beta distributions with parameters `a + j, b`, where `j` follows a negative binomial distribution with `r` trials and success probability `θ / (1 + θ)` (mean `rθ`).
"""
function beta_mixture_std(a, b, r, θ)
    b > 0 || return NaN
    θ > 0 || return sqrt(a * b / ((a + b)^2 * (a + b + 1)))
    # Conditional mean of the complement 1 - X ~ Beta(b, a + j) and conditional variance of X,
    # combined by the law of total variance to avoid cancellation for X close to one
    cmean(j) = b / (a + b + j)
    cvar(j) = (a + j) * b / ((a + b + j)^2 * (a + b + j + 1))
    μ, sd = r * θ, sqrt(r * θ * (1 + θ))
    if 24sd + 20 <= 20_000
        jlo = max(0, floor(Int, μ - 12sd - 10))
        jhi = ceil(Int, μ + 12sd + 10)
        p = θ / (1 + θ)
        js = jlo:jhi
        jm = clamp(floor(Int, (r - 1) * θ), jlo, jhi) # mode
        w = zeros(length(js)) # weights relative to the mode
        w[jm - jlo + 1] = 1.0
        for j in jm:jhi-1
            w[j - jlo + 2] = w[j - jlo + 1] * (j + r) / (j + 1) * p
        end
        for j in jm:-1:jlo+1
            w[j - jlo] = w[j - jlo + 1] * j / ((j - 1 + r) * p)
        end
    else
        # For large means, the negative binomial distribution is approximated by the gamma distribution
        # with the same mean and variance, evaluated on a dense grid
        k, s = μ^2 / sd^2, sd^2 / μ
        js = range(max(0.0, μ - 12sd), μ + 12sd, length = 20_001)
        logw = [(k - 1) * log(x) - x / s for x in js]
        w = exp.(logw .- maximum(logw))
    end
    w ./= sum(w)
    m = sum(w[i] * cmean(j) for (i, j) in enumerate(js))
    v = sum(w[i] * (cvar(j) + (cmean(j) - m)^2) for (i, j) in enumerate(js))
    sqrt(v)
end

function multiple_coherence(d::AbstractIdData; n = length(d) ÷ 10, noverlap = n ÷ 2, window = hamming, σ = 0.05, uncertainty::Val{U} = Val(false)) where U
    um = uncertainty_method(U)
    noutputs(d) == 1 || throw(ArgumentError("multiple_coherence only supports a single output."))
    ninputs(d) > 1   || throw(ArgumentError("multiple_coherence requires multiple inputs. Use `coherence` for single input."))

    y = vec(output(d))
    u = time1(input(d))
    h = sampletime(d)

    Y, X = wcfft_mimo_windows(y, u; n, noverlap, window)
    n_freqs, K = size(Y)
    n_inputs = size(X, 2)
    # With fewer retained windows than inputs + 1, every delete-one multiple coherence equals one
    um === :jackknife && check_window_count(K, n_inputs + 2)
    if um === :analytic
        check_window_count(K, n_inputs + 1)
        win, _ = DSP.Periodograms.compute_window(window, n)
        pairs, Keff = window_pairs(collect(0:(n - noverlap):(K - 1) * (n - noverlap)), win, n)
        check_effective_windows(Keff, n_inputs)
    end
    γ2 = zeros(n_freqs)
    γ2j = zeros(n_freqs, um === :jackknife ? K : 0)
    σγ2 = zeros(n_freqs)
    for f in 1:n_freqs
        Xf = X[f, :, :] # n_inputs × K
        Yf = Y[f, :]
        γ2[f] = multiple_coherence_value(Xf, Yf)
        if um === :jackknife
            for k in 1:K
                keep = [1:k-1; k+1:K]
                γ2j[f, k] = multiple_coherence_value(Xf[:, keep], Yf[keep])
            end
        elseif um === :analytic
            σγ2[f] = analytic_frequency(transpose(Xf), Yf, pairs, 2π * (f - 1) / n, Keff, is_real_bin(f, n)).σγ2
        end
    end
    w = freqvec(h, γ2)
    um === :none && return FRD(w, γ2)
    FRD(w, γ2), FRD(w, um === :jackknife ? jackknife_std(γ2j) : σγ2)
end

"""
    γ² = multiple_coherence_value(X, Y)

Multiple coherence at one frequency, given the transforms `X` (inputs × windows) and `Y` (windows) of the Welch windows.
"""
function multiple_coherence_value(X, Y)
    Syy = sum(abs2, Y)
    Suu = X * X'
    s_xy = X * conj.(Y)
    num = real(dot(s_xy, Suu \ s_xy))
    clamp(num / Syy, 0.0, 1.0)
end

"""
    Y, X = wcfft_mimo_windows(y, u; n, noverlap, window)

Discrete Fourier transforms (non-negative frequencies) of the Welch windows of the output `y` and the inputs `u` (time × inputs), taken along the time axis: `Y` of size (number of frequency bins) × (number of windows) and `X` of size (number of frequency bins) × (number of inputs) × (number of windows).
"""
function wcfft_mimo_windows(y::AbstractVector, u::AbstractMatrix; n = length(y) ÷ 10, noverlap = n ÷ 2, window = hamming)
    n_samples, n_inputs = size(u)
    n_samples == length(y) || throw(DimensionMismatch("Input and output lengths differ"))
    win, norm2 = DSP.Periodograms.compute_window(window, n)
    applywin(x) = win === nothing ? x : x .* win
    starts = 1:(n - noverlap):(n_samples - n + 1)
    n_freqs = n ÷ 2 + 1
    Y = zeros(ComplexF64, n_freqs, length(starts))
    X = zeros(ComplexF64, n_freqs, n_inputs, length(starts))
    for (k, i) in enumerate(starts)
        Y[:, k] .= rfft(applywin(y[i:i+n-1]))
        X[:, :, k] .= rfft(applywin(u[i:i+n-1, :]), 1)
    end
    Y, X
end



"""
    ir, t, Σ = impulseest(d::AbstractIdData, n; λ=0, estimator=ls)

Estimates the system impulse response by fitting an `n`:th order FIR model. Returns impulse-response estimate, time vector and covariance matrix.

This function only supports single-output data, use [`okid`](@ref) for multi-output data.

See also [`impulseestplot`](@ref) and [`okid`](@ref).
"""
function impulseest(d::AbstractIdData, n; λ = 0, estimator = ls, cov=true)
    d.ny == 1 || error("impulseest only supports single-output data, consider using the function okid instead")
    h, y, u = d.Ts, time1(output(d)), time1(input(d))
    N = min(size(u, 1), size(y, 1))
    @views yt, A = getARXregressor(y[1:N], u[1:N,:], 0, d.nu == 1 ? n : fill(n, d.nu); inputdelay = d.nu == 1 ? 0 : zeros(Int, d.nu))
    A .*= h # We adjust for the sample time here in order to get both ir and Σ adjusted correctly
    ir = estimator(A, yt, λ)
    t = range(0, length = n, step = h)
    Σ = cov ? parameter_covariance(yt, A, ir, λ) : nothing
    if d.nu > 1
        ir = reshape(ir, :, d.nu)
    end
    ir, t, Σ
end
