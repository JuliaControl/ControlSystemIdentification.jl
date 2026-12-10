"""
    pbsid(data::InputOutputData, nx = :auto; p, f = p, recursive_weight = false, zeroD = false, stable = true, scaleU = true, verbose = false, svd = svd!)

Estimate a state-space model in innovation form using the predictor-based subspace identification method PBSIDopt.

The method first estimates a one-step VARX predictor of order `p`. The product of the extended observability matrix and the extended controllability matrix of the predictor is formed from the Markov parameters of the VARX model, and the singular value decomposition of this product multiplied by the matrix of past inputs and outputs yields an estimate of the state sequence. The system matrices are finally obtained by linear regression on the estimated state sequence. Since only the one-step predictor is estimated, the innovation is uncorrelated with the regressors also when the data is collected in closed loop, and the method is consistent under feedback provided that the input is sufficiently exciting. If the controller has a direct feedthrough from the measured output to the input, the input at time ``k`` is correlated with the innovation at time ``k``, and `zeroD = true` is then required for consistency.

# Arguments
- `data`: Identification data [`iddata`](@ref)
- `nx`: State dimension. With `:auto`, the state dimension is chosen as the number of singular values larger than the geometric mean of the largest and the smallest singular value.
- `f`: Future horizon, the number of block rows of the extended observability matrix. Defaults to `p`, see [`ControlSystemIdentification.pbsid_horizons`](@ref).
- `p`: Past horizon, the order of the VARX predictor (`p ≥ f`). The default is the lag order of a VARX model selected by AIC, bounded below by `nx`, see [`ControlSystemIdentification.pbsid_horizons`](@ref). The truncation of the predictor to `p` lags requires that ``(A-KC)^p`` is small. The data must be sufficiently exciting for all `p(n_u+n_y)` regressors of the predictor to be determined; with a periodic reference signal of few frequencies, this limits `p` (a warning is emitted if the regressor matrix is rank deficient).
- `recursive_weight`: If `true`, block row ``h`` of the matrix whose singular value decomposition yields the state sequence is augmented by the preceding block rows premultiplied by the output coefficients of the VARX predictor. If `false`, the singular value decomposition is unweighted. The weighting replaces the observability matrix of the predictor, formed from ``A-KC``, by the observability matrix of the system, formed from ``A``. If the poles of the predictor are fast, which is the case for a high signal-to-noise ratio, the unweighted singular value decomposition effectively uses only the first few block rows, while the weighted decomposition emphasizes slow and lightly damped modes of the system; this may improve multi-step prediction and the selection of the state dimension from the singular values. The weighting is not suitable for unstable systems or systems with eigenvalues close to the unit circle, for which the powers of ``A`` grow with the block row, and errors in the estimated VARX coefficients accumulate in the recursion for short or noisy data sets.
- `zeroD`: Force the direct feedthrough `D` to be zero. Also excludes the current input from the VARX predictor.
- `stable`: If the estimated `A` has eigenvalues on or outside the unit circle, project them into the unit disc with [`schur_stab`](@ref) and refit `B` and `K` for the modified `A`. Set `stable = false` to identify unstable plants.
- `scaleU`: Scale the inputs to unit standard deviation during the estimation.
- `verbose`: Print diagnostic information.
- `svd`: The function used to compute the singular value decomposition.

# Returns
An [`N4SIDStateSpace`](@ref) containing the identified system, the Kalman gain, the joint covariance of the residuals of the state and output equations (`Q`, `R`, `S`), the solution `P` of the corresponding Riccati equation, the estimated initial state and the singular values.

# References
- Chiuso, A. (2007). The role of vector autoregressive modeling in predictor-based subspace identification. Automatica, 43(6).
- van der Veen, G., van Wingerden, J.-W., Bergamasco, M., Lovera, M., Verhaegen, M. (2013). Closed-loop subspace identification methods: an overview. IET Control Theory & Applications, 7(10).
"""
function pbsid(
    d::InputOutputData,
    nx = :auto;
    verbose = false,
    f = nothing,
    p = nothing,
    recursive_weight::Bool = false,
    stable = true,
    zeroD = false,
    svd::F1 = svd!,
    scaleU = true,
) where {F1}
    if p === nothing || f === nothing
        p0, f0 = pbsid_horizons(time2(output(d)), time2(input(d)), nx)
        p = something(p, f === nothing ? p0 : max(f, p0))
        f = something(f, min(f0, p))
    end
    f >= 1 || throw(ArgumentError("The future horizon f must be at least 1"))
    nx !== :auto && f < nx && throw(ArgumentError("f must be at least nx"))
    p >= f || throw(ArgumentError("p (past horizon) must be >= f (future horizon)"))
    T = float(eltype(output(d)))
    y = T.(time2(output(d)))
    u = T.(time2(input(d)))
    nu, ny = size(u, 1), size(y, 1)
    length(d) - p >= p * (nu + ny) + nu || throw(ArgumentError("Too few samples for the VARX predictor of order p = $p"))
    Ts = sampletime(d)

    if scaleU
        CU = vec(std(u, dims=2))
        CU[CU .== 0] .= 1
        u ./= CU
    end

    s, X = _pbsid_compute_x(u, y, f, p; recursive_weight, zeroD, svd, verbose)
    S = s.S

    if nx === :auto
        nx = max(1, sum(S .> sqrt(S[1] * S[end])))
        verbose && @info "Choosing order $nx"
    end
    nx <= length(S) || throw(ArgumentError("nx must be at most f*ny = $(length(S))"))
    verbose && @info "PBSIDopt: nx=$nx, f=$f, p=$p, recursive_weight=$recursive_weight"

    x = X[1:nx, :]
    A, B, C, D, K, Q, R, Scov = _pbsid_mats(x, u, y, p; zeroD, stable, verbose)
    fve = sum(S[1:nx]) / sum(S)

    P = try
        MatrixEquations.ared(copy(A'), copy(C'), R, Q, Scov)[1]
    catch
        verbose && @warn "The Riccati equation could not be solved, P is set to NaN"
        fill(T(NaN), nx, nx)
    end

    if scaleU
        B = B ./ CU'
        D = D ./ CU'
    end

    sys = ss(A, B, C, D, Ts)
    # The estimated state sequence starts at sample p+1, the initial state at sample 1 is estimated separately
    x0 = try
        estimate_x0(N4SIDStateSpace(sys, Q, R, Scov, K, P, zeros(T, nx), s, fve), d)
    catch
        zeros(T, nx)
    end
    return N4SIDStateSpace(sys, Q, R, Scov, K, P, x0, s, fve)
end


function _pbsid_compute_x(u, y, f, p; recursive_weight=false, zeroD=false, svd=svd!, verbose=false)
    nu, N = size(u)
    ny = size(y, 1)
    nz = nu + ny
    T = eltype(y)

    # Column c of the past data matrix Z corresponds to sample k = p + c, and block i
    # contains z(k-i) = [u(k-i); y(k-i)].
    j = N - p
    Z = zeros(T, p * nz, j)
    for i in 1:p
        Z[(i-1)*nz+1 : (i-1)*nz+nu, :] = u[:, p-i+1 : N-i]
        Z[(i-1)*nz+nu+1 : i*nz, :]     = y[:, p-i+1 : N-i]
    end

    # One-step VARX predictor y(k) = Σᵢ Ξᵢ z(k-i) + D u(k) + e(k), where Ξᵢ = C Ã^(i-1) [B̃ K],
    # Ã = A - KC, B̃ = B - KD. Under feedback, e(k) is uncorrelated with the past data, but
    # the future inputs in a multi-step predictor are correlated with past innovations.
    Φ = zeroD ? Z : [Z; u[:, p+1:N]]
    rΦ = rank(Φ)
    if rΦ < size(Φ, 1)
        @warn "The regressor matrix of the VARX predictor has rank $rΦ < $(size(Φ, 1)); the data is not sufficiently exciting for p = $p, and the Markov parameters of the predictor are not uniquely determined. Reduce p or use a reference signal with more frequency content."
    end
    VARX = (y[:, p+1:N] / Φ)[:, 1:p*nz]

    # Γ_f K_p is formed from the Markov parameters of the predictor: block row h (h = 0,…,f-1),
    # block column i contains C Ã^(h+i-1) [B̃ K] = Ξ_{h+i}, truncated to zero for h+i > p.
    LK = zeros(T, f * ny, p * nz)
    for h in 0:f-1, i in 1:p-h
        LK[h*ny+1:(h+1)*ny, (i-1)*nz+1:i*nz] = VARX[:, (i+h-1)*nz+1:(i+h)*nz]
    end

    if recursive_weight
        # Recursive weighting: Lʷ_h = L_h + Σ_{i=1}^h Ξᵢʸ Lʷ_{h-i},
        # where Ξᵢʸ contains the output columns of Ξᵢ.
        for h in 1:f-1, i in 1:h
            Ξy = VARX[:, (i-1)*nz+nu+1:i*nz]
            LK[h*ny+1:(h+1)*ny, :] .+= Ξy * LK[(h-i)*ny+1:(h-i+1)*ny, :]
        end
    end

    s = svd(LK * Z)
    X = Diagonal(s.S) * s.Vt
    return s, X
end

function _pbsid_mats(x, u, y, p; zeroD=false, stable=true, verbose=false)
    nx, N = size(x)
    nu = size(u, 1)
    ny = size(y, 1)
    # Column c of x corresponds to sample p + c
    ua = u[:, p+1:p+N]
    ya = y[:, p+1:p+N]

    # Output equation y = C x + D u + e
    if zeroD
        C = ya / x
        D = zeros(eltype(C), ny, nu)
    else
        CD = ya / [x; ua]
        C = CD[:, 1:nx]
        D = CD[:, nx+1:end]
    end
    e = ya - C * x - D * ua

    # State equation x⁺ = A x + B u + K e
    xn, xp, up, ep = x[:, 2:end], x[:, 1:end-1], ua[:, 1:end-1], e[:, 1:end-1]
    ABK = xn / [xp; up; ep]
    A = ABK[:, 1:nx]
    B = ABK[:, nx+1:nx+nu]
    K = ABK[:, nx+nu+1:end]

    if stable && maximum(abs, eigvals(A)) >= 1
        verbose && @info "Stabilizing the estimated A matrix"
        A = schur_stab(A)
        BK = (xn - A * xp) / [up; ep]
        B = BK[:, 1:nu]
        K = BK[:, nu+1:end]
    end

    # Joint covariance of the residuals of the state and output equations over the same samples
    w = xn - A * xp - B * up
    Ns = size(w, 2)
    Q = Symmetric(w * w' / Ns)
    R = Symmetric(ep * ep' / Ns)
    S = w * ep' / Ns

    if maximum(abs, eigvals(A - K * C)) >= 1
        verbose && @warn "The estimated predictor is unstable, K is recomputed from the Riccati equation"
        K = MatrixEquations.ared(copy(A'), copy(C'), R, Q, S)[3]'
    end
    return A, B, C, D, K, Matrix(Q), Matrix(R), S
end

"""
    p, f = pbsid_horizons(y, u, nx)

Default past horizon `p` and future horizon `f` of [`pbsid`](@ref) for output data `y` (`ny × N`), input data `u` (`nu × N`) and state dimension `nx`. The past horizon is the lag order of a VARX model selected by AIC ([`ControlSystemIdentification.varx_aic_lag`](@ref)) with the maximal lag order `N ÷ (6(nu + ny))` (at most 50), bounded above by the largest lag order for which the past data are linearly independent ([`ControlSystemIdentification.pbsid_full_rank_lag`](@ref)) and below by `nx` (by `1` if `nx = :auto`), and `f = p`. Since the VARX model selected by AIC is the predictor that PBSID estimates, this choice limits the order of the predictor to what the data determine. The upper bound applies, for example, to closed-loop data with a periodic reference signal of few frequencies, for which the delayed samples of ``u + Ly`` are linearly dependent and the Markov parameters of a VARX predictor of higher order are not uniquely determined.
"""
function pbsid_horizons(y, u, nx)
    ny, N = size(y)
    nu = size(u, 1)
    lo = nx === :auto ? 1 : nx
    kmax = clamp(N ÷ (6 * (nu + ny)), 1, 50)
    k = try
        varx_aic_lag(y, u, kmax)
    catch
        lo
    end
    p = max(min(k, pbsid_full_rank_lag(y, u, kmax)), lo)
    p, p
end

"""
    k = pbsid_full_rank_lag(y, u, kmax)

Return the largest lag order `k ≤ kmax` for which the past data `[u(t-j); y(t-j)]`, `j = 1, …, k`, are linearly independent, determined from the diagonal of the triangular factor of the regressors ordered by lag.
"""
function pbsid_full_rank_lag(y, u, kmax)
    ny, N = size(y)
    nu = size(u, 1)
    nz = nu + ny
    t = kmax+1:N
    Φ = reduce(vcat, [[u[:, t .- j]; y[:, t .- j]] for j in 1:kmax])
    dR = abs.(diag(qr(Float64.(Φ')).R))
    tol = sqrt(eps()) * maximum(dR)
    for k in 1:kmax
        all(>(tol), @view(dR[(k-1)*nz+1:k*nz])) || return k - 1
    end
    kmax
end
