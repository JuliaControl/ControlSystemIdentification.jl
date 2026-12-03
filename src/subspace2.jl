
function find_BD(A,K,C,U,Y,m, zeroD=false, estimator=\, weights=nothing)
    T = eltype(A)
    nx = size(A, 1)
    p = size(C, 1)
    N = size(U, 2)
    A = A-K*C
    ε = lsim(ss(A,K,C,0,1), Y)[1] # innovation sequence
    φB = zeros(p, N, m*nx)
    for (j,k) in Iterators.product(1:nx, 1:m)
        E = zeros(nx)
        E[j] = 1
        fsys = ss(A, E, C, 0, 1)
        u = U[k:k,:]
        uf = lsim(fsys, u)[1]
        r = (k-1)*nx+j
        φB[:,:,r] = uf 
    end
    φx0 = zeros(p, N, nx)
    x0u = zeros(1, N)
    for (j,k) in Iterators.product(1:nx, 1:1)
        E = zeros(nx)
        x0 = zeros(nx); x0[j] = 1
        fsys = ss(A, E, C, 0, 1)
        uf = lsim(fsys, x0u; x0)[1]
        r = (k-1)*nx+j
        φx0[:,:,r] = uf 
    end
    if !zeroD
        φD = zeros(p, N, m*p)
        for (j,k) in Iterators.product(1:p, 1:m)
            E = zeros(p)
            E[j] = 1
            fsys = ss(E, 1)
            u = U[k:k,:]
            uf = lsim(fsys, u)[1]
            r = (k-1)*p+j
            φD[:,:,r] = uf 
        end
    end

    φ3 = zeroD ? cat(φB, φx0, dims=Val(3)) : cat(φB, φx0, φD, dims=Val(3))
    # φ4 = permutedims(φ3, (1,3,2))
    φ = reshape(φ3, p*N, :)
    if weights === nothing
        BD = estimator(φ, vec(Y .- ε))
    else
        BD = estimator(φ, vec(Y .- ε), weights)
    end
    B = copy(reshape(BD[1:m*nx], nx, m))
    x0 = BD[m*nx .+ (1:nx)]
    if zeroD
        D = zeros(T, p, m)
    else
        D = reshape(BD[end-p*m+1:end], p, m)
        B .+= K*D
    end
    B,D,x0
end

function find_BDf(A, C, U, Y, λ, zeroD, Bestimator, estimate_x0)
    nx = size(A,1)
    ny, nw = size(Y)
    nu = size(U, 1)
    if estimate_x0
        ue = [U; transpose(λ)] # Form "extended input"
        nup1 = nu + 1
    else
        ue = U
        nup1 = nu
    end

    sys0 = ss(A,I(nx),C,0) 
    F = evalfr2(sys0, λ)
    # Form kron matrices
    if zeroD      
        AA = similar(U, nw*ny, nup1*nx)
        for i in 1:nw
            r = ny*(i-1) + 1:ny*i
            for j in 1:nup1
                @views AA[r, ((j-1)nx) + 1:j*nx] .= ue[j, i] .* (F[:, :, i])
            end
        end
    else
        AA = similar(U, nw*ny, nup1*nx+nu*ny) 
        for i in 1:nw
            r = (ny*(i-1) + 1) : ny*i
            for j in 1:nup1
                @views AA[r, (j-1)nx + 1:j*nx] .= ue[j, i] .* (F[:, :, i])
            end
            for j in 1:nu
                AA[r, nup1*nx + (j-1)ny + 1:nup1*nx+ny*j] = ue[j, i] * I(ny)
            end
        end
    end
    vy = vec(Y)
    YY = [real(vy); imag(vy)]
    AAAA = [real(AA); imag(AA)]
    BD = Bestimator(AAAA, YY)
    e = YY - AAAA*BD
    B = reshape(BD[1:nx*nup1], nx, :)
    D = zeroD ? zeros(eltype(B), ny, nu) : reshape(BD[nx*nup1+1:end], ny, nu)
    if estimate_x0
        x0 = B[:, end]
        B = B[:, 1:end-1]
    else
        x0 = zeros(eltype(B), nx)
    end
    return B, D, x0, e
end

function find_CDf(A, B, U, Y, λ, x0, zeroD, Bestimator, estimate_x0)
    nx = size(A,1)
    ny, nw = size(Y)
    nu = size(U, 1)
    if estimate_x0
        Ue = [U; transpose(λ)] # Form "extended input"
        Bx0 = [B x0]
    else
        Ue = U
        Bx0 = B
    end

    sys0 = ss(A,Bx0,I(nx),0)
    F = evalfr2(sys0, λ, Ue)
    # Form kron matrices
    if zeroD      
        AA = F
    else
        AA = [F; U]
    end


    YY = [real(transpose(Y)); imag(transpose(Y))]
    AAAA = [real(AA) imag(AA)]
    CD = Bestimator(transpose(AAAA), YY) |> transpose
    e = YY - transpose(AAAA)*transpose(CD)
    C = CD[:, 1:nx]
    D = zeroD ? zeros(eltype(C), ny, nu) : CD[:, nx+1:end]
    return C, D, e
end

function proj(Yi, U)
    UY = [U; Yi]
    l = lq(UY)
    L = l.L
    Q = Matrix(l.Q) # (pr+mr+s × N) but we have adjusted effective N
    Uinds = 1:size(U,1)
    Yinds = (1:size(Yi,1)) .+ Uinds[end]
    # if Yi === Y
        # @assert size(Q) == (p*r+m*r, N) "size(Q) == $(size(Q))"
        # @assert Yinds[end] == p*r+m*r
    # end
    L22 = L[Yinds, Yinds]
    Q2 = Q[Yinds, :]
    L22*Q2
end

"""
    subspaceid(
        data::InputOutputData,
        nx = :auto;
        verbose = false,
        r = nx === :auto ? min(length(data) ÷ 20, 50) : subspace_horizon(output(data), input(data), nx),
        s1 = r, # number of past outputs
        s2 = r, # number of past inputs
        W = :MOESP,
        zeroD = false,
        stable = true, 
        focus = :prediction,
        svd::F1 = svd!,
        scaleU = true,
        Aestimator::F2 = \\,
        Bestimator::F3 = \\,
        weights = nothing,
        uncertainty = Val(false),
        nboot = 200,
        rng = Random.default_rng(),
    ) 

    sys, sysp = subspaceid(data, nx; uncertainty = Val(true), kwargs...)

Estimate a state-space model using subspace-based identification. Several different subspace-based algorithms are available, and can be chosen using the `W` keyword. Options are `:MOESP, :CVA, :N4SID, :IVM`.

Ref: Ljung, Theory for the user.

Resistance against outliers can be improved by supplying a custom factorization algorithm and replacing the internal least-squares estimators. See the documentation for the keyword arguments `svd`, `Aestimator`, and `Bestimator` below.

The returned model is of type `N4SIDStateSpace` and contains the field `sys` with the system model, as well as covariance matrices for a Kalman filter.

# Arguments:
- `data`: Identification data [`iddata`](@ref)
- `nx`: Rank of the model (model order)
- `verbose`: Print stuff?
- `r`: Prediction horizon. If `nx` is an integer, the default is computed by [`ControlSystemIdentification.subspace_horizon`](@ref) from the lag order of a VARX model selected by AIC, the model order `nx`, the length of the data and the numbers of inputs and outputs. If `nx = :auto`, the default is `min(length(data) ÷ 20, 50)`. Longer horizons reduce the bias of the estimated noise model `K, Q, R, S` for systems with lightly damped poles, but increase the variance of the estimate and the computation time, in particular for multiple-input multiple-output systems and short data sets.
- `s1`: past horizon of outputs, defaults to `r`
- `s2`: past horizon of inputs, defaults to `r`
- `W`: Weight type, choose between `:MOESP, :CVA, :N4SID, :IVM`
- `zeroD`: Force the `D` matrix to be zero.
- `stable`: Stabilize unstable system using eigenvalue reflection.
- `focus`: `:prediction` or `simulation`
- `svd`: The function to use for `svd`. For resistance against outliers, consider using `TotalLeastSquares.rpca` to preprocess the data matrix before applying `svd`, like `svd = A->svd!(rpca(A)[1])`.
- `scaleU`: Rescale the input channels to have the same energy.
- `Aestimator`: Estimator function used to estimate `A,C`. The default is `\`, i.e., least squares, but robust estimators, such as `irls, flts, rtls` from [TotalLeastSquares.jl](https://github.com/baggepinnen/TotalLeastSquares.jl/), can be used to gain resistance against outliers.
- `Bestimator`: Estimator function used to estimate `B,D`. Weighted estimation can be eachieved by passing `wls` from TotalLeastSquares.jl together with the `weights` keyword argument.
- `weights`: A vector of weights can be provided if the `Bestimator` is `wls`. 
- `uncertainty`: `Val(true)` additionally returns an ensemble of models that represents the estimation uncertainty, see "Uncertainty" below.
- `nboot`: The number of bootstrap estimates (particles) when `uncertainty = Val(true)`.
- `rng`: The random number generator used to resample the innovations when `uncertainty = Val(true)`.

# Uncertainty
With `uncertainty = Val(true)`, the estimated model `sys` is returned together with an `N4SIDStateSpace` model `sysp` whose matrices `A, B, C, D, K, Q, R, S, P` and initial state `x` have `MonteCarloMeasurements.Particles` entries. Particle `i` of every entry belongs to the `i`-th of `nboot` models obtained with a residual bootstrap:
1. The innovations ``e`` of `sys` are computed on `data`, centered, and resampled with replacement.
2. New outputs are simulated with the innovation model `sys`, the input of `data`, the resampled innovations and the estimated initial state.
3. A model with the state dimension of `sys` is estimated from the simulated data with the same keyword arguments.

The models are estimated independently and are therefore expressed in different state bases. Quantities that are invariant to the choice of state basis, such as frequency responses, poles, stability, and simulated responses, can be computed for each particle. Statistics of the entries of `A, B, C, K, Q, S, P` and `x`, and the model with the mean of the particles, are not meaningful. Functions of the model that are not smooth, for example the sorted poles, are best interpreted through the individual particles, such as the fraction of particles with a pole in a given region, rather than through the mean and standard deviation.

Computations with `Particles` in functions that compare numbers, such as the pivoting in `freqresp` and `bode`, require unsafe comparisons, for example `MonteCarloMeasurements.@unsafe bodev(sysp, w; balance = false)`. Unsafe comparisons compare the means of the particles, so comparisons such as `isstable(sysp)` do not reflect the individual models. The model of particle `i` is obtained as `ss(vecindex.(sysp.A, i), vecindex.(sysp.B, i), vecindex.(sysp.C, i), vecindex.(sysp.D, i), sysp.Ts)` with `MonteCarloMeasurements.vecindex`.

The bootstrap treats `sys` as the system that generated the data and the innovations as independent and identically distributed. It does not account for errors in the model order, and requires that `sys` is stable. Each bootstrap estimate costs as much as the estimate `sys`.

The residual bootstrap relies on the estimated noise model `K`. The bias of this noise model depends on the horizons `r`, `s1` and `s2`, see the documentation of the argument `r`. In Monte Carlo experiments with the default horizons, systems of order two to four, a white-noise input and 2000 or 8000 samples, the bootstrap standard deviation of the magnitude of the frequency response was 0.85–1.35 times the standard deviation over noise realizations.

# Extended help
A more accurate prediciton model can sometimes be obtained using [`newpem`](@ref), which is also unbiased for closed-loop data (`subspaceid` is biased for closed-loop data, see example in the docs). The prediction-error method is iterative and generally more expensive than `subspaceid`, and uses this function (by default) to form the initial guess for the optimization.
"""
function subspaceid(
    data::InputOutputData,
    nx = :auto;
    verbose = false,
    r = nothing, # the maximal prediction horizon used, computed from the data by default
    s1 = r, # number of past outputs
    s2 = r, # number of past inputs
    γ = nothing, # discarded, aids switching from n4sid
    W = :MOESP,
    zeroD = false,
    stable = true, 
    focus = :prediction,
    svd::F1 = svd!,
    scaleU = true,
    Aestimator::F2 = \,
    Bestimator::F3 = \,
    weights = nothing,
    uncertainty::Val{UM} = Val(false),
    nboot::Integer = 200,
    rng = Random.default_rng(),
) where {F1,F2,F3,UM}

    UM isa Bool || throw(ArgumentError("uncertainty must be Val(true) or Val(false), got Val($(repr(UM)))"))
    UM && nboot < 2 && throw(ArgumentError("The residual bootstrap requires nboot ≥ 2, got nboot = $nboot"))
    y, u = copy(time1(output(data))), copy(time1(input(data)))
    if r === nothing
        r = nx === :auto ? min(length(data) ÷ 20, 50) : subspace_horizon(y', u', nx)
    end
    s1 === nothing && (s1 = r)
    s2 === nothing && (s2 = r)
    nx !== :auto && r < nx && throw(ArgumentError("r must be at least nx"))
    if scaleU
        CU = std(u, dims=1)
        u ./= CU
    end
    t, p = size(y, 1), size(y, 2)
    m = size(u, 2)
    t0 = max(s1,s2)+1
    s = s1*p + s2*m
    N = t - r + 1 - t0
    verbose && @info "Estimating with r = $r, s1 = $s1, s2 = $s2, stability constraint = $stable, zeroD = $zeroD, focus = $focus, scaleU = $scaleU"

    @views @inbounds function hankel(u::AbstractArray, t0, r)
        d = size(u, 2)
        H = zeros(eltype(u), r * d, N)
        for ri = 1:r, Ni = 1:N
            H[(ri-1)*d+1:ri*d, Ni] = u[t0+ri+Ni-2, :] # TODO: should start at t0
        end
        H
    end

    # 1. Form G  (10.103). (10.100). (10.106). (10.114). and (10.108).

    Y = hankel(y, t0, r) # these go forward in time
    U = hankel(u, t0, r) # these go forward in time
    # @assert all(!iszero, Y) # to be turned off later
    # @assert all(!iszero, U) # to be turned off later
    @assert size(Y) == (r*p, N)
    @assert size(U) == (r*m, N)
    φs(t) = [ # 10.114
        y[t-1:-1:t-s1, :] |> vec # QUESTION: not clear if vec here or not, Φ should become s × N, should maybe be transpose before vec, but does not appear to matter
        u[t-1:-1:t-s2, :] |> vec
    ]

    Φ = reduce(hcat, [φs(t) for t ∈ t0:t0+N-1]) # 10.108. Note, t can not start at 1 as in the book since that would access invalid indices for u/y. At time t=t0, φs(t0-1) is the first "past" value
    @assert size(Φ) == (s, N)

    UΦY = [U; Φ; Y]
    l = lq!(UΦY)
    L = l.L
    Q = Matrix(l.Q) # (pr+mr+s × N) but we have adjusted effective N
    @assert size(Q) == (p*r+m*r+s, N) "size(Q) == $(size(Q)), if this fails, you may need to lower the prediction horizon r which is currently set to $r"
    Uinds = 1:size(U,1)
    Φinds = (1:size(Φ,1)) .+ Uinds[end]
    Yinds = (1:size(Y,1)) .+ (Uinds[end]+s)
    @assert Yinds[end] == p*r+m*r+s
    L1 = L[Uinds, Uinds]
    L2 = L[s1*p+(r+s2)*m+1:end, 1:s1*p+(r+s2)*m+p]
    L21 = L[Φinds, Uinds]
    L22 = L[Φinds, Φinds]
    L32 = L[Yinds, Φinds]
    Q1 = Q[Uinds, :]
    Q2 = Q[Φinds, :]

    Ĝ = L32*(L22\[L21 L22])*[Q1; Q2] # this G is used for N4SID weight, but also to form Yh for all methods
    # 2. Select weighting matrices W1 (rp × rp)
    # and W2 (p*s1 + m*s2 × α) = (s × α)
    @assert size(Ĝ, 1) == r*p
    if W ∈ (:MOESP, :N4SID)
        if W === :MOESP
            W1 = I
            # W2 = 1/N * (Φ*ΠUt*Φ')\Φ*ΠUt
            G = L32*Q2 #* 1/N# QUESTION: N does not appear to matter here
        elseif W === :N4SID
            W1 = I
            # W2 = 1/N * (Φ*ΠUt*Φ')\Φ
            G = Ĝ #* 1/N
        end
    elseif W ∈ (:IVM, :CVA)
        if W === :IVM
            YΠUt = proj(Y, U)
            G = YΠUt*Φ' #* 1/N # 10.109, pr×s # N does not matter here
            @assert size(G) == (p*r, s)
            W1 = sqrt(Symmetric(pinv(1/N * (YΠUt*Y')))) |> real
            W2 = sqrt(Symmetric(pinv(1/N * Φ*Φ'))) |> real
            G = W1*G*W2
            @assert size(G, 1) == r*p
        elseif W === :CVA
            W1 = L[Yinds,[Φinds; Yinds]]
            ull1,sll1 = svd(W1)
            sll1 = Diagonal(sll1[1:r*p])
            Or,Sn = svd(pinv(sll1)*ull1'*L32)
            Or = ull1*sll1*Or
            # ΦΠUt = proj(Φ, U)
            # W1 = pinv(sqrt(1/N * (YΠUt*Y'))) |> real
            # W2 = pinv(sqrt(1/N * ΦΠUt*Φ')) |> real
            # G = W1*G*W2
        end
        # @assert size(W1) == (r*p, r*p)
        # @assert size(W2, 1) == p*s1 + m*s2
    else
        throw(ArgumentError("Unknown choice of W"))
    end

    # 3. Select R and define Or = W1\U1*R
    sv = W === :CVA ? svd(L32) : svd(G)
    if nx === :auto
        nx = sum(sv.S .> sqrt(sv.S[1] * sv.S[end]))
        verbose && @info "Choosing order $nx"
    end
    n = nx
    S1 = sv.S[1:n]
    R = Diagonal(sqrt.(S1))
    if W !== :CVA
        U1 = sv.U[:, 1:n]
        V1 = sv.V[:, 1:n]
        Or = W1\(U1*R)
    end
    
    fve = sum(S1) / sum(sv.S)
    verbose && @info "Fraction of variance explained: $(fve)"

    C = Or[1:p, 1:n]
    A = Aestimator(Or[1:p*(r-1), 1:n] , Or[p+1:p*r, 1:n])
    if stable !== false && !all(e->abs(e)<=1, eigvals(A)) # newpem passes a numeric stability margin
        verbose && @info "A matrix unstable, stabilizing by reflection"
        A = reflectd(A)
    end

    P, K, Qc, Rc, Sc = find_PK(L1,L2,Or,n,p,m,r,s1,s2,A,C,N)

    # 4. Estimate B, D, x0 by linear regression
    B,D,x0 = find_BD(A, (focus === :prediction)*K, C, transpose(u), transpose(y), m, zeroD, Bestimator, weights)
    # TODO: iterate find C/D and find B/D a couple of times

    if scaleU
        B ./= CU
        D ./= CU
    end

    # 5. If noise model, form Xh from (10.123) and estimate noise contributions using (10.124)
    # Yh,Xh = let
    #     # if W === :N4SID
    #     # else
    #     # end
    #     svi = svd(Ĝ) # to form Yh, use N4SID weight
    #     U1i = svi.U[:, 1:n]
    #     S1i = svi.S[1:n]
    #     V1i = svi.V[:, 1:n]
    #     Yh = U1i*Diagonal(S1i)*V1i' # This expression only valid for N4SID?
    #     Lr = R\U1i'
    #     Xh = Lr*Yh
    #     Yh,Xh
    # end


    # CD = Yh[1:p, :]/[Xh; !zeroD*U[1:m, :]]  
    # C2 = CD[1:p, 1:n]
    # D2 = CD[1:p, n+1:end]
    # AB = Xh[:, 2:end]/[Xh[:, 1:end-1]; U[1:m, 1:end-1]]
    # A2 = AB[1:n, 1:n]
    # B2 = AB[1:n, n+1:end]
    
    sys = N4SIDStateSpace(ss(A,  B,  C,  D, data.Ts), Qc,Rc,Sc,K,P,x0,sv,fve)
    UM || return sys
    sys, subspace_residual_bootstrap(sys, data, nboot, rng; r, s1, s2, W, zeroD, stable, focus, svd, scaleU, Aestimator, Bestimator, weights)
end

"""
    k = varx_aic_lag(y, u, kmax)

Return the lag order `k ≤ kmax` with the smallest AIC of the VARX model
```math
y_t = D u_t + \\sum_{j=1}^{k} (A_j y_{t-j} + B_j u_{t-j}) + e_t
```
where `y` is `p × N` and `u` is `m × N`. All lag orders are fitted to the samples `kmax+1:N`. The regressors are ordered by lag in a single QR factorization, so the residual covariance of lag order `k` is obtained from the trailing block of the triangular factor.
"""
function varx_aic_lag(y, u, kmax)
    p, N = size(y)
    m = size(u, 1)
    kmax ≥ 1 || throw(ArgumentError("kmax must be at least 1, got $kmax"))
    nt = N - kmax
    nreg = m + kmax * (m + p)
    nt > nreg + p || throw(ArgumentError("The VARX model of lag order kmax = $kmax has $nreg regressors, which requires more than $(nreg + p + kmax) samples, got $N"))
    t = kmax+1:N
    Φ = reduce(vcat, [[u[:, t]]; [[y[:, t .- j]; u[:, t .- j]] for j in 1:kmax]])
    Φ = Float64.(Φ)
    Y = Float64.(y[:, t])
    R = qr([Φ' Y']).R
    dR = abs.(diag(R)[1:nreg])
    # The trailing block of the triangular factor equals the residual factor of each nested regression only if the leading regressors are linearly independent
    fullrank = minimum(dR) > sqrt(eps()) * maximum(dR)
    ycols = nreg .+ (1:p)
    best, kbest = Inf, 1
    for k in 1:kmax
        nk = m + k * (m + p) # number of regressors of lag order k
        Rk = if fullrank
            R[nk+1:end, ycols]
        else
            Φk = Φ[1:nk, :]
            E = Y' - Φk' * (pinv(Φk') * Y')
            E
        end
        # log det(Rk'Rk / nt) from the triangular factor of Rk, which avoids squaring its condition number
        aic = nt * (2sum(log ∘ abs, diag(qr(Rk).R)) - p * log(nt)) + 2p * nk
        if aic < best
            best, kbest = aic, k
        end
    end
    kbest
end

"""
    r = subspace_horizon(y, u, nx)

Default horizon `r = s1 = s2` of [`subspaceid`](@ref) for output data `y` (`p × N`), input data `u` (`m × N`) and model order `nx`. The horizon is twice the lag order of a VARX model selected by AIC ([`ControlSystemIdentification.varx_aic_lag`](@ref)), which reflects the memory of the predictor, bounded below by `2nx` and above by `N ÷ (6(m + p))`, so that the data matrices have at most approximately one row per three columns. If the upper bound is smaller than `2nx`, the horizon is `nx + 1`.
"""
function subspace_horizon(y, u, nx)
    p, N = size(y)
    m = size(u, 1)
    lo = 2nx
    hi = N ÷ (6 * (m + p))
    hi < lo && return nx + 1
    k = varx_aic_lag(y, u, clamp(hi ÷ 2, 1, 50))
    clamp(2k, lo, hi)
end

"""
    subspace_residual_bootstrap(sys, data, nboot, rng; kwargs...)

Residual bootstrap of [`subspaceid`](@ref). The innovations of the estimated model `sys` on `data` are centered and resampled with replacement, new outputs are simulated with the innovation model `sys`, the input of `data` and the estimated initial state, and the model is estimated again from each simulated data set with the keyword arguments `kwargs`. The estimates are returned as an [`N4SIDStateSpace`](@ref) whose matrices have `MonteCarloMeasurements.Particles` entries, one particle per estimate.
"""
function subspace_residual_bootstrap(sys, data, nboot, rng; kwargs...)
    all(abs(λ) < 1 for λ in poles(sys)) || throw(ArgumentError("The residual bootstrap simulates the estimated model and requires all of its poles to be strictly inside the unit circle."))
    (; A, B, C, D, K, Ts) = sys
    nx, p = sys.nx, sys.ny
    kwargs[:r] < nx && throw(ArgumentError("The bootstrap estimates use the horizon r = $(kwargs[:r]) of the estimated model, which is smaller than its state dimension nx = $nx. Supply a larger horizon r or an integer nx."))
    u = time2(input(data))
    y = time2(output(data))
    predictor = ss(A - K*C, [B - K*D K], -C, [-D I(p)], Ts)
    e = lsim(predictor, [u; y]; x0 = sys.x).y
    e .-= mean(e, dims = 2)
    simulator = ss(A, [B K], C, [D I(p)], Ts)
    t = size(y, 2)
    estimates = map(1:nboot) do _
        es = e[:, rand(rng, 1:t, t)]
        ys = lsim(simulator, [u; es]; x0 = sys.x).y
        est = subspaceid(iddata(ys, u, Ts), nx; kwargs...)
        (; est.A, est.B, est.C, est.D, Q = Matrix(est.Q), R = Matrix(est.R), S = Matrix(est.S), est.K, P = Matrix(est.P), est.x) # the remaining fields, e.g. the SVD of the data matrix, are not retained
    end
    particles(f) = (Ms = [f(e) for e in estimates]; map(i -> Particles([M[i] for M in Ms]), CartesianIndices(Ms[1])))
    N4SIDStateSpace(
        ss(particles(e -> e.A), particles(e -> e.B), particles(e -> e.C), particles(e -> e.D), Ts),
        particles(e -> e.Q), particles(e -> e.R), particles(e -> e.S),
        particles(e -> e.K), particles(e -> e.P), particles(e -> e.x), sys.s, sys.fve,
    )
end

"""
    model, x0 = subspaceid(frd::FRD, Ts, args...; estimate_x0 = false, bilinear_transform = false, kwargs...)

If a frequency-reponse data object is supplied
- The FRD will be automatically converted to an [`InputOutputFreqData`](@ref)
- `estimate_x0` is by default set to 0.
- `bilinear_transform` transform the frequency vector to discrete time, see note below.

Note: if the frequency-response data comes from a frequency-response analysis, a bilinear transform of the data is required before estimation. This transform will be applied if `bilinear_transform = true`.
"""
function subspaceid(frd::FRD, Ts::Real, args...; estimate_x0 = false, weights = nothing, bilinear_transform = false, kwargs...)
    if weights !== nothing && ndims(frd.r) > 1
        nu = size(frd.r, 2)
        weights = repeat(weights, nu)
    end
    data = bilinear_transform ? ifreqresp(frd, Ts) : ifreqresp(frd)
    subspaceid(data, Ts, args...; weights, estimate_x0, kwargs...)
end

"""
    model, x0 = subspaceid(data::InputOutputFreqData,
        Ts = data.Ts,
        nx = :auto;
        cont = false,
        verbose = false,
        r = nx === :auto ? min(length(data) ÷ 20, 20) : 2nx, # Internal model order
        zeroD = false,
        estimate_x0 = true,
        stable = true, 
        svd = svd!,
        Aestimator = \\,
        Bestimator = \\,
        weights = nothing
    )

Estimate a state-space model using subspace-based identification in the frequency domain.

If results are poor, try modifying `r`, in particular if the amount of data is low.

See the [docs](https://baggepinnen.github.io/ControlSystemIdentification.jl/dev/freq/#Statespace) for an example.

# Arguments:
- `data`: A frequency-domain identification data object.
- `Ts`: Sample time at which the data was collected
- `nx`: Desired model order, an interer or `:auto`.
- `cont`: Return a continuous-time model? A bilinear transformation is used to convert the estimated discrete-time model, see function `d2c`.
- `verbose`: Print stuff?
- `r`: Internal model order, must be ≥ `nx`.
- `zeroD`: Force the `D` matrix to be zero.
- `estimate_x0`: Esimation of extra parameters to account for initial conditions. This may be required if the data comes from the fft of time-domain data, but may not be required if the data is collected using frequency-response analysis with exactly periodic input and proper handling of transients.
- `stable`: For the model to be stable (uses [`schur_stab`](@ref)).
- `svd`: The `svd` function to use.
- `Aestimator`: The estimator of the `A` matrix (and initial `C`-matrix).
- `Bestimator`: The estimator of B/D and C/D matrices.
- `weights`: An optional vector of frequency weights of the same length as the number of frequencies in `data.
"""
function subspaceid(
    data::InputOutputFreqData,
    Ts::Real = data.Ts,
    nx::Union{Int, Symbol} = :auto;
    cont = false,
    verbose = false,
    r = nx === :auto ? min(length(data) ÷ 20, 20) : 2nx, # the maximal prediction horizon used
    zeroD = false,
    estimate_x0 = true,
    stable = true, 
    svd::F1 = svd!,
    Aestimator::F2 = \,
    Bestimator::F3 = \,
    weights = nothing,
) where {F1,F2,F3}

    verbose && @info "Estimating with r = $r and stability constraint = $stable"
    w = data.w
    Ts ≤ 2π/maximum(w) || error("Highest frequency ($(maximum(w))) is larger that the Nyquist frequency for sample time Ts = $Ts")
    nx !== :auto && r < nx && throw(ArgumentError("r must be at least nx"))
    y, u = time2(output(data)), time2(input(data))

    ny, nw = size(y)
    
    λ = cis.(w)

    if weights !== nothing
        W = Diagonal(weights)
        y = y*W
        u = u*W
        # λ = W*λ # Verified to not be needed
    end

    ue = estimate_x0 ? [u; transpose(λ)] : u
    nu = size(ue, 1)
    U = zeroD ? similar(u, (r-1)nu, nw) : similar(u, r*nu, nw)
    Y = similar(y, r*ny, nw)

    @views for i in 1:nw
        U[1:nu, i] = ue[:, i]
        Y[1:ny, i] = y[:, i]
        λi = λ[i]

        for j in 2:r
            Y[((j-1)ny + 1:j*ny), i] = λi*y[:, i]
            if !zeroD || j < r
                U[((j-1)nu + 1):j*nu, i] = λi*ue[:, i]
            end
            λi *= λ[i]
        end
    end

    AA = [real(U) imag(U); real(Y) imag(Y)]
    L = lq!(AA).L
    if zeroD
        L22 = L[((r-1)nu + 1):end, ((r-1)nu + 1):end]
    else
        L22 = L[(r*nu + 1):end, (r*nu + 1):end]
    end
    
    S = svd(L22)
    if nx === :auto
        nx = sum(S.S .> sqrt(S.S[1] * S.S[end]))
        verbose && @info "Choosing order $nx"
    end

    # Observability matrix given by U, C is the first block-row
    Or = S.U 
    nx <= size(Or, 2) || throw(ArgumentError("nx too large for the amount of data available"))
    C = Or[1:ny, 1:nx]
    A = Aestimator(Or[1:(r-1)ny, 1:nx], Or[ny+1:ny*r, 1:nx])
    if stable && !all(e->abs(e)<=1, eigvals(A))
        verbose && @info "A matrix unstable, stabilizing by Schur projection"
        A = schur_stab(A)
    end

    B,D,x0 = find_BDf(A, C, u, y, λ, zeroD, Bestimator, estimate_x0)
    C,D = find_CDf(A, B, u, y, λ, x0, zeroD, Bestimator, estimate_x0)
    B,D,x0 = find_BDf(A, C, u, y, λ, zeroD, Bestimator, estimate_x0)
    C,D = find_CDf(A, B, u, y, λ, x0, zeroD, Bestimator, estimate_x0)
    sysd = ss(A,B,C,D, Ts)
    sys = cont ? d2c(sysd, :tustin) : sysd
    sys, x0
end


function find_PK(L1,L2,Or,n,p,m,r,s1,s2,A,C,N)
    X1 = L2[p+1:r*p, 1:m*(s2+r)+p*s1+p]
    X2 = [L2[1:r*p,1:m*(s2+r)+p*s1] zeros(r*p,p)]
    vl = [Or[1:(r-1)*p, 1:n]\X1; L2[1:p, 1:m*(s2+r)+p*s1+p]]
    hl = [Or[:,1:n]\X2 ; [L1 zeros(m*r,(m*s2+p*s1)+p)]]
    
    K0 = vl*pinv(hl)
    W = (vl - K0*hl)*(vl-K0*hl)'
    W ./= N # the residual cross product sums over the N columns of the data matrices
    
    Q = W[1:n,1:n] |> Hermitian
    S = W[1:n,n+1:n+p]
    R = W[n+1:n+p,n+1:n+p] |> Hermitian
    
    local P, K
    try
        a = 1/sqrt(mean(abs, Q)*mean(abs, R)) # scaling for better numerics in ared
        P, _, Kt, _ = ControlSystemIdentification.MatrixEquations.ared(copy(A'), copy(C'), a*R, a*Q, a*S)
        P = P ./ a # the Riccati solution scales with the covariances, the gain does not
        K = Kt' |> copy
    catch e
        @error "Failed to estimate kalman gain, got error" e
        P = I(n)
        K = zeros(n, p)
    end
    P, K, Q, R, S
end

function reflectd(x)
    a = abs(x)
    a < 1 && return oftype(cis(angle(x)),x)
    1/a * cis(angle(x))
end

function reflectd(A::AbstractMatrix)
    D,V = eigen(A)
    D = reflectd.(D)
    A2 = V*Diagonal(D)/V
    if eltype(A) <: Real
        return real(A2)
    end
    A2
end

"""
    schur_stab(A::AbstractMatrix{T}, ϵ = 0.01)

Stabilize the eigenvalues of discrete-time matrix `A` by transforming `A` to complex
Schur form and projecting unstable eigenvalues 1-ϵ < λ ≤ 2 into the unit disc.
Eigenvalues > 2 are set to 0.
"""
function schur_stab(A::AbstractMatrix{T}, ϵ=0.01) where T
    S = schur(complex.(A))
    for i in diagind(A)
        λ = S.T[i]
        aλ = abs(λ)
        if 1 < aλ ≤ 2
            λ = λ*(2/aλ - 1)
        elseif aλ > 2
            λ = complex(0.0, 0.0)
        elseif 1-ϵ < aλ ≤ 1
            λ = (1-ϵ)*cis(angle(λ))
        end
        S.T[i] = λ
    end
    A2 = S.Z*S.T*S.Z'
    T <: Real ? real(A2) : A2
end

# plotly(show=false)
# ## ==========================================================

# h = 0.05
# w = 2pi .* exp10.(LinRange(-2, log10(1/2h), 500))
# u = randn(1, 2000)
# # sys = ss([0.9], [1], [1], 0, h)
# # sys = ss([0.98 0.1; 0 0.89], [0,1], [1 0], 1, h)
# # sys = c2d(ss(tf(1^2, [1, 2*1*0.1, 1^2])), h)
# sys = ssrand(2,1,5, Ts=h)
# y, t, x = lsim(sys, u)
# yn = y .+ 1 .* randn.()


# d = iddata(yn,u,h)
# p = sys.ny
# m = sys.nu
# nx = sys.nx


# r = 30 # the maximal prediction horizon used
# s1 = 10 # number of past outputs
# s2 = 10
# s = s1*p + s2*m


# # res = subspaceid(d, nx; W=:MOESP, r, s1, s2)
# # res = subspaceid(d, nx; W=:N4SID, r, s1, s2)
# # res = subspaceid(d, nx; W=:CVA, r, s1, s2)
# # res = subspaceid(d, nx; W=:IVM, r, s1, s2)
# # fb = bodeplot([sys, res.sys, res.sys2], w, ticks=:default, legend=false, lab="", hz=true)
# # fy = plot([y' d.y'], layout=p)
# # plot!([zeros(max(s1,s2)); res.Yh[1,:]])
# # plot(fb,fy, size=(1900, 800))

# #
# # @error "Initial state not estimated. This is probably why estimation is a bit off for real data but not for synthetic that starts at x0=0"
# bodeplot(sys, w, lab="True", plotphase=false, size=(1800, 800))
# alg = :MOESP
# for alg in [:MOESP, :N4SID, :IVM, :CVA]
#     sysh = subspaceid(d, nx; r, s1, s2, zeroD=false, verbose=true, W=alg)# , Wf = Highpass(18, fs=datav.fs) )
#     bodeplot!(sysh.sys, w, lab="$alg sys1", plotphase=false)
#     # bodeplot!([sysh.sys, sysh.sys2], w, lab=["$alg sys1" "$alg sys2"], plotphase=false)
# end
# display(current())
# ##
if !isdefined(ControlSystemsBase, :find_similarity_transform)
    """
        find_similarity_transform(sys1, sys2, method = :obsv)

    Find T such that `ControlSystemsBase.similarity_transform(sys1, T) == sys2`

    Ref: Minimal state-space realization in linear system theory: an overview, B. De Schutter

    If `method == :obsv`, the observability matrices of `sys1` and `sys2` are used to find `T`, whereas `method == :ctrb` uses the controllability matrices.

    ```jldoctest
    julia> T = randn(3,3);

    julia> sys1 = ssrand(1,1,3);

    julia> sys2 = ControlSystemsBase.similarity_transform(sys1, T);

    julia> T2 = find_similarity_transform(sys1, sys2);

    julia> T2 ≈ T
    true
    ```
    """
    function find_similarity_transform(sys1, sys2, method = :obsv)
        if method === :obsv
            O1 = obsv(sys1)
            O2 = obsv(sys2)
            return O1\O2
        elseif method === :ctrb
            C1 = ctrb(sys1)
            C2 = ctrb(sys2)
            return C1/C2
        else
            error("Unknown method $method")
        end
    end
end
function evalfr2(sys::AbstractStateSpace, w_vec::AbstractVector{Complex{W}}, u) where W
    ny, nu = size(sys)
    T = promote_type(Complex{real(eltype(sys.A))}, Complex{W})
    F = hessenberg(sys.A)
    Q = Matrix(F.Q)
    A = F.H
    C = sys.C*Q
    B = Q\sys.B 
    D = sys.D
    te = sys.timeevol
    R = Array{T, 2}(undef, ny, length(w_vec))
    Bi = B*u[:, 1]
    Bc = similar(Bi, T) # for storage
    for i in eachindex(w_vec)
        @views mul!(Bi, B, u[:, i])
        Ri = @views R[:,i]
        Ri .= 0
        isinf(w_vec[i]) && continue
        copyto!(Bc,Bi) # initialize storage to Bi
        w = -w_vec[i] # This differs from standard freqresp, hence the name evalfr2
        ldiv!(A, Bc, shift = w) # B += (A - w*I)\B # solve (A-wI)X = B, storing result in B
        mul!(Ri, C, Bc, -1, 1) # use of 5-arg mul to subtract from D already in Ri. - rather than + since (A - w*I) instead of (w*I - A)
    end
    R
end

function evalfr2(sys::AbstractStateSpace, w_vec::AbstractVector{Complex{W}}) where W <: Real
    ny, nu = size(sys)
    T = promote_type(Complex{real(eltype(sys.A))}, Complex{W})
    F = hessenberg(sys.A)
    Q = Matrix(F.Q)
    A = F.H
    C = sys.C*Q
    B = Q\sys.B 
    D = sys.D
    te = sys.timeevol
    R = Array{T, 3}(undef, ny, nu, length(w_vec))
    Bc = similar(B, T) # for storage
    for i in eachindex(w_vec)
        Ri = @views R[:,:,i]
        copyto!(Ri,D) # start with the D-matrix
        isinf(w_vec[i]) && continue
        copyto!(Bc,B) # initialize storage to B
        w = -w_vec[i] # This differs from standard freqresp, hence the name evalfr2
        ldiv!(A, Bc, shift = w) # B += (A - w*I)\B # solve (A-wI)X = B, storing result in B
        mul!(Ri, C, Bc, -1, 1) # use of 5-arg mul to subtract from D already in Ri. - rather than + since (A - w*I) instead of (w*I - A)
    end
    R
end


"""
    U,Y,Ω = ifreqresp(F, ω, Ts=0)

Given a frequency response array `F: ny × nu × nω`, return input-output frequency data data consistent with `F` and an extended frequency vector `Ω` of matching length.
If `Ts > 0` is provided, a bilinear transform from continuous to discrete domain is performed on the frequency vector. This is required for subspace-based identification if the data is obtained by, e.g., frequency-response analysis.
"""
function ifreqresp(F, ω, Ts=0)
    if ndims(F) == 3
        ny,nu,nw = size(F)
    else
        nw = length(F)
        ny = nu = 1
    end
    U = similar(F, nu, nw*nu)
    Y = similar(F, ny, nw*nu)
    Ω = similar(ω, nw*nu)
    B = I(nu)

    for i in 1:nu
        r = (i-1)*nw+1:i*nw
        Y[:, r] = F[:, i, :]
        U[:, r] = repeat(B[:, i], 1, nw)
        Ω[r] = ω
    end

    if Ts > 0
        Ω = c2d(Ω, Ts)
    end

    return Y, U, Ω
end

ifreqresp(frd::FRD, Ts=0) = InputOutputFreqData(ifreqresp(frd.r, frd.w, Ts)...)