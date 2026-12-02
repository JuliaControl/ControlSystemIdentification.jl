
function find_BD(A,K,C,U,Y,m, zeroD=false, estimator=\, weights=nothing, keep=nothing)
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
    yv = vec(Y .- ε)
    if keep !== nothing # regression over the retained time instants only, rows are ordered with the output index fastest
        rows = repeat(keep, inner=p)
        φ = φ[rows, :]
        yv = yv[rows]
        if weights isa AbstractMatrix # covariance-type weights, retain the principal submatrix
            weights = weights[rows, rows]
        elseif weights !== nothing
            weights = weights[rows]
        end
    end
    if weights === nothing
        BD = estimator(φ, yv)
    else
        BD = estimator(φ, yv, weights)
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
        r = nx === :auto ? min(length(data) ÷ 20, 50) : nx + 10, # the maximal prediction horizon used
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
        nblocks = 10,
    )
    model, unc = subspaceid(data, nx; uncertainty = Val(:jackknife), kwargs...)

Estimate a state-space model using subspace-based identification. Several different subspace-based algorithms are available, and can be chosen using the `W` keyword. Options are `:MOESP, :CVA, :N4SID, :IVM`.

Ref: Ljung, Theory for the user.

Resistance against outliers can be improved by supplying a custom factorization algorithm and replacing the internal least-squares estimators. See the documentation for the keyword arguments `svd`, `Aestimator`, and `Bestimator` below.

The returned model is of type `N4SIDStateSpace` and contains the field `sys` with the system model, as well as covariance matrices for a Kalman filter.

# Arguments:
- `data`: Identification data [`iddata`](@ref)
- `nx`: Rank of the model (model order)
- `verbose`: Print stuff?
- `r`: Prediction horizon. The model may perform better on simulation if this is made longer, at the expense of more computation time.
- `s1`: past horizon of outputs
- `s2`: past horizon of inputs
- `W`: Weight type, choose between `:MOESP, :CVA, :N4SID, :IVM`
- `zeroD`: Force the `D` matrix to be zero.
- `stable`: Stabilize unstable system using eigenvalue reflection.
- `focus`: `:prediction` or `simulation`
- `svd`: The function to use for `svd`. For resistance against outliers, consider using `TotalLeastSquares.rpca` to preprocess the data matrix before applying `svd`, like `svd = A->svd!(rpca(A)[1])`.
- `scaleU`: Rescale the input channels to have the same energy.
- `Aestimator`: Estimator function used to estimate `A,C`. The default is `\`, i.e., least squares, but robust estimators, such as `irls, flts, rtls` from [TotalLeastSquares.jl](https://github.com/baggepinnen/TotalLeastSquares.jl/), can be used to gain resistance against outliers.
- `Bestimator`: Estimator function used to estimate `B,D`. Weighted estimation can be eachieved by passing `wls` from TotalLeastSquares.jl together with the `weights` keyword argument.
- `weights`: A vector of weights can be provided if the `Bestimator` is `wls`. 
- `uncertainty`: `Val(false)` (default) returns the model only. `Val(:jackknife)` (or `Val(true)`) additionally returns a [`SubspaceJackknife`](@ref) object containing the estimates obtained with one block of data left out at a time, see below.
- `nblocks`: The number of contiguous blocks of data used by the jackknife.

# Uncertainty
With `uncertainty = Val(:jackknife)`, the record is partitioned into `nblocks` contiguous blocks of time instants, and the model is estimated `nblocks` additional times with one block left out (delete-one-block jackknife). Leaving out a block removes the columns of the data matrices that start in the block, and the samples in the block from the regression for `B` and `D`. With `focus = :prediction`, the outputs in a left-out block still enter the predictor that forms the regressors of later samples. The model order of these estimates is the order of `model`, also when `nx = :auto`. Since a state-space realization is determined only up to a change of state basis, each estimate is transformed to the state basis of `model` using its extended observability matrix. The jackknife standard deviation of any quantity computed from the model is obtained with [`jackknife_std`](@ref), for example
```julia
model, unc = subspaceid(d, 4; uncertainty = Val(:jackknife))
w = exp10.(range(-2, log10(pi), length = 200))
σmag = jackknife_std(s -> vec(abs.(freqresp(s, w))), unc) # standard deviation of the magnitude of a SISO frequency response
σp = pole_std(model, unc) # standard deviation of the poles, ordered as poles(model)
Σθ = jackknife_cov(unc) # covariance of the model parameters
```
The variance estimate assumes that the blocks are approximately independent, which requires blocks that are long compared with the horizons `r`, `s1`, `s2` and with the time constants of the system and the noise model. The quantity of interest is assumed to depend smoothly on the data. This assumption is violated when an eigenvalue of the estimated `A` crosses the unit circle with `stable = true` (eigenvalue reflection), and when the model order is close to the number of modes that the data determines, in which case the observable subspaces of the replicates may differ (see `unc.aligned`). The jackknife variance is an approximation whose accuracy is not guaranteed; in simulation studies it was both close to and larger than the variance over noise realizations, see the documentation. The jackknife covariance of a parameter vector has rank at most `nblocks - 1`.

# Extended help
A more accurate prediciton model can sometimes be obtained using [`newpem`](@ref), which is also unbiased for closed-loop data (`subspaceid` is biased for closed-loop data, see example in the docs). The prediction-error method is iterative and generally more expensive than `subspaceid`, and uses this function (by default) to form the initial guess for the optimization.
"""
function subspaceid(
    data::InputOutputData,
    nx = :auto;
    verbose = false,
    r = nx === :auto ? min(length(data) ÷ 20, 50) : 2nx + 10, # the maximal prediction horizon used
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
    nblocks::Integer = 10,
) where {F1,F2,F3,UM}

    UM === false || UM === true || UM === :jackknife || throw(ArgumentError("Unknown uncertainty method $(repr(UM)), choose Val(false) or Val(:jackknife)"))
    nx !== :auto && r < nx && throw(ArgumentError("r must be at least nx"))
    y, u = copy(time1(output(data))), copy(time1(input(data)))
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

    if UM !== false
        blocks = jackknife_blocks(N, nblocks, r, s1, s2, size(U, 1) + size(Φ, 1) + size(Y, 1))
    end
    est = subspace_core(U, Φ, Y, nx, p, m, r, s1, s2, W, svd, Aestimator, stable, verbose)
    (; A, C, K, n) = est

    # 4. Estimate B, D, x0 by linear regression
    B,D,x0 = find_BD(A, (focus === :prediction)*K, C, transpose(u), transpose(y), m, zeroD, Bestimator, weights)
    # TODO: iterate find C/D and find B/D a couple of times

    if scaleU
        B ./= CU
        D ./= CU
    end
    sys = N4SIDStateSpace(ss(A,  B,  C,  D, data.Ts), est.Q, est.R, est.S, K, est.P, x0, est.sv, est.fve)
    UM === false && return sys

    Or = est.Or[:, 1:n]
    # The regression for B, D uses all samples 1:t, the samples before the first and after the last Hankel column start are assigned to the first and last block
    sampleblocks = [blk .+ (t0 - 1) for blk in blocks]
    sampleblocks[1] = 1:last(sampleblocks[1])
    sampleblocks[end] = first(sampleblocks[end]):t
    results = map(blocks, sampleblocks) do blk, sblk
        keepcols = trues(N)
        keepcols[blk] .= false
        e = subspace_core(U[:, keepcols], Φ[:, keepcols], Y[:, keepcols], n, p, m, r, s1, s2, W, svd, Aestimator, stable, false)
        keepsamples = trues(t)
        keepsamples[sblk] .= false
        Bb, Db, _ = find_BD(e.A, (focus === :prediction)*e.K, e.C, transpose(u), transpose(y), m, zeroD, Bestimator, weights, keepsamples)
        if scaleU
            Bb ./= CU
            Db ./= CU
        end
        Orb = e.Or[:, 1:n]
        aligned = subspace_cosine(Orb, Or) ≥ 0.5
        if aligned
            T = Orb \ Or # change of basis to the state basis of the full-data estimate
            Ti = inv(T)
            rep = PredictionStateSpace(ss(Ti*e.A*T, Ti*Bb, e.C*T, Db, data.Ts), Ti*e.K, Ti*e.Q*Ti', e.R, Ti*e.S)
        else
            rep = PredictionStateSpace(ss(e.A, Bb, e.C, Db, data.Ts), e.K, Matrix(e.Q), e.R, e.S)
        end
        rep, aligned
    end
    aligned = collect(Bool, last.(results))
    all(aligned) || @warn "The observable subspace of $(count(!, aligned)) of $(length(aligned)) jackknife replicates differs substantially from that of the full-data model. These replicates are not transformed to the state basis of the full-data model, and quantities that depend on the state basis (jackknife_cov(unc), entries of A, B, C, K) are not meaningful. A lower model order or more data may be required."
    sys, SubspaceJackknife(first.(results), sampleblocks, aligned)
end

# Smallest cosine of the principal angles between the column spaces of X and Y
function subspace_cosine(X, Y)
    n = size(X, 2)
    QX = Matrix(qr(X).Q)[:, 1:n]
    QY = Matrix(qr(Y).Q)[:, 1:n]
    minimum(svdvals(QX' * QY))
end

"""
    SubspaceJackknife

Delete-one-block jackknife estimates returned by [`subspaceid`](@ref) with `uncertainty = Val(:jackknife)`.

# Fields:
- `replicates`: One [`PredictionStateSpace`](@ref) per block, estimated with that block of data left out and expressed in the state basis of the full-data model.
- `blocks`: The sample indices left out for each replicate. They partition the record. The columns of the data matrices whose first future sample lies in a block are left out of the estimation of `A`, `C` and `K`, and the samples in the block are left out of the regression for `B` and `D`. A column with first future sample `t` contains the outputs and inputs at times `t, …, t+r-1` and the past data at times `t-max(s1,s2), …, t-1`, so samples near the boundaries of a block also enter retained columns.
- `aligned`: `aligned[k]` is `true` if replicate `k` is expressed in the state basis of the full-data model. A replicate is not transformed if the smallest cosine of the principal angles between its estimated observable subspace and that of the full-data model is below 0.5, in which case it is expressed in its own state basis.

See [`jackknife_std`](@ref), [`jackknife_cov`](@ref) and [`pole_std`](@ref).
"""
struct SubspaceJackknife{RT}
    replicates::Vector{RT}
    blocks::Vector{UnitRange{Int}}
    aligned::Vector{Bool}
end

function Base.show(io::IO, unc::SubspaceJackknife)
    print(io, "SubspaceJackknife with $(length(unc.replicates)) replicates")
end

"""
    σ = jackknife_std(f, unc::SubspaceJackknife)

Jackknife standard deviation of `f(model)`, where `f` maps a state-space model to a number or an array of numbers, for example a frequency response, a step response or a gain. `f` is applied to each replicate in `unc.replicates`, and
```math
σ^2 = \\frac{K-1}{K} \\sum_{k=1}^{K} |f_k - \\bar f|^2
```
elementwise, where ``K`` is the number of replicates and ``\\bar f`` their mean. For complex values, ``σ^2`` is the sum of the variances of the real and imaginary parts. Quantities that depend on the state basis, such as individual entries of `A`, are expressed in the state basis of the full-data model, provided that `all(unc.aligned)`. The scaling assumes blocks of equal length; the block lengths differ by at most one sample.
"""
function jackknife_std(f, unc::SubspaceJackknife)
    vals = map(f, unc.replicates)
    K = length(vals)
    μ = sum(vals) / K
    sqrt.((K - 1) / K .* sum(v -> abs2.(v .- μ), vals))
end

"""
    Σ = jackknife_cov(unc::SubspaceJackknife)
    Σ = jackknife_cov(f, unc::SubspaceJackknife)

Jackknife covariance matrix of the real vector `f(model)`. The default `f` returns the parameter vector `[vec(A); vec(B); vec(C); vec(D); vec(K)]` in the state basis of the full-data model. The rank of `Σ` is at most the number of replicates minus one.
"""
function jackknife_cov(f, unc::SubspaceJackknife)
    vals = map(f, unc.replicates)
    K = length(vals)
    μ = sum(vals) / K
    (K - 1) / K * sum(v -> (v - μ) * (v - μ)', vals)
end
function jackknife_cov(unc::SubspaceJackknife)
    all(unc.aligned) || throw(ArgumentError("Not all jackknife replicates are expressed in the state basis of the full-data model (see unc.aligned), so the parameter covariance is not defined."))
    jackknife_cov(statespace_parameters, unc)
end

statespace_parameters(sys) = [vec(sys.A); vec(sys.B); vec(sys.C); vec(sys.D); vec(sys.K)]

"""
    σ = pole_std(model, unc::SubspaceJackknife)

Jackknife standard deviation of the poles of `model`, ordered as `poles(model)`. The poles of each replicate are assigned to the poles of `model` by the assignment that minimizes the sum of the distances. For a complex pole, `σ` is the square root of the sum of the variances of the real and imaginary parts. For repeated poles, or poles whose distance is comparable to their standard deviation, the assignment is ambiguous and the result is not reliable.
"""
function pole_std(model, unc::SubspaceJackknife)
    p0 = complex.(poles(model))
    jackknife_std(s -> match_poles(complex.(poles(s)), p0), unc)
end

function match_poles(p, p0)
    assignment = min_cost_assignment(abs.(p0 .- transpose(p)))
    p[assignment]
end

"""
    assignment = min_cost_assignment(cost)

Solve the linear assignment problem for the square matrix `cost` with the Hungarian algorithm, row `i` is assigned to column `assignment[i]`.
"""
function min_cost_assignment(cost::AbstractMatrix{T}) where T
    n = size(cost, 1)
    size(cost, 2) == n || throw(ArgumentError("The cost matrix must be square"))
    u = zeros(T, n + 1)
    v = zeros(T, n + 1)
    match = zeros(Int, n + 1) # match[j] is the row assigned to column j, index n+1 is an auxiliary column
    way = zeros(Int, n + 1)
    for i in 1:n
        match[n+1] = i
        j0 = n + 1
        minv = fill(typemax(T), n + 1)
        used = falses(n + 1)
        while true
            used[j0] = true
            i0 = match[j0]
            δ = typemax(T)
            j1 = 0
            for j in 1:n
                used[j] && continue
                c = cost[i0, j] - u[i0] - v[j]
                if c < minv[j]
                    minv[j] = c
                    way[j] = j0
                end
                if minv[j] < δ
                    δ = minv[j]
                    j1 = j
                end
            end
            for j in 1:n+1
                if used[j]
                    u[match[j]] += δ
                    v[j] -= δ
                else
                    minv[j] -= δ
                end
            end
            j0 = j1
            match[j0] == 0 && break
        end
        while j0 != n + 1
            j1 = way[j0]
            match[j0] = match[j1]
            j0 = j1
        end
    end
    assignment = zeros(Int, n)
    for j in 1:n
        assignment[match[j]] = j
    end
    assignment
end

function jackknife_blocks(N, nblocks, r, s1, s2, nrows)
    nblocks ≥ 2 || throw(ArgumentError("The jackknife requires at least two blocks, got nblocks = $nblocks."))
    edges = round.(Int, range(0, N, length = nblocks + 1))
    blocks = [edges[i]+1:edges[i+1] for i in 1:nblocks]
    span = r + max(s1, s2)
    minimum(length, blocks) ≥ span || throw(ArgumentError("The $nblocks jackknife blocks contain $(minimum(length, blocks)) time instants each, fewer than the span r + max(s1, s2) = $span of one column of the data matrices. Use fewer blocks (nblocks), shorter horizons (r, s1, s2) or more data."))
    N - maximum(length, blocks) ≥ nrows || throw(ArgumentError("After leaving out one jackknife block, $(N - maximum(length, blocks)) time instants remain, fewer than the $nrows rows of the data matrices. Use more blocks (nblocks), shorter horizons (r, s1, s2) or more data."))
    blocks
end

"""
    subspace_core(U, Φ, Y, nx, p, m, r, s1, s2, W, svd, Aestimator, stable, verbose)

Estimate `A`, `C`, the extended observability matrix `Or` and the Kalman-filter quantities from the data matrices of [`subspaceid`](@ref). The columns of `U`, `Φ` and `Y` correspond to time instants, so that a subset of the columns gives the estimate from a subset of the data.
"""
function subspace_core(U, Φ, Y, nx, p, m, r, s1, s2, W, svd::F1, Aestimator::F2, stable, verbose) where {F1,F2}
    N = size(Y, 2)
    s = size(Φ, 1)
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
    if stable && !all(e->abs(e)<=1, eigvals(A))
        verbose && @info "A matrix unstable, stabilizing by reflection"
        A = reflectd(A)
    end

    P, K, Qc, Rc, Sc = find_PK(L1,L2,Or,n,p,m,r,s1,s2,A,C,N)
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

    (; A, C, K, P, Q=Qc, R=Rc, S=Sc, Or, sv, fve, n)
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
    uncertainty::Val = Val(false),
) where {F1,F2,F3}

    uncertainty === Val(false) || throw(ArgumentError("Uncertainty estimation is supported for time-domain data only."))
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