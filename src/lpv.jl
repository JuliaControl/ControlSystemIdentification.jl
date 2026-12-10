## Linear Parameter-Varying (LPV) state-space identification.
#
# The user supplies a scheduling-variable trajectory λ(t) and a basis {φ_k} in λ.
# The estimated model has matrices
#
#     A(λ) = Σ_k A_k φ_k(λ),    similarly for B(λ), C(λ), D(λ),
#
# i.e. a single shared state-space realization whose entries depend smoothly on λ.
# Estimation uses the same prediction-error scaffolding (Optim + ForwardDiff) as
# `structured_pem`, but with a hand-rolled LTV loop because the predictor is time-varying.

# ----------------------------------------------------------------------------
# Basis helpers
# ----------------------------------------------------------------------------

_normalize_basis(basis::Function, λ_probe) =
    (basis, length(basis(λ_probe)))

function _normalize_basis(basis::AbstractVector, λ_probe)
    isempty(basis) && throw(ArgumentError("basis must be non-empty"))
    fns = Tuple(basis)
    fn = let fns = fns
        λ -> [f(λ) for f in fns]
    end
    (fn, length(basis))
end

# Hand-rolled because the inner BFGS loop is differentiated through with ForwardDiff,
# and tensor-array operations (tullio/einsum/NNlib) drag in heavier dependencies.
function _contract!(out, M::AbstractArray{<:Any,3}, φ)
    out .= 0
    @inbounds @views for k in eachindex(φ)
        out .= out .+ M[:, :, k] .* φ[k]
    end
    out
end

function _contract(M::AbstractArray{T,3}, φ) where T
    out = zeros(T, size(M, 1), size(M, 2))
    _contract!(out, M, φ)
end

# ----------------------------------------------------------------------------
# LPVStateSpace
# ----------------------------------------------------------------------------

"""
    LPVStateSpace{Tθ,Tb,TK,TT,TR}

State-space model with matrices `A,B,C,D` parametrized as a basis expansion in a
scalar scheduling variable `λ`:

    A(λ) = Σ_k θ.A[:,:,k] * φ_k(λ)
    B(λ) = Σ_k θ.B[:,:,k] * φ_k(λ)
    C(λ) = Σ_k θ.C[:,:,k] * φ_k(λ)
    D(λ) = Σ_k θ.D[:,:,k] * φ_k(λ)

Fields:
- `basis::Tb`: callable `λ -> Vector` returning the `nb` basis values at `λ`
- `nb::Int`: number of basis functions
- `θ::Tθ`: `ComponentArray` with 3-D fields `A,B,C,D` (last axis is the basis dimension)
- `K::TK`: constant Kalman gain (the λ-varying case is left for future work)
- `Ts`: sample time
- `nx,nu,ny`: state, input, and output dimensions
- `R::TR`: covariance of the one-step prediction errors (innovations), or `nothing` if
  unknown. For a model estimated with `focus = :simulation`, it is the second moment of
  the simulation errors. The constructor without this argument sets `R = nothing`.

Call `sys(λ)` to obtain a frozen `StateSpace` at a particular operating point.
See also [`lpv_pem`](@ref), [`lpv_warmstart`](@ref).

!!! warning "Experimental"
    LPV identification in this package is considered experimental and may
    change in the future without respecting semantic versioning. In particular,
    the field layout of [`LPVStateSpace`](@ref), the basis API, and the
    handling of the Kalman gain are subject to revision.
"""
struct LPVStateSpace{Tθ,Tb,TK,TT,TR}
    basis::Tb
    nb::Int
    θ::Tθ
    K::TK
    Ts::TT
    nx::Int
    nu::Int
    ny::Int
    R::TR
end

LPVStateSpace(basis, nb, θ, K, Ts, nx, nu, ny) =
    LPVStateSpace(basis, nb, θ, K, Ts, nx, nu, ny, nothing)

function Base.show(io::IO, s::LPVStateSpace)
    print(io, "LPVStateSpace with nx=$(s.nx), nu=$(s.nu), ny=$(s.ny), nb=$(s.nb), Ts=$(s.Ts)")
end

function (s::LPVStateSpace)(λ)
    φ = s.basis(λ)
    A = _contract(s.θ.A, φ)
    B = _contract(s.θ.B, φ)
    C = _contract(s.θ.C, φ)
    D = _contract(s.θ.D, φ)
    ss(A, B, C, D, s.Ts)
end

ControlSystemsBase.ninputs(s::LPVStateSpace) = s.nu
ControlSystemsBase.noutputs(s::LPVStateSpace) = s.ny
ControlSystemsBase.nstates(s::LPVStateSpace) = s.nx

# ----------------------------------------------------------------------------
# LTV simulate/predict
# ----------------------------------------------------------------------------

"""
    simulate(sys::LPVStateSpace, u, λ; x0 = zeros(sys.nx))

Simulate the LPV system along the scheduling trajectory `λ`. `u` and `λ` must have
the same length along the time dimension.
"""
function simulate(sys::LPVStateSpace, u::AbstractMatrix, λ::AbstractVector; x0 = zeros(sys.nx))
    size(u, 2) == length(λ) || throw(ArgumentError("size(u, 2) must equal length(λ)"))
    T = promote_type(eltype(sys.θ), eltype(u), eltype(x0))
    N = size(u, 2)
    y = zeros(T, sys.ny, N)
    x = T.(copy(x0))
    @inbounds for t in 1:N
        φ = sys.basis(λ[t])
        At = _contract(sys.θ.A, φ)
        Bt = _contract(sys.θ.B, φ)
        Ct = _contract(sys.θ.C, φ)
        Dt = _contract(sys.θ.D, φ)
        ut = @view u[:, t]
        y[:, t] = Ct * x + Dt * ut
        x = At * x + Bt * ut
    end
    y
end

simulate(sys::LPVStateSpace, d::AbstractIdData, λ::AbstractVector; x0 = zeros(sys.nx)) =
    simulate(sys, time2(input(d)), λ; x0)

"""
    predict(sys::LPVStateSpace, d, λ; x0 = zeros(sys.nx), h = 1)

One-step-ahead prediction of the LPV system along the scheduling trajectory `λ`,
using the Kalman gain stored in `sys.K`. The innovation update reuses the
constant gain at every `t` — λ-varying `K` is not yet supported.
"""
function predict(sys::LPVStateSpace, d::AbstractIdData, λ::AbstractVector;
                 x0 = zeros(sys.nx), h::Int = 1)
    h == 1 || throw(ArgumentError("h > 1 not supported for LPVStateSpace yet"))
    length(d) == length(λ) || throw(ArgumentError("length(d) must equal length(λ)"))
    y = time2(output(d))
    u = time2(input(d))
    T = promote_type(eltype(sys.θ), eltype(y), eltype(u), eltype(x0))
    N = size(y, 2)
    yh = zeros(T, sys.ny, N)
    x = T.(copy(x0))
    @inbounds for t in 1:N
        φ = sys.basis(λ[t])
        At = _contract(sys.θ.A, φ)
        Bt = _contract(sys.θ.B, φ)
        Ct = _contract(sys.θ.C, φ)
        Dt = _contract(sys.θ.D, φ)
        ut = @view u[:, t]
        yt = @view y[:, t]
        ŷ = Ct * x + Dt * ut
        yh[:, t] = ŷ
        e = yt - ŷ
        x = At * x + Bt * ut + sys.K * e
    end
    yh
end

# ----------------------------------------------------------------------------
# Warm-start: sliding-window subspace ID + modal-form coefficient regression
# ----------------------------------------------------------------------------

"""
    lpv_warmstart(d,  λ,  nx; basis, window = nothing, stride = nothing) -> ComponentArray
    lpv_warmstart(ds, λs, nx; basis, window = nothing, stride = nothing) -> ComponentArray

Produce an initial guess `θ⁰` for [`lpv_pem`](@ref) by

1. sliding a window across the dataset and running [`subspaceid`](@ref) on each;
2. bringing every local model to a common modal form via `modal_form`;
3. regressing the entries of `A, B, C, D` against `basis(λ̄_i)` by ordinary least
   squares, where `λ̄_i` is the mean of `λ` in window `i`.

If a vector of datasets `ds` together with the corresponding vector of
scheduling trajectories `λs` is provided, the same procedure is applied to each
dataset independently and the resulting local models are pooled before the
final regression. All datasets must share the same sample time, number of
inputs, and number of outputs.

`basis` follows the same convention as in [`lpv_pem`](@ref) (a `Function` returning
a vector, or a `Vector` of functions). `window` defaults to `max(20nx, N÷10)` and
`stride` defaults to `window ÷ 4`.

The modal-form alignment is a heuristic — it works well when the dominant poles
move smoothly with `λ` and do not change order or coalesce, but can mis-align
entries when poles cross. In those cases pass a hand-crafted `p0` to `lpv_pem`
instead.

Returns a `ComponentArray` with fields `A, B, C, D`, each a 3-D array whose
trailing dimension is the basis index.

!!! warning "Experimental"
    LPV identification in this package is considered experimental and may
    change in the future without respecting semantic versioning.
"""
lpv_warmstart(d::AbstractIdData, λ::AbstractVector, nx::Int; kwargs...) =
    lpv_warmstart([d], [λ], nx; kwargs...)

function lpv_warmstart(ds::AbstractVector{<:AbstractIdData},
                       λs::AbstractVector,
                       nx::Int;
                       basis,
                       window::Union{Nothing,Int} = nothing,
                       stride::Union{Nothing,Int} = nothing)
    length(ds) == length(λs) || throw(ArgumentError("Number of datasets must equal number of λ trajectories"))
    isempty(ds) && throw(ArgumentError("Must provide at least one dataset"))
    allequal(d.Ts for d in ds) || throw(ArgumentError("All datasets must share the same sample time"))
    ny, nu = ds[1].ny, ds[1].nu
    all(d.ny == ny for d in ds) || throw(ArgumentError("All datasets must have the same number of outputs"))
    all(d.nu == nu for d in ds) || throw(ArgumentError("All datasets must have the same number of inputs"))
    basis_fn, nb = _normalize_basis(basis, first(λs[1]))

    locals = StateSpace[]
    λ_means = Float64[]
    for (d, λ) in zip(ds, λs)
        length(λ) == length(d) || throw(ArgumentError("each λ must have the same length as its dataset"))
        N = length(d)
        w = window === nothing ? max(20nx, N ÷ 10) : window
        w = min(w, N)
        st = stride === nothing ? max(1, w ÷ 4) : stride
        starts = 1:st:(N - w + 1)
        isempty(starts) && (starts = 1:1)
        for s in starts
            d_i = d[s:(s + w - 1)]
            λ_i = @view λ[s:(s + w - 1)]
            try
                sys_i = subspaceid(d_i, nx; verbose = false)
                sysm, _, _ = modal_form(sys_i.sys)
                push!(locals, sysm)
                push!(λ_means, mean(λ_i))
            catch err
                @warn "Local fit failed for window starting at $s; skipping" exception = (err, catch_backtrace())
            end
        end
    end

    M = length(locals)
    M >= 1 || error("lpv_warmstart: no window produced a successful local fit")
    if M < nb
        @warn "lpv_warmstart: fewer valid windows ($M) than basis functions ($nb); the regression is underdetermined"
    end

    Φ = zeros(M, nb)
    for i in 1:M
        Φ[i, :] = basis_fn(λ_means[i])
    end

    ComponentArray(
        A = _ols_field(Φ, locals, s -> s.A),
        B = _ols_field(Φ, locals, s -> s.B),
        C = _ols_field(Φ, locals, s -> s.C),
        D = _ols_field(Φ, locals, s -> s.D),
    )
end

function _ols_field(Φ, locals, get)
    M = length(locals)
    nb = size(Φ, 2)
    nr, nc = size(get(locals[1]))
    arr = zeros(nr, nc, nb)
    for r in 1:nr, c in 1:nc
        b = [get(locals[i])[r, c] for i in 1:M]
        arr[r, c, :] = Φ \ b
    end
    arr
end

# ----------------------------------------------------------------------------
# lpv_pem
# ----------------------------------------------------------------------------

# Runs the one-step predictor of one dataset (the simulation if `predflag` is false) and
# returns the sum of `metric` over the prediction errors e = y - ŷ, whitened as `Li * e` if
# `Li !== nothing`. The state update uses the unwhitened errors. If `E !== nothing`, the
# errors are stored in the columns of `E`.
function _lpv_dataset_predloss(p, x0_col, basis_fn, λ, y, u, metric,
                                ::Val{zeroD}, ::Val{predflag},
                                Li = nothing, E = nothing) where {zeroD, predflag}
    N = size(y, 2)
    x = copy(x0_col)
    L = zero(promote_type(eltype(p), eltype(λ)))
    nx = length(x)
    nu = size(u, 1)
    ny = size(y, 1)
    At = zeros(eltype(p), nx, nx)
    Bt = zeros(eltype(p), nx, nu)
    Ct = zeros(eltype(p), ny, nx)
    Dt = zeros(eltype(p), ny, nu)
    ŷ = zeros(eltype(p), ny)
    e = zeros(eltype(p), ny)
    ew = zeros(eltype(p), ny)
    xtmp = zeros(eltype(p), nx)
    @inbounds for t in 1:N
        φ = basis_fn(λ[t])
        _contract!(At, p.A, φ)
        _contract!(Bt, p.B, φ)
        _contract!(Ct, p.C, φ)
        ut = @view u[:, t]
        yt = @view y[:, t]
        # ŷ ← Ct*x [+ Dt*ut]
        mul!(ŷ, Ct, x)
        if !zeroD
            _contract!(Dt, p.D, φ)
            mul!(ŷ, Dt, ut, 1, 1)
        end
        e .= yt .- ŷ
        E === nothing || (E[:, t] .= e)
        if Li === nothing
            L += sum(metric, e)
        else
            mul!(ew, Li, e)
            L += sum(metric, ew)
        end
        # x ← At*x + Bt*ut [+ K*e]; bounce through xtmp to avoid mul! output/input aliasing on x.
        mul!(xtmp, At, x)
        x, xtmp = xtmp, x
        mul!(x, Bt, ut, 1, 1)
        if predflag
            mul!(x, p.K, e, 1, 1)
        end
    end
    L
end

# Single-dataset loss: x0 is a Vector (column) in the ComponentArray.
function _lpv_loss_factory(zeroD_v::Val, predflag_v::Val, basis_fn, λ, y, u, metric, regularizer, Li = nothing)
    let basis_fn = basis_fn, λ = λ, y = y, u = u, metric = metric, regularizer = regularizer, Li = Li
        function loss(p)
            L = _lpv_dataset_predloss(p, p.x0, basis_fn, λ, y, u, metric, zeroD_v, predflag_v, Li)
            L + regularizer(p)
        end
        return loss
    end
end

# Multi-dataset loss: x0 is a Matrix of shape (nx, M); column i is the initial state for dataset i.
function _lpv_multi_loss_factory(zeroD_v::Val, predflag_v::Val, basis_fn, λs, ys, us, metric, regularizer, Li = nothing)
    let basis_fn = basis_fn, λs = λs, ys = ys, us = us, metric = metric, regularizer = regularizer, Li = Li
        function loss(p)
            L = zero(eltype(p))
            @inbounds for i in eachindex(λs)
                L += _lpv_dataset_predloss(p, view(p.x0, :, i), basis_fn,
                                            λs[i], ys[i], us[i], metric,
                                            zeroD_v, predflag_v, Li)
            end
            L + regularizer(p)
        end
        return loss
    end
end

# Prediction errors y - ŷ of all datasets, concatenated along the time dimension. Each
# dataset starts from its own initial state.
function _lpv_errors(p, basis_fn, λs, ys, us, zeroD_v::Val, predflag_v::Val)
    E = zeros(eltype(p), size(ys[1], 1), sum(y -> size(y, 2), ys))
    off = 0
    for i in eachindex(λs)
        N = size(ys[i], 2)
        _lpv_dataset_predloss(p, view(p.x0, :, i), basis_fn, λs[i], ys[i], us[i], abs2,
                              zeroD_v, predflag_v, nothing, view(E, :, off+1:off+N))
        off += N
    end
    E
end

# Directions in the parameter space of `lpv_pem` along which an infinitesimal constant
# similarity transformation T = I + εX of the state leaves the prediction errors unchanged,
# one column per entry of the generator X.
function _lpv_similarity_directions(p, nx)
    reduce(hcat, map(1:nx^2) do j
        X = zeros(eltype(p), nx, nx)
        X[j] = 1
        z = zero(p)
        for k in axes(p.A, 3)
            z.A[:, :, k] .= X * p.A[:, :, k] .- p.A[:, :, k] * X
            z.B[:, :, k] .= X * p.B[:, :, k]
            z.C[:, :, k] .= -p.C[:, :, k] * X
        end
        z.K .= X * p.K
        z.x0 .= X * p.x0
        collect(z)
    end)
end

"""
    sys, x0, res = lpv_pem( d,  λ,  nx; basis, ...)
    sys, x0, res = lpv_pem(ds, λs, nx; basis, ...)
    sys, x0, res, sysp = lpv_pem(d, λ, nx; basis, uncertainty = Val(true), ...)

Linear Parameter-Varying (LPV) state-space identification using PEM.

The model has matrices that vary as a basis expansion in a measured scalar
scheduling variable `λ(t)`:

    A(λ) = Σ_k A_k φ_k(λ),     ...,     D(λ) = Σ_k D_k φ_k(λ).

A constant Kalman gain `K` is also estimated (when `focus = :prediction`).
Estimation minimizes one-step prediction error over the full dataset; the
predictor is time-varying along `λ(t)`.

If a vector of datasets `ds` and a corresponding vector of scheduling
trajectories `λs` is passed, the same parameters `θ` and `K` are fit to all
datasets jointly. Each dataset gets its own initial state, returned as a
matrix `x0::Matrix{Float64}` of shape `(nx, length(ds))`. All datasets must
share sample time, number of inputs, and number of outputs.

# Arguments
- `d`, `ds`: [`iddata`](@ref) (or a vector thereof).
- `λ::AbstractVector`, `λs`: scheduling trajectory (or a vector of them);
  each must satisfy `length(λ) == length(d)`.
- `nx`: model order.

# Keyword arguments
- `basis`: either a `Vector` of functions `λ -> ::Real` or a single `Function`
  `λ -> ::AbstractVector`. The number of basis functions is inferred.
- `focus`: `:prediction` (default) or `:simulation`. In `:simulation` mode `K` is
  forced to zero and the parameter `K` is dropped.
- `zeroD`: if `true`, the `D(λ)` term is omitted entirely.
- `p0`: optional initial guess as a `ComponentArray` with fields `A,B,C[,D]` of
  shape `(nx,nx,nb),(nx,nu,nb),(ny,nx,nb),(ny,nu,nb)`. If `nothing`, a warm
  start is computed via [`lpv_warmstart`](@ref).
- `K0`: optional initial Kalman gain `(nx,ny)`.
- `x0`: optional initial state. For the multi-dataset method, this is a
  matrix of shape `(nx, length(ds))` with one column per experiment.
- `metric`: the function applied to each element of the prediction errors, summed
  over time and outputs. Default `abs2`.
- `regularizer`: a function of the parameter vector that is added to the criterion.
- `weighting`: `:identity` (default) minimizes the unweighted sum of squared
  prediction errors. `:ml` computes the Gaussian maximum-likelihood estimate with
  unknown innovation covariance, see "Maximum-likelihood weighting" below.
- `max_reweights`, `reweight_rtol`: the maximum number of refits with
  `weighting = :ml` and the tolerance of their termination criterion, as in
  [`newpem`](@ref).
- `uncertainty`: `Val(true)` additionally returns a model `sysp` whose coefficients
  hold samples from the asymptotic distribution of the estimate, see "Uncertainty"
  below.
- `nparticles`: the number of samples when `uncertainty = Val(true)`.
- `rng`: the random number generator used to draw the samples.
- The remaining keyword arguments are forwarded to `Optim.Options` and follow
  the same conventions as [`structured_pem`](@ref) and [`newpem`](@ref).

# Returns
A named tuple `(; sys, x0, res)` where `sys::LPVStateSpace`, `x0` is the
optimized initial state (a `Vector` for the single-dataset method, a `Matrix`
for the multi-dataset method), and `res` is the `Optim` result of the last fit.
`sys.R` is the sample covariance ``\\frac{1}{N}\\sum_t ε_t ε_t^T`` of the one-step
prediction errors over all datasets, where ``N`` is the total number of samples and
each dataset starts from its estimated initial state; with `focus = :simulation`,
it is the second moment of the simulation errors. With `uncertainty = Val(true)`,
the named tuple has the additional field `sysp`.

# Maximum-likelihood weighting
With multiple outputs, the default criterion ``\\sum_t ε_t^T ε_t`` weights all
outputs equally, which is not efficient if the noise levels of the outputs differ
or the noise is correlated between outputs. With `weighting = :ml`, `lpv_pem`
computes a stationary point (not necessarily a minimum) of ``\\log\\det \\hat Λ(θ)``, where ``\\hat Λ(θ)`` is the sample
covariance of the prediction errors pooled over all datasets, i.e., the negative
log-likelihood of Gaussian innovations with a covariance that is common to all
datasets, after minimization over the covariance. As in [`newpem`](@ref), the
minimizer is computed by iterative reweighting: after the unweighted fit, the model
is refitted repeatedly, starting from the previous estimate, with the prediction
errors whitened by the sample covariance of the previous fit. The state update of
the predictor uses the unwhitened prediction errors, and the whitening requires a
positive-definite sample covariance of the prediction errors. Without a regularizer, the
estimate is invariant to invertible linear transformations of the outputs (apart
from the initial guess and the numerical optimization), and for a single output it
coincides with the unweighted estimate. `weighting = :ml` requires
`focus = :prediction` and `metric = abs2`. A `regularizer` is added to the whitened
criterion of each refit. A fixed point of the reweighting is then a stationary point of
`N logdet(R(p)) + regularizer(p)`, where `N` is the total number of samples and `R(p)`
the sample covariance of the prediction errors, i.e., a penalized maximum-likelihood
(maximum a posteriori) estimate with prior density proportional to
`exp(-regularizer(p)/2)`. The regularizer is thus weighed against `N logdet(R(p))`
rather than against the unweighted sum of squared prediction errors. The refits are
counted against neither `iterations` nor `time_limit`, which apply to each fit
separately.

# Uncertainty
With `uncertainty = Val(true)`, `sysp` is an `LPVStateSpace` whose coefficient
arrays `sysp.θ` and gain `sysp.K` have `MonteCarloMeasurements.Particles` entries
drawn from the asymptotic normal distribution of the prediction-error estimate,
and `sysp.R = sys.R`. All coefficients and `K` of one particle belong to the same
draw, so `sysp(λ)` is a frozen model with uncertain matrices, and
`simulate(sysp, u, λ)` and `predict(sysp, d, λ)` propagate the parameter
uncertainty along a scheduling trajectory (for the given initial state and inputs).
The covariance is the sandwich ``H^{-1} G H^{-1}`` with
``H = \\sum_t ψ_t W ψ_t^T`` and ``G = \\sum_t ψ_t W Λ W ψ_t^T``, summed over all
datasets, where ``ψ_t^T`` is the Jacobian of the one-step prediction errors with
respect to the parameters, computed with ForwardDiff, ``Λ`` is the sample
covariance of the prediction errors, and ``W`` is the identity, or the inverse of
the covariance used by the last refit if `weighting = :ml`; at convergence of the
reweighting, the covariance is the inverse information matrix
``(\\sum_t ψ_t Λ^{-1} ψ_t^T)^{-1}``, see [`newpem`](@ref).

The parametrization is not identifiable: a constant similarity transformation
``T`` of the state, ``A_k → T A_k T^{-1}``, ``B_k → T B_k``, ``C_k → C_k T^{-1}``,
``K → T K``, ``x_{0,i} → T x_{0,i}``, leaves the prediction errors unchanged, and
``H`` is singular along these ``n_x^2`` directions. ``H`` and ``G`` are restricted to
the orthogonal complement of the components of these directions that do not belong to
the initial states, with the initial states treated as nuisance parameters that are
retained in the inversion but not sampled; see
`ControlSystemIdentification.pem_parameter_covariance`. Since every particle is a
perturbation of the same parameter vector, the particles share the state basis of
`sys`. An error is thrown if the restricted ``H`` is numerically singular, i.e., if
the parameters are not locally identifiable from the data. This occurs, for
example, if the basis functions are linearly dependent along the measured
scheduling trajectories, for example if `λ` is constant.

The distribution is asymptotic in the number of samples of each dataset and
assumes that the scheduling trajectories and the inputs are persistently exciting,
i.e., that the information about every parameter, after the removal of the
similarity directions and the initial states, grows proportionally to the number of
samples (which does not hold if, e.g., `λ` varies only during an initial segment of
the data), and the model structure contains the system that generated the data, in
particular that the optimal one-step predictor has the constant gain `K`, that the
innovations are white with a covariance that depends neither on past data nor on
`λ`, that the predictor ``x_{t+1} = (A(λ_t) - K C(λ_t)) x_t + …`` is exponentially
stable along the scheduling trajectories (stability of the frozen models
``A(λ) - K C(λ)`` is not sufficient), and that the optimizer has converged to a
minimum of the criterion. If the noise level depends on `λ`, or if the true
predictor gain varies with `λ`, the computed covariance is not reliable. The whiteness of the residuals
`d.y .- predict(sys, d, λ; x0)` can be examined with their autocorrelation function.

If `λ` varies slowly, a state transformation that varies with `λ`, ``T(λ) = I + λ X``
for an affine basis, changes the prediction errors only slightly, and the parameters
are poorly determined along the corresponding directions. The particles then extend
far along these directions, where quantities computed from the model, such as the
frequency response of a frozen model `sysp(λ)`, depend nonlinearly on the parameters,
and the spread of such a quantity over the particles can exceed the spread of the
estimate. In Monte Carlo experiments with a second-order system with two outputs,
2000 samples and ``λ_t = 0.5 \\sin(0.01 t)``, the standard deviation of the
magnitude of the frozen frequency responses computed from the particles was 1.0–3.6
times the standard deviation over noise realizations with `weighting = :identity`,
and 0.9–1.4 times with `weighting = :ml`, which determines these directions better.
With ``λ_t = 0.5 \\sin(0.1 t)``, the ratio was 0.8–1.05 for both weightings.

`uncertainty = Val(true)` requires `focus = :prediction` and `metric = abs2`. A
`regularizer` is not accounted for. Computations with `Particles` that compare
numbers, such as `freqresp` and `bode`, require
`MonteCarloMeasurements.@unsafe`, see the "Uncertainty" section of
[`newpem`](@ref).

# Example
```julia
A0 = [0.9 0.1; 0 0.8]; A1 = [0.0 0.0; 0.05 0.0]
B0 = [0.1; 0.2;;];     B1 = [0.0; 0.05;;]
C  = [1.0 0.0]; Ts = 0.05
T  = 2000
λ  = sin.(0.01 .* (1:T))
u  = randn(1, T)
A(λ) = A0 .+ λ .* A1
B(λ) = B0 .+ λ .* B1

x = zeros(2); y = zeros(1, T)
for t in 1:T
    y[:, t] = C * x
    x = A(λ[t]) * x + B(λ[t]) * u[:, t]
end
y .+= 0.01 .* randn(size(y))
d = iddata(y, u, Ts)

basis = [_ -> 1.0, λ -> λ]
sys, x0h, res = lpv_pem(d, λ, 2; basis)
```

See also [`lpv_warmstart`](@ref), [`structured_pem`](@ref), [`newpem`](@ref).

!!! warning "Experimental"
    LPV identification in this package is considered experimental and may
    change in the future without respecting semantic versioning. The basis
    API, the handling of the Kalman gain `K`, and the return type
    [`LPVStateSpace`](@ref) in particular are subject to revision; the
    `h > 1` prediction horizon, multi-dimensional scheduling variables, and
    λ-varying `K` are also not yet supported.
"""
function lpv_pem(d::AbstractIdData, λ::AbstractVector, nx::Int;
                 x0 = nothing, kwargs...)
    x0_mat = x0 === nothing ? nothing : reshape(collect(x0), :, 1)
    out = lpv_pem([d], [λ], nx; x0 = x0_mat, kwargs...)
    merge(out, (; x0 = vec(out.x0)))
end

function lpv_pem(ds::AbstractVector{<:AbstractIdData},
                 λs::AbstractVector,
                 nx::Int;
                 basis,
                 focus::Symbol = :prediction,
                 zeroD::Bool = false,
                 p0 = nothing,
                 K0 = nothing,
                 x0 = nothing,
                 h::Int = 1,
                 metric::F = abs2,
                 regularizer::RE = p -> 0,
                 optimizer = BFGS(linesearch = LineSearches.BackTracking()),
                 store_trace = true,
                 show_trace = true,
                 show_every = 50,
                 iterations = 10000,
                 allow_f_increases = false,
                 time_limit = 100,
                 x_tol = 0,
                 x_abstol = x_tol,
                 f_abstol = 1e-16,
                 g_tol = 1e-12,
                 f_calls_limit = 0,
                 g_calls_limit = 0,
                 weighting::Symbol = :identity,
                 max_reweights::Integer = 10,
                 reweight_rtol = 1e-6,
                 uncertainty::Val{UM} = Val(false),
                 nparticles::Integer = 200,
                 rng = Random.default_rng(),
                 ) where {F,RE,UM}
    h == 1 || throw(ArgumentError("h > 1 not supported for lpv_pem yet"))
    focus ∈ (:prediction, :simulation) || throw(ArgumentError("focus must be :prediction or :simulation"))
    UM isa Bool || throw(ArgumentError("uncertainty must be Val(true) or Val(false), got Val($(repr(UM)))"))
    weighting in (:identity, :ml) || throw(ArgumentError("weighting must be :identity or :ml, got $(repr(weighting))"))
    ml = weighting === :ml
    if ml
        focus === :prediction || throw(ArgumentError("weighting = :ml requires focus = :prediction"))
        metric === abs2 || throw(ArgumentError("weighting = :ml requires the quadratic criterion metric = abs2"))
    end
    if UM
        focus === :prediction || throw(ArgumentError("uncertainty = Val(true) requires focus = :prediction"))
        metric === abs2 || throw(ArgumentError("uncertainty = Val(true) requires the quadratic criterion metric = abs2"))
        nparticles >= 1 || throw(ArgumentError("nparticles must be positive, got nparticles = $nparticles"))
    end
    length(ds) == length(λs) || throw(ArgumentError("Number of datasets must equal number of λ trajectories"))
    isempty(ds) && throw(ArgumentError("Must provide at least one dataset"))
    allequal(d.Ts for d in ds) || throw(ArgumentError("All datasets must share the same sample time"))
    ny, nu = ds[1].ny, ds[1].nu
    all(d.ny == ny for d in ds) || throw(ArgumentError("All datasets must have the same number of outputs"))
    all(d.nu == nu for d in ds) || throw(ArgumentError("All datasets must have the same number of inputs"))
    for i in 1:length(ds)
        length(λs[i]) == length(ds[i]) || throw(ArgumentError("length(λs[$i]) must equal length(ds[$i])"))
    end

    M = length(ds)
    Ts = ds[1].Ts
    basis_fn, nb = _normalize_basis(basis, first(λs[1]))

    if p0 === nothing
        show_trace && @info "lpv_pem: computing warm-start with sliding-window subspaceid"
        p0 = lpv_warmstart(ds, λs, nx; basis = basis_fn)
    end

    K0_ = K0 === nothing ?
        (focus === :prediction ? 1e-6 .* randn(nx, ny) : zeros(nx, ny)) :
        copy(K0)
    size(K0_) == (nx, ny) || throw(DimensionMismatch("K0 must have size ($nx, $ny)"))

    x0_mat = if x0 === nothing
        m = zeros(nx, M)
        for (i, (d, λ)) in enumerate(zip(ds, λs))
            sys_mean = let
                φ = basis_fn(mean(λ))
                A_mean = _contract(p0.A, φ)
                B_mean = _contract(p0.B, φ)
                C_mean = _contract(p0.C, φ)
                D_mean = zeroD || !hasproperty(p0, :D) ? zeros(ny, nu) : _contract(p0.D, φ)
                ss(A_mean, B_mean, C_mean, D_mean, Ts)
            end
            m[:, i] = try
                estimate_x0(sys_mean, d, min(length(d), 10nx))
            catch
                zeros(nx)
            end
        end
        m
    else
        size(x0) == (nx, M) || throw(DimensionMismatch("x0 must have size ($nx, $M)"))
        collect(x0)
    end

    if zeroD
        p_init = ComponentArray(
            A = collect(p0.A),
            B = collect(p0.B),
            C = collect(p0.C),
            K = K0_,
            x0 = x0_mat,
        )
    else
        D0 = hasproperty(p0, :D) ? collect(p0.D) : zeros(ny, nu, nb)
        p_init = ComponentArray(
            A = collect(p0.A),
            B = collect(p0.B),
            C = collect(p0.C),
            D = D0,
            K = K0_,
            x0 = x0_mat,
        )
    end

    ys = [time2(output(d)) for d in ds]
    us = [time2(input(d)) for d in ds]

    zeroD_v = Val(zeroD)
    pred_v = Val(focus === :prediction)
    options = Optim.Options(;
        store_trace, show_trace, show_every, iterations, allow_f_increases,
        time_limit, x_abstol, f_abstol, g_tol, f_calls_limit, g_calls_limit)
    # Li is the inverse of the lower Cholesky factor of the error covariance used for whitening, or nothing.
    fit(p, Li) = Optim.optimize(
        _lpv_multi_loss_factory(zeroD_v, pred_v, basis_fn, λs, ys, us, metric, regularizer, Li),
        p, optimizer, options; autodiff = AutoForwardDiff())
    errors(p) = _lpv_errors(p, basis_fn, λs, ys, us, zeroD_v, pred_v)

    res = fit(p_init, nothing)
    p_opt = res.minimizer
    Lw = nothing
    if ml
        p_opt, res, Lw = ml_reweight((p, Lw) -> fit(p, Matrix(inv(Lw))), errors, p_opt, res, max_reweights, reweight_rtol)
    end

    θ_opt = if zeroD
        ComponentArray(
            A = collect(p_opt.A),
            B = collect(p_opt.B),
            C = collect(p_opt.C),
            D = zeros(ny, nu, nb),
        )
    else
        ComponentArray(
            A = collect(p_opt.A),
            B = collect(p_opt.B),
            C = collect(p_opt.C),
            D = collect(p_opt.D),
        )
    end

    R = innovation_covariance(errors(p_opt))
    K_opt = focus === :prediction ? collect(p_opt.K) : zeros(nx, ny)
    sys = LPVStateSpace(basis_fn, nb, θ_opt, K_opt, Ts, nx, nu, ny, R)
    UM || return (; sys, x0 = collect(p_opt.x0), res)

    Optim.converged(res) || @warn("The optimizer did not report convergence, the parameter covariance is evaluated at the final iterate.")
    Zs = _lpv_similarity_directions(p_opt, nx)
    xmask = zero(p_opt)
    xmask.x0 .= 1
    ix = findall(!iszero, collect(xmask))
    _, covfactor, Λ = sandwich_parameter_covariance(p -> vec(errors(p)), p_opt, ny, Zs, ix, AutoForwardDiff(), Lw)
    θs = collect(p_opt) .+ covfactor * randn(rng, size(covfactor, 2), nparticles)
    pp = ComponentArray([Particles(θs[i, :]) for i in axes(θs, 1)], getaxes(p_opt))
    θp = ComponentArray(
        A = collect(pp.A),
        B = collect(pp.B),
        C = collect(pp.C),
        D = zeroD ? fill(zero(first(pp)), ny, nu, nb) : collect(pp.D),
    )
    sysp = LPVStateSpace(basis_fn, nb, θp, collect(pp.K), Ts, nx, nu, ny, Λ)
    (; sys, x0 = collect(p_opt.x0), res, sysp)
end
