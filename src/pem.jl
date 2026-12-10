"""
This function is deprecated, see [`newpem`](@ref)
"""
function pem(
    d;
    nx,
    solver = BFGS(),
    difficult = false,
    A = 0.0001randn(nx, nx),
    B = 0.001randn(nx, obslength(input(d))),
    K = 0.001randn(nx, obslength(output(d))),
    x0 = nothing,
    kwargs...,
)

    if any(!isnothing, (A,B,K))
        A === nothing ? 0.0001randn(nx, nx) : A
        B === nothing ? 0.001randn(nx, obslength(input(d))) : B
        K === nothing ? 0.001randn(nx, obslength(output(d))) : K
        C = [I zeros(d.ny, nx - d.ny)]
        sys0 = PredictionStateSpace(ss(A, B, C, 0, d.Ts), K)
        return newpem(d, nx;
            optimizer = solver,
            sys0,
            kwargs...
        )
    end
    Base.depwarn("This version of pem is deprecated, use newpem instead", :pem)
    newpem(d, nx;
        optimizer = solver,
        kwargs...
    )
end



using Optim, Optim.LineSearches

"""
    sys, x0, res = newpem(
        d,
        nx;
        zeroD  = true,
        focus  = :prediction,
        h      = 1,
        stable = true,
        sys0   = subspaceid(d, nx; zeroD, focus, stable),
        metric = abs2,
        regularizer = (p, P) -> 0,
        output_nonlinearity = nothing,
        input_nonlinearity = nothing,
        nlp = nothing,
        optimizer = BFGS(
            linesearch = LineSearches.BackTracking(),
        ),
        autodiff = AutoForwardDiff(),
        store_trace = true,
        show_trace  = true,
        show_every  = 50,
        iterations  = 10000,
        time_limit  = 100,
        x_tol       = 0,
        f_abstol    = 0,
        g_tol       = 1e-12,
        f_calls_limit = 0,
        g_calls_limit = 0,
        allow_f_increases = false,
        uncertainty = Val(false),
        nparticles = 200,
        rng = Random.default_rng(),
        weighting = :identity,
        max_reweights = 10,
        reweight_rtol = 1e-6,
    )

    sys, x0, res, nlp, sysp = newpem(d, nx; uncertainty = Val(true), kwargs...)

A new implementation of the prediction-error method (PEM). Note that this is an experimental implementation and subject to breaking changes not respecting semver.

The prediction-error method is an iterative, gradient-based optimization problem, as such, it can be extra sensitive to signal scaling, and it's recommended to perform scaling to `d` before estimation, e.g., by pre and post-multiplying with diagonal matrices `d̃ = Dy*d*Du`, and apply the inverse scaling to the resulting system. In this case, we have
```math
D_y y = G̃ D_u u ↔ y = D_y^{-1} G̃ D_u u
```
hence `G = Dy \\ G̃ * Du` where \$ G̃ \$ is the plant estimated for the scaled iddata. Example:
```julia
Dy = Diagonal(1 ./ vec(std(d.y, dims=2))) # Normalize variance
Du = Diagonal(1 ./ vec(std(d.u, dims=2))) # Normalize variance
d̃ = Dy * d * Du
```
If a manually provided initial guess `sys0`, this must also be scaled appropriately.

With multiple outputs, `weighting = :ml` weights the outputs according to the estimated noise covariance, and the estimate is then independent of the output scaling `Dy` (in the absence of a `regularizer`). Scaling the signals still improves the numerical conditioning of the optimization, in particular of the initial unweighted fit.

# Arguments:
- `d`: [`iddata`](@ref)
- `nx`: Model order
- `zeroD`: Force zero `D` matrix
- `stable` if true, stability of the estimated system will be enforced by eigenvalue reflection using [`schur_stab`](@ref) with `ϵ=1/100` (default). If `stable` is a real value, the value is used instead of the default `ϵ`.
- `sys0`: Initial guess, if non provided, [`subspaceid`](@ref) is used as initial guess.
- `focus`: `prediction` or `:simulation`. If `:simulation`, the `K` matrix will be zero.
- `h`: Prediction horizon for the prediction error filter. Large values of `h` makes the problem computationally expensive. As `h` approaches infinity, the problem approaches the `focus = :simulation` case.
- `optimizer`: One of Optim's optimizers
- `autodiff`: Whether or not to use forward-mode AD to compute gradients. `AutoForwardDiff()` (default) for forward-mode AD, or `AutoFiniteDiff()` for finite differences.
- `metric`: The metric used to measure residuals. Try, e.g., `abs` for better resistance to outliers.
The rest of the arguments are related to `Optim.Options`.
- `regularizer`: A function of the parameter vector and the corresponding `PredictionStateSpace/StateSpace` system that can be used to regularize the estimate.
- `output_nonlinearity`: A function of `(y::Vector, p)` that operates on the output signal at a single time point, `yₜ`, and modifies it in-place. See below for details. `p` is a vector of estimated parameters that can be optimized.
- `input_nonlinearity`: A function of `(u::Matrix, p)` that operates on the _entire_ input signal `u` at once and modifies it in-place. See below for details. `p` is a vector of estimated parameters that is shared with `output_nonlinearity`.
- `nlp`: Initial guess vector for nonlinear parameters. If `output_nonlinearity` is provided, this can optionally be provided.
- `uncertainty`: `Val(true)` additionally returns a model `sysp` whose matrices hold samples from the asymptotic distribution of the estimate, see "Uncertainty" below.
- `nparticles`: The number of samples (particles) when `uncertainty = Val(true)`.
- `rng`: The random number generator used to draw the samples when `uncertainty = Val(true)`.
- `weighting`: `:identity` (default) minimizes the unweighted sum of squared prediction errors. `:ml` computes the Gaussian maximum-likelihood estimate with unknown innovation covariance, see "Maximum-likelihood weighting" below.
- `max_reweights`: The maximum number of refits with `weighting = :ml`.
- `reweight_rtol`: The refits with `weighting = :ml` terminate when ``\\max_i |\\log λ_i|`` is at most `reweight_rtol`, where ``λ_i`` are the generalized eigenvalues of the sample covariances of the prediction errors after two consecutive fits.

# Maximum-likelihood weighting
With multiple outputs, the default criterion ``\\sum_t ε_t^T ε_t`` weights all outputs equally. If the noise levels of the outputs differ or the noise is correlated between outputs, this estimate is not efficient. With `weighting = :ml`, `newpem` instead computes a minimizer of
```math
\\log\\det \\hat Λ(θ), \\quad \\hat Λ(θ) = \\frac{1}{N} \\sum_t ε_t(θ) ε_t(θ)^T,
```
which is the negative log-likelihood of Gaussian innovations with unknown covariance after minimization over the covariance. The minimizer is computed by iterative reweighting: after the unweighted fit, the model is refitted repeatedly, starting from the previous estimate, with the prediction errors whitened by the sample covariance ``\\hat Λ_k = L_k L_k^T`` of the previous fit, i.e., by minimizing ``\\sum_t \\|L_k^{-1} ε_t\\|^2``. Without a regularizer, a refit that does not increase its weighted criterion does not increase ``\\log\\det \\hat Λ``, and a fixed point is a stationary point of the likelihood (not necessarily a minimum). Without a regularizer, the estimate is invariant to invertible linear transformations of the outputs (apart from the initial guess and the numerical optimization), and for a single output, the weight is a scalar and the estimate coincides with the unweighted one. The whitening requires a positive-definite sample covariance of the prediction errors.

`weighting = :ml` requires `focus = :prediction`, `h = 1` and `metric = abs2`. A `regularizer` is added to the whitened criterion of each refit. A fixed point of the reweighting is then a stationary point of ``N \\log\\det \\hat Λ(p) + r(p)``, where ``r`` denotes the regularizer and ``N`` the total number of samples, i.e., a penalized maximum-likelihood (maximum a posteriori) estimate with prior density proportional to ``\\exp(-r(p)/2)``. The regularizer is thus weighed against ``N \\log\\det \\hat Λ(p)`` rather than against the unweighted sum of squared prediction errors. The refits are counted against neither `iterations` nor `time_limit`, which apply to each fit separately; `res` is the result of the last fit. The reweighting terminates with a warning if a refit does not converge or if the covariances have not converged after `max_reweights` refits.

# Uncertainty
With `uncertainty = Val(true)`, the returned named tuple has the additional field `sysp`, a `PredictionStateSpace` whose matrices `A, B, C, D, K, Q, S` have `MonteCarloMeasurements.Particles` entries. `sysp.R` is the sample covariance ``Λ`` of the prediction errors at the optimum, equal to `sys.R` unless the estimate was stabilized, and `S = K*R`, `Q = S*K'` for each particle. The particles are drawn from the asymptotic normal distribution of the prediction-error estimate,
```math
θ \\sim N(\\hat θ, Σ_θ), \\quad Σ_θ = H^{-1} G H^{-1}, \\quad H = \\sum_t ψ_t ψ_t^T, \\quad G = \\sum_t ψ_t Λ ψ_t^T,
```
for the default `weighting = :identity`, where ``\\hat θ`` is the optimized parameter vector (see "Extended help") and ``ψ_t`` is the gradient of the one-step prediction error at time ``t`` with respect to ``θ``, computed with ForwardDiff (or finite differences if `autodiff = AutoFiniteDiff()`). The sandwich form accounts for the unweighted criterion that `newpem` minimizes by default; for a single output, ``Σ_θ = (\\sum_t ψ_t Λ^{-1} ψ_t^T)^{-1}``. With `weighting = :ml`, ``H`` and ``G`` contain the weight ``Λ^{-1}`` of the last refit, ``H = \\sum_t ψ_t Λ^{-1} ψ_t^T``, ``G = \\sum_t ψ_t Λ^{-1} Λ Λ^{-1} ψ_t^T``, and ``Σ_θ`` equals the inverse information matrix ``(\\sum_t ψ_t Λ^{-1} ψ_t^T)^{-1}`` at convergence of the reweighting. The parametrization is not identifiable: similarity transformations of the state that preserve the tridiagonal structure of `A` leave the predictor unchanged, and ``H`` is singular along these directions (generically ``3n_x - 2`` of them, more if `A` has repeated eigenvalues). ``H`` and ``G`` are therefore restricted to the orthogonal complement of these directions, with the estimated initial state treated as a nuisance parameter, before ``H`` is inverted; see `ControlSystemIdentification.pem_parameter_covariance`. An error is thrown if the restricted ``H`` is numerically singular, for example if a parameter of `input_nonlinearity` can be compensated by `B`. Since every particle is a perturbation of the same parameter vector, the particles share the state basis of the nominal model `sys`, `A` is tridiagonal for every particle, and the mean of the entries is close to the corresponding entries of `sys`. The initial state is not sampled.

The distribution is asymptotic in the number of samples and assumes that the model structure contains the system that generated the data, that the innovations are white with a covariance that does not depend on past data, and that the optimizer has converged to a minimum of the quadratic criterion; `uncertainty = Val(true)` therefore requires `focus = :prediction`, `h = 1` and `metric = abs2`. A `regularizer` is not accounted for. If the optimized model is unstable and `stable` is enabled, `sys` contains the stabilized `A` while the particles are perturbations of the unstabilized optimum, and a warning is emitted. `safe = true` applies to the optimization only; if the optimization fails, the covariance is evaluated at the initial estimate with a warning, and `sys` is the initial estimate in the parametrization of `newpem` (tridiagonal `A`, and `D = 0` if `zeroD`), so that the particles are perturbations of `sys`; and errors in the covariance computation are not caught. In Monte Carlo experiments with second- and third-order systems, a white-noise input and 2000 samples, the standard deviation of the magnitude of the frequency response computed from the particles was 0.8–1.1 times the standard deviation over noise realizations.

Computations with `Particles` in functions that compare numbers, such as the pivoting in `freqresp` and `bode`, require unsafe comparisons, for example `MonteCarloMeasurements.@unsafe bodev(sysp, w; balance = false)`. `balance = false` skips the balancing of the realization, which fails for `Particles` entries and emits a warning. Unsafe comparisons compare the means of the particles, so comparisons such as `isstable(sysp)` do not reflect the individual models. The model of particle `i` is obtained as `ss(vecindex.(sysp.A, i), vecindex.(sysp.B, i), vecindex.(sysp.C, i), vecindex.(sysp.D, i), sysp.Ts)` with `MonteCarloMeasurements.vecindex`.

# Nonlinear estimation
Nonlinear systems on Hammerstein-Wiener form, i.e., systems with a static input nonlinearity and a static output nonlinearity with a linear system inbetween, can be estimated as long as the nonlinearities are known. The procedure is
1. If there is **a known input nonlinearity**, manually apply the input nonlinearity to the input signal `u` _before_ estimation, i.e., use the nonlinearly transformed input in the [`iddata`](@ref) object `d`. If **the input nonlinearity has unknown parameters**, provide the input nonlinearity as a function using the keyword argument `input_nonlinearity` to `newpem`. This function is expected to operate on the entire (matrix) input signal `u` and modify it _in-place_.
2. If the output nonlinearity _is invertible_, apply the inverse to the output signal `y` _before_ estimation similar to above.
3. If the output nonlinearity _is not invertible_, provide the nonlinear output transformation as a function using the keyword argument `output_nonlinearity` to `newpem`. This function is expected to operate on the (vector) output signal `y` and modify it _in-place_. Example:
```julia
function output_nonlinearity(y, p)
    y[1] = y[1] + p[1]*y[1]^2       # Note how the incoming vector is modified in-place
    y[2] = abs(y[2])
end
```
Please note, `y = f(y)` does not change `y` in-place, but creates a new vector `y` and assigns it to the variable `y`. This is not what we want here.

The second argument to `input_nonlinearity` and `output_nonlinearity` is an (optional) vector of parameters that can be optimized. To use this option, pass the keyword argument `nlp` to `newpem` with a vector of initial guesses for the nonlinear parameters. The nonlinear parameters are shared between output and input nonlinearities, i.e., these two functions will receive the same vector of parameters.

The result of this estimation is the linear system _without_ the nonlinearities.

# Example
The following simulates data from a linear system and estimates a model. For an example of nonlinear identification, see the documentation.
```
using ControlSystemIdentification, ControlSystemsBase Plots
G = DemoSystems.doylesat()
T = 1000  # Number of time steps
Ts = 0.01 # Sample time
sys = c2d(G, Ts)
nx = sys.nx
nu = sys.nu
ny = sys.ny
x0 = zeros(nx) # actual initial state
sim(sys, u, x0 = x0) = lsim(sys, u; x0)[1]

σy = 1e-1 # Noise covariance

u  = randn(nu, T)
y  = sim(sys, u, x0)
yn = y .+ σy .* randn.() # Add measurement noise
d  = iddata(yn, u, Ts)

sysh, x0h, opt = ControlSystemIdentification.newpem(d, nx, show_every=10)

plot(
    bodeplot([sys, sysh]),
    predplot(sysh, d, x0h), # Include the estimated initial state in the prediction
)
```

The returned model is of type `PredictionStateSpace` and contains the field `sys` with the system model, as well as covariance matrices and estimated Kalman gain for a Kalman filter. The innovation covariance `R` is the sample covariance ``\\frac{1}{N}\\sum_t ε_t ε_t^T`` of the one-step prediction errors of the estimated model on `d`, computed from the estimated initial state `x0` and including the nonlinearities. If `h > 1`, the residuals of the one-step predictor with zero initial state are used, and if `focus = :simulation`, the simulation errors. The noise covariances are `S = K*R` and `Q = S*K'`.

See also [`structured_pem`](@ref) and [`nonlinear_pem`](@ref).

# Extended help
This implementation uses a tridiagonal parametrization of the A-matrix that has been shown to be favourable from an optimization perspective.¹ The initial guess `sys0` is automatically transformed to a special tridiagonal modal form. 
[1]: Mckelvey, Tomas & Helmersson, Anders. (1997). State-space parametrizations of multivariable linear systems using tridiagonal matrix forms.

The parameter vector used in the optimization takes the following form
```julia
p = [trivec(A); vec(B); vec(C); vec(D); vec(K); vec(x0)]
```
Where `ControlSystemIdentification.trivec` vectorizes the `-1,0,1` diagonals of `A`. If `focus = :simulation`, `K` is omitted, and if `zeroD = true`, `D` is omitted.
"""
function newpem(
    d,
    nx;
    zeroD = true,
    focus = :prediction,
    h = 1,
    stable = true,
    output_nonlinearity = nothing,
    input_nonlinearity = nothing,
    nlp = nothing,
    sys0 = output_nonlinearity === nothing ? subspaceid(d, nx; zeroD, focus, stable) : 0.001*ssrand(d.ny, d.nu, nx, proper=zeroD, Ts=d.Ts),
    metric::F = abs2,
    regularizer::RE = (p, P) -> 0,
    optimizer = BFGS(
        # alphaguess = LineSearches.InitialStatic(alpha = 0.95),
        linesearch = LineSearches.BackTracking(),
    ),
    autodiff = AutoForwardDiff(),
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
    safe = false,
    uncertainty::Val{UM} = Val(false),
    nparticles::Integer = 200,
    rng = Random.default_rng(),
    weighting::Symbol = :identity,
    max_reweights::Integer = 10,
    reweight_rtol = 1e-6,
) where {F, RE, UM}
    UM isa Bool || throw(ArgumentError("uncertainty must be Val(true) or Val(false), got Val($(repr(UM)))"))
    weighting in (:identity, :ml) || throw(ArgumentError("weighting must be :identity or :ml, got $(repr(weighting))"))
    ml = weighting === :ml
    if ml
        focus === :prediction || throw(ArgumentError("weighting = :ml requires focus = :prediction"))
        h == 1 || throw(ArgumentError("weighting = :ml requires the prediction horizon h = 1, got h = $h"))
        metric === abs2 || throw(ArgumentError("weighting = :ml requires the quadratic criterion metric = abs2"))
    end
    if UM
        focus === :prediction || throw(ArgumentError("uncertainty = Val(true) requires focus = :prediction"))
        h == 1 || throw(ArgumentError("uncertainty = Val(true) requires the prediction horizon h = 1, got h = $h"))
        metric === abs2 || throw(ArgumentError("uncertainty = Val(true) requires the quadratic criterion metric = abs2"))
        nparticles >= 1 || throw(ArgumentError("nparticles must be positive, got nparticles = $nparticles"))
    end
    T = promote_type(eltype(d.y), eltype(sys0.A))
    nu = d.nu
    ny = d.ny
    nnl = nlp === nothing ? 0 : length(nlp)
    sys0, Tmodal = modal_form(sys0)
    A, B, C, D = ssdata(sys0)
    K = if hasfield(typeof(sys0), :K)
        convert(Matrix{T}, sys0.K)
    else
        zeros(T, nx, ny)
    end
    pred = focus === :prediction
    pd = predictiondata(d)
    x0i::Vector{T} = if h == 1 || focus === :simulation
        T.(estimate_x0(sys0, d, min(length(d), 10nx)))
    else
        T.(estimate_x0(prediction_error_filter(PredictionStateSpace(sys0, K, 0, 0); h), pd, min(length(pd), 10nx)))
    end
    p0::Vector{T} = if pred
        T.(zeroD ? [trivec(A); vec(B); vec(C); vec(K); vec(x0i)] : [trivec(A); vec(B); vec(C); vec(D); vec(K); vec(x0i)])
    else
        T.(zeroD ? [trivec(A); vec(B); vec(C); vec(x0i)] : [trivec(A); vec(B); vec(C); vec(D); vec(x0i)])
    end
    if (output_nonlinearity !== nothing || input_nonlinearity !== nothing) && nlp !== nothing 
       p0 = [p0; nlp]
    end
    D0 = zeros(T, ny, nu)
    # Returns the matrix of errors ŷ - y of the model (sysi, Ki) with initial state x0 and nonlinearity parameters nlpi: the hh-step prediction errors, or the simulation errors if hh == 0. With nonlinear = false, the nonlinearities are not applied.
    function model_errors(sysi, Ki, x0, nlpi, hh; nonlinear = true)
        nonlinear_input = nonlinear && input_nonlinearity !== nothing
        uin = if nonlinear_input
            du = similar(sysi.A, promote_type(eltype(sysi.A), eltype(nlpi)), size(d.u))
            du .= d.u
            input_nonlinearity(du, nlpi)
        else
            d.u
        end
        yh = if hh == 0
            lsim(sysi, nonlinear_input ? iddata(d.y, uin, d.Ts) : d; x0).y
        else
            Pyh = ControlSystemsBase.observer_predictor(PredictionStateSpace(sysi, Ki, 0, 0); h = hh)
            lsim(Pyh, nonlinear_input ? predictiondata(iddata(d.y, uin, d.Ts)) : pd; x0).y
        end
        @views if nonlinear && output_nonlinearity !== nothing
            for i = axes(yh, 2)
                # NOTE: the output nonlinearity is applied after the prediction error correction which is likely suboptimal
                output_nonlinearity(yh[:, i], nlpi)
            end
        end
        yh .-= d.y
        yh
    end
    # Returns the matrix of prediction errors ŷ - y and the predictor model
    function prederrors(p)
        sysi, Ki, x0, nlpi = vec2modal(p, ny, nu, nx, sys0.timeevol, zeroD, pred, D0, K, nnl)
        model_errors(sysi, Ki, x0, nlpi, h), PredictionStateSpace(sysi, Ki, 0, 0)
    end
    # Lw is the lower Cholesky factor of the output weight inverse, the prediction errors are whitened as Lw \ ε. Lw === nothing corresponds to the identity weight.
    function predloss(p, Lw)
        yh, syso = prederrors(p)
        if Lw !== nothing
            yh = Lw \ yh
        end
        unstab = maximum(abs, eigvals(ForwardDiff.value.(syso.A - syso.K*syso.C))) >= 1
        yh .= metric.(yh)
        c1 = sum(yh)
        c1 + min(10*ForwardDiff.value(c1)*unstab, 1e6) + regularizer(p, syso)
    end
    function simloss(p)
        syssim, _, x0, nlpi = vec2modal(p, ny, nu, nx, sys0.timeevol, zeroD, pred, D0, K, nnl)
        di = if input_nonlinearity === nothing
            d
        else
            # if du === nothing
                du = similar(p, size(d.u))
            # end
            du .= d.u
            iddata(d.y, input_nonlinearity(du, nlpi), d.Ts)
        end
        y, _ = lsim(syssim, di; x0)
        @views if output_nonlinearity !== nothing
            for i = axes(y, 2)
                output_nonlinearity(y[:, i], nlpi)
            end
        end
        y .= metric.(y .- d.y)
        sum(y) + regularizer(p, syssim)
    end
    local res, sys_opt, K_opt, x0_opt, p_opt
    Lw = nothing
    options = Optim.Options(;
        store_trace, show_trace, show_every, iterations, allow_f_increases,
        time_limit, x_abstol, f_abstol, g_tol, f_calls_limit, g_calls_limit)
    try
        res = Optim.optimize(pred ? (p -> predloss(p, nothing)) : simloss, p0, optimizer, options; autodiff)
        p_opt = res.minimizer
        if ml
            # A fixed point of the reweighting is a stationary point of log det of the sample covariance, i.e., of the Gaussian likelihood with unknown innovation covariance.
            p_opt, res, Lw = ml_reweight((p, Lw) -> Optim.optimize(p -> predloss(p, Lw), p, optimizer, options; autodiff), p -> first(prederrors(p)), p_opt, res, max_reweights, reweight_rtol)
        end
        sys_opt::StateSpace{Discrete{T}, T}, K_opt::Matrix{T}, x0_opt, nlp = vec2modal(p_opt, ny, nu, nx, sys0.timeevol, zeroD, pred, D0, K, nnl)
    catch err
        if safe
            @error "Optimization failed, returning initial estimate." err
        else
            @error "Optimization failed, call `newpem(...; safe=true) to exit gracefully returning the initial estimate."
            rethrow()
        end
        sys_opt = sys0
        K_opt = K
        x0_opt = x0i
        p_opt = p0
        if UM # The particles are perturbations of p0, which omits D if zeroD and expresses sys0 in the tridiagonal form
            sys_opt, K_opt, x0_opt, nlp = vec2modal(p0, ny, nu, nx, sys0.timeevol, zeroD, pred, D0, K, nnl)
        end
        Lw = nothing
        res = nothing
        UM && @warn("The parameter covariance is evaluated at the initial estimate, which is not an optimum of the prediction-error criterion.")
    end
    if stable > 0 && !isstable(sys_opt)
        @warn("Estimated system dynamics A is unstable, stabilizing A using eigenvalue reflection")
        UM && @warn("The models of the uncertainty output are perturbations of the unstabilized estimate.")
        Astab = schur_stab(sys_opt.A, stable === true ? 0.01 : stable)
        sys_opt.A .= Astab
    end
    K_ret = pred ? K_opt : zeros(T, nx, ny)
    sysp_opt = PredictionStateSpace(
        sys_opt,
        K_ret,
        zeros(T, nx, nx),
        zeros(T, ny, ny),
        zeros(T, nx, ny),
    )
    pred && !isstable(observer_predictor(sysp_opt)) && @warn("Estimated predictor dynamics A-KC is unstable")
    # The one-step prediction errors (simulation errors if focus = :simulation) of the returned model, including the estimated initial state and the nonlinearities. For h > 1, x0 belongs to the extended state of the h-step predictor and the one-step predictor starts from the zero initial state.
    x0e = length(x0_opt) == nx ? x0_opt : zeros(T, nx)
    nlpe = p_opt[end-nnl+1:end]
    e2 = try
        model_errors(sys_opt, K_ret, x0e, nlpe, pred ? 1 : 0)
    catch err
        res === nothing || rethrow()
        @warn("The residuals of the initial estimate could not be computed with the nonlinearities, R is computed without them.", err)
        model_errors(sys_opt, K_ret, x0e, nlpe, pred ? 1 : 0; nonlinear = false)
    end
    R = innovation_covariance(e2)
    mul!(sysp_opt.S, K_ret, R)
    Q0 = sysp_opt.S * K_ret'
    Q = Hermitian(Q0 + eps(maximum(abs, Q0)) * I)
    # Note: to get the correct Q so that kalman(sys, Q, R) = K, one must solve an LMI problem to minimize the cross term S. If one tolerates S, we have kalman(sys, Q, R, S) = K, where S = K*R. Without S, Q can be *very* far from correct.
    sysp_opt.R .= R
    sysp_opt.Q .= Q
    UM || return (; sys=sysp_opt, x0=x0_opt, res, nlp)
    if res !== nothing && !Optim.converged(res)
        @warn("The optimizer did not report convergence, the parameter covariance is evaluated at the final iterate.")
    end
    _, covfactor, Λ = pem_parameter_covariance(p -> vec(first(prederrors(p))), p_opt, ny, nu, nx, zeroD, nnl, autodiff, Lw)
    θ = p_opt .+ covfactor * randn(rng, size(covfactor, 2), nparticles)
    θp = [Particles(θ[i, :]) for i in axes(θ, 1)]
    sysθ, Kθ, _, _ = vec2modal(θp, ny, nu, nx, sys0.timeevol, zeroD, pred, D0, K, nnl)
    Sθ = Kθ * Λ
    sysp = PredictionStateSpace(sysθ, Kθ, Sθ * Kθ', Λ, Sθ)
    (; sys=sysp_opt, x0=x0_opt, res, nlp, sysp)
end

"""
    Σ, covfactor, Λ = pem_parameter_covariance(errfun, p, ny, nu, nx, zeroD, nnl, autodiff = AutoForwardDiff(), Lw = nothing)

Asymptotic covariance `Σ` of the parameter vector `p` of [`newpem`](@ref) with `focus = :prediction` and `h = 1`, which minimizes the weighted criterion ``\\sum_t ε_t^T W ε_t`` of the one-step prediction errors ``ε_t``, with ``W^{-1} = L_w L_w^T`` (``W = I`` if `Lw === nothing`). With the Jacobian ``ψ_t^T = ∂ε_t/∂p``, the sample covariance ``Λ`` of the prediction errors, and
```math
H = \\sum_t ψ_t W ψ_t^T, \\quad G = \\sum_t ψ_t W Λ W ψ_t^T,
```
the covariance is the sandwich ``H^{-1} G H^{-1}``. It reduces to the inverse information matrix ``(\\sum_t ψ_t Λ^{-1} ψ_t^T)^{-1}`` if ``W = Λ^{-1}`` (`weighting = :ml`) or if there is a single output. The dependence of an estimated weight on the parameters does not contribute to first order, since ``ψ_t`` depends only on past data and the innovations have zero conditional mean.

The prediction errors do not change along the infinitesimal similarity transformations that preserve the tridiagonal structure of `A` (see `ControlSystemIdentification.tridiagonal_similarity_directions`), so ``H`` is singular. ``H`` and ``G`` are therefore expressed in the coordinates ``(a, b)`` with ``p - \\hat p = (V a, b)``, where ``b`` is the perturbation of the initial state and the columns of ``V`` form an orthonormal basis of the orthogonal complement of the components of the similarity directions that do not belong to the initial state. Forming the complement without the initial-state components prevents the poorly determined initial state from entering the perturbations of the remaining parameters. The covariance of ``a`` is the corresponding block of the sandwich covariance in these coordinates, and the initial state is not sampled: the rows and columns of `Σ` that belong to the initial state are zero. An error is thrown if the reduced matrix ``H`` is numerically singular, i.e., if the parameters are not locally identifiable beyond the similarity transformations, for example a gain of `input_nonlinearity` that can be compensated by `B`.

`covfactor` satisfies `Σ = covfactor*covfactor'`, so `p .+ covfactor*randn(size(covfactor, 2))` is a sample from the asymptotic distribution. `errfun(p)` returns the prediction errors as a vector with the output index varying fastest. The Jacobian is computed with ForwardDiff, or with central finite differences if `autodiff isa AutoFiniteDiff`.
"""
function pem_parameter_covariance(errfun, p, ny, nu, nx, zeroD, nnl, autodiff = AutoForwardDiff(), Lw = nothing)
    np = length(p)
    ix = (np - nnl - nx + 1):(np - nnl) # initial state
    Zs = tridiagonal_similarity_directions(p, ny, nu, nx, zeroD, nnl)
    sandwich_parameter_covariance(errfun, p, ny, Zs, ix, autodiff, Lw)
end

"""
    Σ, covfactor, Λ = sandwich_parameter_covariance(errfun, p, ny, Zs, ix, autodiff = AutoForwardDiff(), Lw = nothing)

Asymptotic sandwich covariance of the parameter vector `p` that minimizes the weighted criterion ``\\sum_t ε_t^T W ε_t`` of the one-step prediction errors `errfun(p)`, see `ControlSystemIdentification.pem_parameter_covariance` for the definitions. The columns of `Zs` span the directions in the parameter space along which the prediction errors do not change, and `ix` are the indices of the nuisance parameters (the initial states), which are retained in the reduced information matrix but not sampled; the rows and columns of `Σ` that belong to `ix` are zero.
"""
function sandwich_parameter_covariance(errfun, p, ny, Zs, ix, autodiff = AutoForwardDiff(), Lw = nothing)
    E = reshape(errfun(p), ny, :)
    Λ = innovation_covariance(E)
    J = prediction_error_jacobian(errfun, p, autodiff)
    Jw = Lw === nothing ? J : reshape(Lw \ reshape(J, ny, :), size(J)) # whitened Jacobian, ψ_t W ψ_t' = (Lw⁻¹ψ_t')'(Lw⁻¹ψ_t')
    M = Lw === nothing ? Λ : (Lw \ Λ) / Lw'
    Lt = cholesky(Hermitian(M)).U # ψ_t W Λ W ψ_t' = (Lt Lw⁻¹ ψ_t')' (Lt Lw⁻¹ ψ_t')
    Jg = reshape(Lt * reshape(Jw, ny, :), size(J))
    np = length(p)
    nix = length(ix)
    iθ = setdiff(1:np, ix)
    Vθ = nullspace(Zs[iθ, :]')
    k = size(Vθ, 2)
    U = zeros(eltype(J), np, k + nix)
    U[iθ, 1:k] .= Vθ
    U[ix, k+1:end] .= I(nix)
    JU = Jw * U
    JgU = Jg * U
    Hr = Symmetric(JU' * JU)
    sc = sqrt.(diag(Hr))
    Hn = Symmetric(Hr ./ (sc * sc'))
    # The rank is determined from the singular values of the column-scaled Jacobian rather than from the eigenvalues of Hn, whose computation squares the condition number and, in low precision, does not reveal an exactly rank-deficient Jacobian.
    σJ = all(>(0), sc) ? svdvals(JU ./ sc') : zeros(eltype(sc), 1)
    if !(σJ[end] > max(1e-5, maximum(size(JU)) * eps(eltype(σJ)) * σJ[1]))
        error("The information matrix of the prediction-error estimate is numerically singular after the removal of the similarity directions; the parameters are not locally identifiable and the asymptotic covariance is not defined.")
    end
    # Σr = Hr⁻¹ Gr Hr⁻¹ = F F' with F = Hr⁻¹ R0', where JgU = Q0 R0. The factor of the θ-block is obtained from the QR decomposition F[1:k, :]' = QR, F F' = R'R, which avoids the loss of positive definiteness in a Cholesky factorization of the explicitly formed product when Hr is ill-conditioned.
    R0 = qr!(JgU).R
    F = (Hn \ (R0' ./ sc)) ./ sc
    R = qr(F[1:k, :]').R
    covfactor = U[:, 1:k] * R'
    covfactor * covfactor', covfactor, Λ
end

"""
    p, res, Lw = ml_reweight(fit, errors, p, res, max_reweights, reweight_rtol)

Iterative reweighting for the Gaussian maximum-likelihood criterion ``\\log\\det \\hat Λ(θ)``. Starting from the parameters `p` of an unweighted fit with result `res`, the model is refitted with `fit(p, Lw)`, which minimizes the prediction errors whitened by the lower Cholesky factor `Lw` of the sample covariance of the errors `errors(p)` (a matrix with one column per time step) of the previous fit, until the generalized eigenvalues ``λ_i`` of consecutive covariances satisfy ``\\max_i |\\log λ_i| ≤`` `reweight_rtol` or `max_reweights` refits have been performed. Returns the final parameters, the result of the last fit and the whitening factor that the last fit used.
"""
function ml_reweight(fit, errors, p, res, max_reweights, reweight_rtol)
    S = innovation_covariance(errors(p))
    Lw = nothing
    reweight_converged = false
    for _ in 1:max_reweights
        Lw = cholesky(Hermitian(S)).L
        res = fit(p, Lw)
        p = res.minimizer
        if !Optim.converged(res)
            @warn("A refit of weighting = :ml did not converge, the reweighting is terminated.")
            break
        end
        Snew = innovation_covariance(errors(p))
        change = maximum(λ -> abs(log(λ)), eigvals(Hermitian(Snew), Hermitian(S)))
        S = Snew
        if change <= reweight_rtol
            reweight_converged = true
            break
        end
    end
    reweight_converged || @warn("The iterative reweighting of weighting = :ml did not converge in max_reweights = $max_reweights refits.")
    p, res, Lw
end

"Sample covariance `E*E'/N` of the prediction errors `E` (one column per time step), without centering."
innovation_covariance(E) = E * E' / size(E, 2)

"""
    J = prediction_error_jacobian(errfun, p, autodiff)

Jacobian of the vector of prediction errors `errfun(p)` with respect to `p`, computed with central finite differences if `autodiff isa AutoFiniteDiff`, and with ForwardDiff otherwise.
"""
function prediction_error_jacobian(errfun, p, autodiff)
    autodiff isa ADTypes.AutoFiniteDiff || return ForwardDiff.jacobian(errfun, p)
    e0 = errfun(p)
    J = similar(e0, length(e0), length(p))
    for i in eachindex(p)
        h = cbrt(eps(eltype(p))) * max(one(eltype(p)), abs(p[i]))
        pp = copy(p); pp[i] += h
        pm = copy(p); pm[i] -= h
        J[:, i] .= (errfun(pp) .- errfun(pm)) ./ (2h)
    end
    J
end

"""
    Z = tridiagonal_similarity_directions(p, ny, nu, nx, zeroD, nnl)

Return a matrix whose columns span the directions in the parameter space of [`newpem`](@ref) (with `focus = :prediction`) along which an infinitesimal similarity transformation ``T = I + εX`` of the model leaves the predictor unchanged and preserves the tridiagonal structure of `A`. The prediction errors do not depend on the parameters in these directions.
"""
function tridiagonal_similarity_directions(p, ny, nu, nx, zeroD, nnl)
    D0 = zeros(eltype(p), ny, nu)
    sys, K, x0, _ = vec2modal(p, ny, nu, nx, Discrete(1), zeroD, true, D0, D0', nnl)
    A, B, C = sys.A, sys.B, sys.C
    off = [CartesianIndex(i, j) for i in 1:nx, j in 1:nx if abs(i - j) > 1]
    dA(X) = X * A - A * X
    basis = [(X = zeros(eltype(p), nx, nx); X[k] = 1; X) for k in 1:nx^2]
    M = reduce(hcat, [vec(dA(X)[off]) for X in basis]; init = zeros(eltype(p), length(off), 0))
    N = isempty(off) ? Matrix{eltype(p)}(I, nx^2, nx^2) : nullspace(M)
    reduce(hcat, map(eachcol(N)) do n
        X = reshape(n, nx, nx)
        [trivec(dA(X)); vec(X * B); vec(-C * X); zeroD ? zeros(eltype(p), 0) : zeros(eltype(p), ny * nu); vec(X * K); X * x0; zeros(eltype(p), nnl)]
    end)
end

# this method fails for duals so this is an overload to silence the warning and save some time
ControlSystemsBase.balance_statespace(A::AbstractMatrix{<:ForwardDiff.Dual}, B::AbstractMatrix, C::AbstractMatrix, perm::Bool=false) = A,B,C,I

trivec(A) = [A[diagind(A, -1)]; A[diagind(A, 0)]; A[diagind(A, 1)]]

function vec2modal(p, ny, nu, nx, timeevol, zeroD, pred, D0, K0, nnl)
    if nx > 1
        al = (1:nx-1)
        a  = (1:nx) .+ al[end]
        au = (1:nx-1) .+ a[end]
        A = Matrix(Tridiagonal(p[al], p[a], p[au]))
    else
        A = [p[1];;]
        au = 1:1
    end
    bi = (1:nx*nu) .+ au[end]
    ci = (1:nx*ny) .+ bi[end]
    B = reshape(p[bi], nx, nu)
    C = reshape(p[ci], ny, nx)
    if zeroD
        di = (0:0) .+ ci[end]
        D = D0
    else
        di = (1:nu*ny) .+ ci[end]
        D = reshape(p[di], ny, nu)
    end
    if pred
        ki = (1:nx*ny) .+ di[end]
        K = reshape(p[ki], nx, ny)
    else
        ki = (0:0) .+ di[end]
        K = K0
    end
    x0 = p[ki[end]+1:end-nnl] # x0 may belong to an extended predictor state and can have any length
    nlpi = p[end-nnl+1:end]
    ss(A, B, C, D, timeevol), K, x0, nlpi
end

function modal2vec(sys)
    [
        sys.A[diagind(sys.A, -1)]
        sys.A[diagind(sys.A, 0)]
        sys.A[diagind(sys.A, 1)]
        vec(sys.B)
        vec(sys.C)
        vec(sys.D)
    ]
end

# function vec2sys(v::AbstractArray, ny::Int, nu::Int, ts=nothing)
#     n = length(v)
#     p = (ny+nu)
#     nx = Int(-p/2 + sqrt(p^2 - 4nu*ny + 4n)/2)
#     @assert n == nx^2 + nx*nu + ny*nx + ny*nu
#     ai = (1:nx^2)
#     bi = (1:nx*nu) .+ ai[end]
#     ci = (1:nx*ny) .+ bi[end]
#     di = (1:nu*ny) .+ ci[end]
#     A = reshape(v[ai], nx, nx)
#     B = reshape(v[bi], nx, nu)
#     C = reshape(v[ci], ny, nx)
#     D = reshape(v[di], ny, nu)
#     ts === nothing ? ss(A, B, C, D) : ss(A, B, C, D, ts)
# end

# function Base.vec(sys::LTISystem)
#     [vec(sys.A); vec(sys.B); vec(sys.C); vec(sys.D)]
# end


# """
#     ssest(data::FRD, p0; opt = BFGS(), modal = false, opts = Optim.Options(store_trace = true, show_trace = true, show_every = 5, iterations = 2000, allow_f_increases = false, time_limit = 100, x_tol = 1.0e-5, f_tol = 0, g_tol = 1.0e-8, f_calls_limit = 0, g_calls_limit = 0))

# Estimate a statespace model from frequency-domain data.

# It's often a good idea to start with `opt = NelderMead()` and then refine with `opt = BFGS()`.

# # Arguments:
# - `data`: DESCRIPTION
# - `p0`: Statespace model of Initial guess
# - `opt`: Optimizer
# - `modal`: indicate whether or not to estimate the model with a tridiagonal A matrix. This reduces the number of parameters (for nx >= 3).
# - `opts`: `Optim.Options`
# """
# function ssest(data::FRD, p0; 
#     # freq_weight = 1 ./ (data.w .+ data.w[2]),
#     opt = BFGS(),
#     modal = false,
#     opts = Optim.Options(
#         store_trace       = true,
#         show_trace        = true,
#         show_every        = 5,
#         iterations        = 2000,
#         allow_f_increases = false,
#         time_limit        = 100,
#         x_tol             = 1e-5,
#         f_tol             = 0,
#         g_tol             = 1e-8,
#         f_calls_limit     = 0,
#         g_calls_limit     = 0,
#     ),
# )


#     function loss(p)
#         if modal
#             sys = vec2modal(p, p0.ny, p0.nu, p0.nx, p0.timeevol)
#         else
#             sys = vec2sys(p, p0.ny, p0.nu)
#         end
#         F = freqresp(sys, data.w)
#         F .-= data.r
#         mean(abs2, F)
#     end
    
#     res = Optim.optimize(
#         loss,
#         modal ? modal2vec(p0) : vec(p0),
#         opt,
#         opts,
#         autodiff=:forward
#     )
#     (modal ? vec2modal(res.minimizer, p0.ny, p0.nu, p0.nx, p0.timeevol) : 
#         vec2sys(res.minimizer, p0.ny, p0.nu)), res
# end




# using ControlSystemsBase ControlSystemIdentification, Optim
# G = modal_form(ssrand(2,3,4))[1]
# w = exp10.(LinRange(-2, 2, 30))
# r = freqresp(G, w)
# data = FRD(w, r)


# G0 = modal_form(ssrand(2,3,4))[1]
# Gh, _ = ControlSystemIdentification.ssest(data, G0, opt=NelderMead(), modal=true)
# Gh, _ = ControlSystemIdentification.ssest(data, Gh, modal=true)


# bodeplot(G, w)
# bodeplot!(Gh, w)






## modal_form from RobustAndOptimalControl, to be removed when ROC is faster to load and https://github.com/andreasvarga/DescriptorSystems.jl/issues/8 is resolved

"""
    Db,Vb,E = blockdiagonalize(A::AbstractMatrix)

`Db` is a block-diagonal matrix and `Vb` is the corresponding "eigenvectors" such that `Vb*Db/Vb = A`
"""
function blockdiagonalize(A::AbstractMatrix)
    E = eigen(A, sortby=eigsortby)
    Db,Vb = cdf2rdf(E)
    Db,Vb,E
end

eigsortby(λ::Real) = λ
eigsortby(λ::Complex) = (abs(imag(λ)),real(λ))

function complex_indices(A::Matrix) # assumes A on block diagonal form
    findall(diag(A, -1) .!= 0)
end

function real_indices(A::Matrix) # assumes A on block diagonal form
    size(A,1) == 1 && return [1]
    setdiff(findall(diag(A, -1) .== 0), complex_indices(A).+1)
end

function complex_indices(D::AbstractVector)
    complex_eigs = imag.(D) .!= 0
    findall(complex_eigs)
end

function cdf2rdf(E::Eigen)
    # Implementation inspired by scipy https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cdf2rdf.html
    # with the licence https://github.com/scipy/scipy/blob/v1.6.3/LICENSE.txt
    D,V = E
    n = length(D)

    # get indices for each first pair of complex eigenvalues
    complex_inds = complex_indices(D)

    # eigvals are sorted so conjugate pairs are next to each other
    j = complex_inds[1:2:end]
    k = complex_inds[2:2:end]

    # put real parts on diagonal
    Db = zeros(n, n)
    Db[diagind(Db)] .= real(D)

    # compute eigenvectors for real block diagonal eigenvalues
    U = zeros(eltype(D), n, n)
    U[diagind(U)] .= 1.0

    # transform complex eigvals to real blockdiag form
    for (k,j) in zip(k,j)
        Db[j, k] = imag(D[j]) # put imaginary parts in blocks 
        Db[k, j] = imag(D[k])

        U[j, j] = 0.5im
        U[j, k] = 0.5
        U[k, j] = -0.5im
        U[k, k] = 0.5
    end
    Vb = real(V*U)

    return Db, Vb
end

"""
    sysm, T, E = modal_form(sys; C1 = false)

Bring `sys` to modal form.

The modal form is characterized by being tridiagonal with the real values of eigenvalues of `A` on the main diagonal and the complex parts on the first sub and super diagonals. `T` is the similarity transform applied to the system such that 
```julia
sysm ≈ similarity_transform(sys, T)
```

If `C1`, then an additional convention for SISO systems is used, that the `C`-matrix coefficient of real eigenvalues is 1. If `C1 = false`, the `B` and `C` coefficients are chosen in a balanced fashion.

`E` is an eigen factorization of `A`.

See also [`hess_form`](@ref) and [`schur_form`](@ref)
"""
function modal_form(sys; C1 = false)
    Ab,T,E = blockdiagonalize(sys.A)
    Ty = eltype(Ab)
    # Calling similarity_transform looks like a detour, but this implementation allows modal_form to work with any AbstractStateSpace which implements a custom method for similarity transform
    sysm = similarity_transform(sys, T)
    sysm.A .= Ab # sysm.A should already be Ab after similarity_transform, but Ab has less numerical noise
    if ControlSystemsBase.issiso(sysm)
        # This enforces a convention: the C matrix entry for the first component in each mode is positive. This allows SISO systems on modal form to be interpolated in a meaningful way by interpolating their coefficients. 
        # Ref: "New Metrics Between Rational Spectra and their Connection to Optimal Transport" , Bagge Carlson,  Chitre
        ci = complex_indices(sysm.A)
        flips = ones(Ty, sysm.nx)
        for i in ci
            if sysm.C[1, i] < 0
                flips[i] = -1
                flips[i .+ 1] = -1
            end
        end
        ri = real_indices(sysm.A)
        for i in ri
            c = sysm.C[1, i]
            if C1
                if c != 0
                    flips[i] /= c
                end
            else
                b = sysm.B[i, 1]
                flips[i] *= sqrt(abs(b))/(sqrt(abs(c)) + eps(b))
            end
        end
        T2 = diagm(flips)
        sysm = similarity_transform(sysm, T2)
        T = T*T2
        sysm.A .= Ab # Ab unchanged by diagonal T
    end
    sysm, T, E
end


"""
    nonlinear_pem(
        d::IdData,
        discrete_dynamics,
        measurement,
        p0,
        x0,
        R1,
        R2,
        nu;
        optimizer = LevenbergMarquardt(),
        λ = 1.0,
        optimize_x0 = true,
        kwargs...,
    )

Nonlinear Prediction-Error Method (PEM).

This method attempts to find the optimal vector of parameters, ``p``, and the initial condition ``x_0``, that minimizes the sum of squared one-step prediction errors. The prediction is performed using an Unscented Kalman Filter (UKF) and the optimization is performed using a Gauss-Newton method. 

!!! info "Requires LeastSquaresOptim.jl"
    This function is available only if LeastSquaresOptim.jl is manually installed and loaded by the user.

# Arguments:
- `d`: Identification data
- `discrete_dynamics`: A dynamics function `(xₖ, uₖ, p, t) -> x(k+1)` that takes the current state `x`, input `u`, parameters `p`, and time `t` and returns the next state `x(k+1)`.
- `measurement`: The measurement / output function of the nonlinear system `(xₖ, uₖ, p, t) -> yₖ`
- `p0`: The initial guess for the parameter vector
- `x0`: The initial guess for the initial condition
- `R1`: Dynamics noise covariance matrix (increasing this makes the algorithm trust the model less)
- `R2`: Measurement noise covariance matrix (increasing this makes the algorithm trust the measurements less)
- `nu`: Number of inputs to the system
- `optimizer`: Any optimizer from [LeastSquaresOptim](https://github.com/matthieugomez/LeastSquaresOptim.jl)
- `λ`: A weighting factor to minimize `dot(e, λ, e`). A commonly used metric is `λ = Diagonal(1 ./ (mag.^2))`, where `mag` is a vector of the "typical magnitude" of each output. Internally, the square root of `W = sqrt(λ)` is calculated so that the residuals stored in `res` are `W*e`.
- `γ`: A regularization parameter that penalizes deviation from the initial guess. If `optimize_x0` is `true`, this is either a scalar, or a vector of length(p0) + length(x0). If `optimize_x0` is `false`, this is instead a scalar or a vector of length(p0). The penalty used is `γ.^2 .* (p - p0)`, so to perform MAP estimation, set `γ = 1 ./ sqrt.(diag(Σ))` where `Σ` is the (diagonal) covariance matrix of the prior distribution over parameters (and state if `optimize_x0`).
- `optimize_x0`: Whether to optimize the initial condition `x0` or not. If `false`, the initial condition is fixed to the value of `x0` and the optimization is performed only on the parameters `p`.

The inner optimizer accepts a number of keyword arguments:
- `lower`: Lower bounds for the parameters and initial condition (if optimized). If `x0` is optimized, this is a vector with layout `[lower_p; lower_x0]`.
- `upper`: Upper bounds for the parameters and initial condition (if optimized). If `x0` is optimized, this is a vector with layout `[upper_p; upper_x0]`.
- `x_tol = 1e-8`
- `f_tol = 1e-8`
- `g_tol = 1e-8`
- `iterations = 1_000`
- `Δ = 10.0`
- `store_trace = false`

See [Identification of nonlinear models](https://baggepinnen.github.io/ControlSystemIdentification.jl/dev/nonlinear/) for more details.


!!! warning "Experimental"
    This function is considered experimental and may change in the future without respecting semantic versioning. This implementation also lacks a number of features associated with good nonlinear PEM implementations, such as support for multiple datasets.
"""
function nonlinear_pem end

# ==============================================================================
## Structured PEM
# ==============================================================================
using ChainRules
using ForwardDiffChainRules
@ForwardDiff_frule LinearAlgebra.exp!(x1::AbstractMatrix{<:ForwardDiff.Dual}) true

function inner_constructor(p, constructor, Ts, method)
    sys = constructor(p)
    if iscontinuous(sys)
        return c2d(sys, Ts, method), p.K, p.x0
    end
    return sys, p.K, p.x0
end

function inner_regularizer(regularizer, p, P, simres)
    if hasmethod(regularizer, typeof((p, P, simres)))
        regularizer(p, P, simres)
    else
        regularizer(p, P)
    end
end

"""
    structured_pem(
        d,
        nx;
        focus = :prediction,
        p0,
        x0 = nothing,
        K0 = focus == :prediction ? zeros(nx, d.ny) : zeros(0,0),
        constructor,
        h = 1,
        metric::F = abs2,
        regularizer::RE = (p, P, simresult) -> 0,
        optimizer = BFGS(
            # alphaguess = LineSearches.InitialStatic(alpha = 0.95),
            linesearch = LineSearches.BackTracking(),
        ),
        store_trace = true,
        show_trace = true,
        show_every = 50,
        iterations = 10000,
        allow_f_increases = false,
        time_limit = 100,
        x_tol = 0,
        f_abstol = 1e-16,
        g_tol = 1e-12,
        f_calls_limit = 0,
        g_calls_limit = 0,
    )

Linear gray-box model identification using the prediction-error method (PEM).

This function differs from [`newpem`](@ref) in that here, the user controls the structure of the estimated model, while in `newpem` a generic black-box structure is used.

The user provides the function `constructor(p)` that constructs the model from the parameter vector `p`. This function must return a statespace system. `p0` is the corresponding initial guess for the parameters. `K0` is an initial guess for the observer gain (only used if `focus = :prediciton`) and `x0` is the initial guess for the initial condition (estimated automatically if not provided).
    
For other options, see [`newpem`](@ref).
"""
function structured_pem(
    d,
    nx;
    focus = :prediction,
    p0,
    x0 = nothing,
    K0 = focus == :prediction ? 1e-10randn(nx, d.ny) : zeros(0,0), # Small random value used to not suffer loss of state dimension in observer_predictor when K0 is zero
    constructor,
    h = 1,
    metric::F = abs2,
    regularizer::RE = (p, P) -> 0,
    optimizer = BFGS(
        # alphaguess = LineSearches.InitialStatic(alpha = 0.95),
        linesearch = LineSearches.BackTracking(),
    ),
    method = :zoh,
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
) where {F, RE}
    T = promote_type(eltype(d.y), eltype(p0))
    nu = d.nu
    ny = d.ny
    pred = focus === :prediction
    pd = predictiondata(d)
    sys0 = constructor(p0)
    isdiscrete(sys0) || (sys0 = c2d(sys0, d.Ts))
    if x0 === nothing
        x0i::Vector{T} = if h == 1 || focus === :simulation
            T.(estimate_x0(sys0, d, min(length(d), 10nx)))
        else
            T.(estimate_x0(prediction_error_filter(PredictionStateSpace(sys0, K0, 0, 0); h), pd, min(length(pd), 10nx)))
        end
    else
        length(x0) == nx || throw(ArgumentError("x0 must have length $nx"))
        x0i = x0
    end
    p0ca = ComponentArray(p = p0, K = T.(K0), x0 = x0i)
    function predloss(p)
        sysi, Ki, x0 = inner_constructor(p, constructor, d.Ts, method)
        syso = PredictionStateSpace(sysi, Ki, 0, 0)
        Pyh = ControlSystemsBase.observer_predictor(syso; h)
        simres = lsim(Pyh, pd; x0=Vector(x0))
        yh = simres.y
        yh .= metric.(yh .- d.y)
        c1 = sum(yh)
        c1 + inner_regularizer(regularizer, p, syso, simres)
    end
    function simloss(p)
        syssim, _, x0 = inner_constructor(p, constructor, d.Ts, method)
        simres = lsim(syssim, d; x0)
        y = simres.y
        y .= metric.(y .- d.y)
        sum(y) + inner_regularizer(regularizer, p, syssim, simres)
    end
    function simresiduals(p)
        syssim, _, x0 = inner_constructor(p, constructor, d.Ts, method)
        simres = lsim(syssim, d; x0)
        vec(simres.y .- d.y)
    end
    function predresiduals(p)
        sysi, Ki, x0 = inner_constructor(p, constructor, d.Ts, method)
        syso = PredictionStateSpace(sysi, Ki, 0, 0)
        Pyh = ControlSystemsBase.observer_predictor(syso; h)
        simres = lsim(Pyh, pd; x0=Vector(x0))
        vec(simres.y .- d.y[:, 1:size(simres.y, 2)])
    end
    res = Optim.optimize(
        pred ? predloss : simloss,
        p0ca,
        optimizer,
        Optim.Options(;
            store_trace, show_trace, show_every, iterations, allow_f_increases,
            time_limit, x_abstol, f_abstol, g_tol, f_calls_limit, g_calls_limit);
        autodiff = AutoForwardDiff(),
    )
    sys_opt, K_opt, x0_opt = inner_constructor(res.minimizer, constructor, d.Ts, method)
    K_ret = pred ? K_opt : zeros(T, nx, ny)
    sysp_opt = PredictionStateSpace(
        sys_opt,
        K_ret,
        zeros(T, nx, nx),
        zeros(T, ny, ny),
        zeros(T, nx, ny),
    )
    pred && !isstable(observer_predictor(sysp_opt)) && @warn("Estimated predictor dynamics A-KC is unstable")
    function Λ()
        residuals = pred ? predresiduals : simresiduals
        resid = residuals(res.minimizer)
        J = ForwardDiff.jacobian(residuals, res.minimizer)
        Tn = length(resid) ÷ ny
        npar = length(res.minimizer)
        Σout = vec(sum(abs2, reshape(resid, ny, Tn), dims=2)) ./ (Tn - npar)
        inds = range(1, step=ny, length=Tn)
        for i = 1:ny
            @views J[inds, :] ./= sqrt(Σout[i])
            inds = inds .+ 1
        end
        Symmetric(J' * J)
    end
    ax = ComponentArrays.getaxes(res.minimizer)
    (; sys=sysp_opt, x0=x0_opt, res, Λ, constructor=p->inner_constructor(ComponentArray(p, ax), constructor, d.Ts, method))
end
