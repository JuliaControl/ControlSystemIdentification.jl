# Statespace model estimation

This page documents the facilities available for estimating linear statespace models with inputs on the form
```math
\begin{aligned}
x^+ &= Ax + Bu + Ke\\
y &= Cx + Du + e
\end{aligned}
```

This package estimates models in discrete time, but they may be converted to continuous-time models using the function [`d2c`](https://juliacontrol.github.io/ControlSystems.jl/stable/lib/synthesis/#ControlSystemsBase.d2c) from [ControlSystemsBase.jl](https://github.com/JuliaControl/ControlSystems.jl).

There exist several methods for identification of statespace models, [`subspaceid`](@ref), [`n4sid`](@ref), [`newpem`](@ref), [`structured_pem`](@ref) and [`era`](@ref). [`subspaceid`](@ref) is the most comprehensive algorithm for subspace-based identification whereas [`n4sid`](@ref) is an older implementation. [`newpem`](@ref) solves the prediction-error problem using an iterative optimization method (from Optim.jl) and is generally slightly more accurate but also more computationally expensive. While `newpem` estimates an unstructured model (black box), [`structured_pem`](@ref) allows you to estimate a statespace model with a predefined structure (gray box). If unsure which method to use, try [`subspaceid`](@ref) first (unless the data comes from closed-loop operation, use [`newpem`](@ref) in this case).

## Subspace-based identification using `n4sid` and `subspaceid`
In this example we will estimate a statespace model using the [`subspaceid`](@ref) method. This function returns an object of type [`N4SIDStateSpace`](@ref) where the model is accessed as `sys.sys`.
```@example ss
using ControlSystemIdentification, ControlSystemsBase, Plots
using DisplayAs # hide
gr(fmt=:png) # hide
Ts = 0.1
G  = c2d(DemoSystems.resonant(), Ts)
u  = randn(1,1000)
y  = lsim(G,u).y
y .+= 0.01 .* randn.() # add measurement noise
d  = iddata(y,u,Ts)
sys = subspaceid(d, :auto; verbose=false, zeroD=true)

# or use a robust version of svd if y has outliers or missing values
# using TotalLeastSquares
# sys = n4sid(d, :auto; verbose=false, svd=x->rpca(x)[3])
bodeplot([G, sys.sys], lab=["True" "" "subspace" ""])
```
[`N4SIDStateSpace`](@ref) is a subtype of `AbstractPredictionStateSpace`, a statespace object that contains an observer gain matrix `sys.K` (Kalman filter) as well as estimated covariance matrices etc.

Using the function [`n4sid`](@ref) instead, we have
```@example ss
sys2 = n4sid(d, :auto; verbose=false, zeroD=true)
bodeplot!(sys2.sys, lab=["n4sid" ""])
```

[`subspaceid`](@ref) allows you to choose the weighting between `:MOESP, :CVA, :N4SID, :IVM` and is generally preferred over [`n4sid`](@ref).

Both functions allow you to choose which functions are used for least-squares estimates and computing the SVD, allowing e.g., robust estimators for resistance against outliers etc.

### Tuning the model fit
The subspace-based estimation algorithms have a number of parameters that can be tuned if the initial model fit is not satisfactory.
- `focus` determines the focus of the model fit. The default is `:prediction` which minimizes the prediction error. If this choice produces an unstable model for a stable system, or the simmulation performance is poor, `focus = :simulation` may be a better choice.
- There are several horizon parameters that can be tuned. The keyword argument `r` selects the prediction horizon, this has to be greater than the model order, see [Choice of horizons](@ref) for the default. `s1` and `s2` control the past horizons for the output and input, respectively. The default is `s1 = s2 = r`. Past horizons can only be tuned for `subspaceid`.
- *(Advanced)* The method used to compute the svd as well as performing least-squares fitting can be changed using the keywords `svd, Aestimator, Bestimator`.
- `zeroD` allows you to force the estimated ``D`` matrix to be zero (a strictly proper model).
- It is possible to select the weight type `W`, choose between `:MOESP, :CVA, :N4SID, :IVM`. The default is `:MOESP`.


### Choice of horizons
The prediction horizon `r` and the past horizons `s1` and `s2` determine the number of rows of the data matrices. Horizons that are short compared with the memory of the optimal predictor bias the estimated noise model, in particular for systems with lightly damped poles, while long horizons increase the variance of the estimate, in particular for systems with several inputs and outputs and for short data sets. If `nx` is an integer, the default horizon `r = s1 = s2` is computed by [`ControlSystemIdentification.subspace_horizon`](@ref) from the lag order of a VARX model selected by AIC.
```@docs
ControlSystemIdentification.subspace_horizon
ControlSystemIdentification.varx_aic_lag
```

See the docstrings of [`subspaceid`](@ref) and [`n4sid`](@ref) for additional arguments and more details.

## Closed-loop data: PBSID
The standard subspace methods are biased when the input is computed by output feedback. The predictor-based method [`pbsid`](@ref) (PBSIDopt) estimates a one-step VARX predictor, from which the state sequence is reconstructed, and is consistent also for closed-loop data, provided that the data is sufficiently exciting. If the controller feeds back the measured output without delay, the plant must be assumed strictly proper, `zeroD = true`. An estimate obtained with `pbsid` can be used as the initial estimate `sys0` of [`newpem`](@ref). The default horizons are computed by
```@docs
ControlSystemIdentification.pbsid_horizons
ControlSystemIdentification.pbsid_full_rank_lag
```
See the example [Closed-loop identification](@ref) for a comparison with other methods.

## ERA and OKID
The "Eigenvalue realization algorithm" and "Observer Kalman identification" algorithms are available as [`era`](@ref) and [`okid`](@ref). If `era` is called with a data object, `okid` is automatically used internally to produce the Markov parameters to the ERA algorithm.
```@example ss
sys3 = era(d, 2) # era has a lot of parameters that may require tuning
bodeplot!(sys3, lab=["ERA" ""])
```

### Using multiple datasets
ERA/OKID supports the use of multiple datasets to improve the estimation accuracy. Below, we show how to perform this manually
```@example ss
using ControlSystemIdentification, ControlSystemsBase, Plots, Statistics
gr(fmt=:png) # hide
Ts = 0.1
G = c2d(tf(1, [1,1,1]), Ts) # True system

# Create several "experiments"
ds = map(1:5) do i
    u = randn(1, 1000)
    y, t, x = lsim(G, u)
    yn = y + 0.2randn(size(y))
    iddata(yn, u, Ts)
end

Ys = okid.(ds, 2, round(Int, 10/Ts), smooth=true, λ=1)    # Estimate impulse response for each experiment
Y = mean(Ys)                            # Average all impulse responses

imp = impulse(G, 10)
f1 = plot(imp, lab="True", l=5)
plot!(imp.t, vec.(Ys), lab="Individual estimates", title="Impulse-response estimates")
plot!(imp.t, vec(Y), l=(3, :black), lab="Mean")

models = era.(Ys, Ts, 2, 50, 50)    # estimate models based on individual experiments
meanmodel = era(Y, Ts, 2, 50, 50)   # estimate model based on mean impulse response

f2 = bodeplot([G, meanmodel], lab=["True" "" "Combined estimate" ""], l=2)
bodeplot!(models, lab="Individual estimates", c=:black, alpha=0.5, legend=:bottomleft)

plot(f1, f2)
DisplayAs.PNG(current()) # hide
```

The procedure shown above is equivalent to calling [`era`](@ref) directly with a vector of data sets, in which case the averaging of the impulse responses is done internally.
```@example ss
era(ds, 2, 50, 50, round(Int, 10/Ts), p=1, λ=1, smooth=true) # Should be identical to meanmodel above
```




## Uncertainty estimates for `subspaceid`
With the keyword argument `uncertainty = Val(true)`, [`subspaceid`](@ref) additionally returns a model whose matrices have [MonteCarloMeasurements.jl](https://github.com/baggepinnen/MonteCarloMeasurements.jl) `Particles` entries. Each particle is a model estimated from data simulated with the estimated model and resampled innovations (residual bootstrap). Computations with the uncertain model are performed for each particle, see [Uncertainty modeling in RobustAndOptimalControl.jl](https://juliacontrol.github.io/RobustAndOptimalControl.jl/dev/uncertainty/) for the available analysis methods. The particles are estimated independently and are expressed in different state bases, so only quantities that do not depend on the state basis, such as frequency responses, poles and simulated responses, are meaningful.
```@example ss
using MonteCarloMeasurements
Ts = 0.1
G = c2d(DemoSystems.resonant(), Ts)
u2 = randn(1, 2000)
y2 = lsim(G, u2).y .+ 0.2 .* randn.()
d2 = iddata(y2, u2, Ts)
sysu, sysp = subspaceid(d2, G.nx; zeroD = true, uncertainty = Val(true), nboot = 100)
w = exp10.(range(-1, log10(pi/Ts), length = 200))
magp = @unsafe bodev(sysp, w; balance = false)[1] # the pivoting in freqresp compares numbers, balancing is not defined for Particles
mcplot(w, magp, xscale = :log10, yscale = :log10, alpha = 0.1, xlabel = "Frequency [rad/s]", ylabel = "Magnitude", lab = "")
plot!(w, bodev(G, w)[1], lab = "True", c = :black)
plot!(w, bodev(sysu, w)[1], lab = "Estimate", c = :red, ls = :dash)
```
Comparisons of `Particles`, such as `isstable(sysp)`, use the mean of the particles when unsafe comparisons are enabled and do not reflect the individual models. Properties of the individual models are evaluated on the models extracted with `MonteCarloMeasurements.vecindex`, for example the fraction of stable models:
```@example ss
using MonteCarloMeasurements: vecindex, nparticles
models = [ss(vecindex.(sysp.A, i), vecindex.(sysp.B, i), vecindex.(sysp.C, i), vecindex.(sysp.D, i), sysp.Ts) for i in 1:nparticles(sysp.A[1])]
count(isstable, models) / length(models)
```

## Prediction-error method (PEM)

The prediction-error method is a simple but powerful algorithm for identification of discrete-time LTI systems on state-space form:
```math
\begin{aligned}
x' &= Ax + Bu + Ke \\
y  &= Cx + Du + e
\end{aligned}
```
The user can choose to minimize either prediction errors or simulation errors, with arbitrary metrics, i.e., not limited to squared errors.

The result of the identification with [`newpem`](@ref) is a custom type with extra fields for the identified Kalman gain and noise covariance matrices.

Three distinct flavors of PEM exist in this package:
- [`newpem`](@ref): Linear black-box model estimation (unstructured models)
- [`structured_pem`](@ref): Linear structured model estimation (user-defined structure/gray box)
- [`ControlSystemIdentification.nonlinear_pem`](@ref): Nonlinear gray-box model estimation (e.g., ODE parameter estimation)


### Usage example
Below, we generate a system and simulate it forward in time. We then try to estimate a model based on the input and output sequences using the function [`newpem`](@ref).
```@example ss
using ControlSystemIdentification, ControlSystemsBase, Random, LinearAlgebra
using ControlSystemIdentification: newpem
sys = c2d(tf(1, [1, 0.5, 1]) * tf(1, [1, 1]), 0.1)

Random.seed!(1)
T   = 1000                      # Number of time steps
nx  = 3                         # Number of poles in the true system
nu  = 1                         # Number of inputs
x0  = randn(nx)                 # Initial state
sim(sys,u,x0=x0) = lsim(ss(sys), u, x0=x0).y # Helper function
u   = randn(nu,T)               # Generate random input
y   = sim(sys, u, x0)           # Simulate system
y .+= 0.01 .* randn.()          # Add some measurement noise
d   = iddata(y,u,0.1)

sysh,opt = newpem(d, nx, focus=:prediction) # Estimate model

yh = predict(sysh, d) # Predict using estimated model
predplot(sysh, d)     # Plot prediction and true output
```

See the [example notebooks](https://github.com/JuliaControl/ControlExamples.jl/blob/master/identification_statespace.ipynb) for more plots as well as several examples in the example section of this documentation.

### Arguments
The algorithm has several options:
- The optimization is by default started with an initial guess provided by [`subspaceid`](@ref), but this can be overridden by providing an initial guess to [`newpem`](@ref) using the keyword argument `sys0`.
- `focus` determines the focus of the model fit. The default is `:prediction` which minimizes the prediction error. If this choice produces an unstable model for a stable system, or the simulation performance is poor, `focus = :simulation` may be a better choice.
- A regularizer may be provided using the keyword argument `regularizer`.
- A stable model may be enforced using `stable = true`.
- The ``D`` matrix may be forced to be zero using `zeroD = true`.
- With multiple outputs, the default criterion weights all outputs equally. `weighting = :ml` instead computes the Gaussian maximum-likelihood estimate with unknown innovation covariance, which minimizes ``\log\det`` of the sample covariance of the prediction errors and weights the outputs according to their noise levels and correlation. The estimate is computed by refitting with the prediction errors whitened by their sample covariance from the previous fit.
- A trade-off between prediction and simulation performance can be achieved by optimizing the ``h``-step prediction error. The default is ``h=1`` which corresponds to the standard prediction error. This can be changed using the keyword argument `h`. A large value of `h` will make the optimization problem computationally expensive to solve.

See the docstring of [`newpem`](@ref) for additional arguments and more details.

### Uncertainty estimates for `newpem`
With the keyword argument `uncertainty = Val(true)`, [`newpem`](@ref) additionally returns a model `sysp` whose matrices have `Particles` entries drawn from the asymptotic normal distribution of the prediction-error estimate. For a single output, the covariance of this distribution is the inverse of the information matrix ``\sum_t ψ_t Λ^{-1} ψ_t^T``, where ``ψ_t`` is the gradient of the one-step prediction error with respect to the parameters and ``Λ`` is the covariance of the prediction errors, evaluated at the optimum; for multiple outputs, a sandwich covariance accounts for the unweighted criterion that `newpem` minimizes. The inverse is formed after the directions of the similarity transformations, along which the prediction errors do not change, are removed and the initial state is eliminated as a nuisance parameter, see the docstring of [`newpem`](@ref). All particles are perturbations of the parameter vector of the nominal model (of the unstabilized optimum if `stable` reflects unstable poles of the estimate) and are therefore expressed in the state basis of the nominal model, in contrast to the bootstrap models of [`subspaceid`](@ref). The example below uses the data set `d2` from the `subspaceid` example above.
```@example ss
res = newpem(d2, G.nx; show_trace = false, uncertainty = Val(true), nparticles = 100)
magp = @unsafe bodev(res.sysp, w; balance = false)[1]
mcplot(w, magp, xscale = :log10, yscale = :log10, alpha = 0.1, xlabel = "Frequency [rad/s]", ylabel = "Magnitude", lab = "")
plot!(w, bodev(G, w)[1], lab = "True", c = :black)
plot!(w, bodev(res.sys, w)[1], lab = "Estimate", c = :red, ls = :dash)
```
The asymptotic distribution assumes that the model structure contains the system that generated the data and requires `focus = :prediction`, `h = 1` and the quadratic criterion `metric = abs2`.


### Internals
Internally, [Optim.jl](https://github.com/JuliaNLSolvers/Optim.jl) is used to optimize the system parameters, using automatic differentiation to calculate gradients (and Hessians where applicable). Optim solver options can be controlled by passing keyword arguments to [`newpem`](@ref), and by passing a manually constructed solver object. The default solver is [`BFGS()`](http://julianlsolvers.github.io/Optim.jl/stable/#algo/lbfgs/)

## Gray-box identification
For estimation of linear or nonlinear models with _fixed structure_, see [`structured_pem`](@ref) (linear) and [`ControlSystemIdentification.nonlinear_pem`](@ref).


## Filtering, prediction and simulation

When you **estimate** models, you can sometimes select the "focus" of the estimation, to either focus on `:prediciton` performance or `:simulation` performance. Simulation tends to require accurate low-frequency properties, especially for integrating systems, whereas prediction favors an accurate model for higher frequencies. If there are significant input disturbances affecting the system, or if the system is unstable, prediction focus is generally preferred.

When you **validate** the estimated models, you can simulate them using `lsim` from ControlSystemsBase.jl or using [`simulate`](@ref). You may also convert the model to a `KalmanFilter` from [LowLevelParticleFilters.jl](https://github.com/baggepinnen/LowLevelParticleFilters.jl) by calling `KalmanFilter(sys)`, after which you can perform filtering and smoothing etc. with the utilities provided for a `KalmanFilter`.

Furthermore, we have the utility functions below
- [`predict`](@ref)`(sys, d, x0=zeros; h=1)`: Form predictions using estimated `sys`, this essentially runs a stationary Kalman filter. `h` denotes the prediction horizon.
- [`simulate`](@ref)`(sys, u, x0=zeros)`: Simulate the system using input `u`. The noise model and Kalman gain does not have any influence on the simulated output.
- [`observer_predictor`](@ref): Extract the predictor model from the estimated system (`ss(A-KC,[B K],C,D)`).
- [`observer_controller`](@ref)
- [`prediction_error`](@ref)
- [`prediction_error_filter`](@ref)
- [`predictiondata`](@ref)
- [`noise_model`](@ref)

## Code generation
To generate C-code for, e.g., simulating a system, see [SymbolicControlSystems.jl](https://github.com/JuliaControl/SymbolicControlSystems.jl).

## Statespace API

```@index
Pages   = ["ss.md"]
```

```@docs
ControlSystemIdentification.newpem
ControlSystemIdentification.structured_pem
ControlSystemIdentification.subspaceid
ControlSystemIdentification.n4sid
ControlSystemIdentification.era
ControlSystemIdentification.okid
ControlSystemIdentification.predictiondata
ControlSystemIdentification.observer_predictor
ControlSystemIdentification.observer_controller
ControlSystemIdentification.prediction_error
ControlSystemIdentification.prediction_error_filter
ControlSystemIdentification.noise_model
```

## Video tutorials
Video tutorials performing statespace estimation are available here:

```@raw html
<iframe style="height: 315px; width: 560px" src="https://www.youtube.com/embed/LEZL7UjS2sY?si=u19Q1iIveG6Per3W" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
```

```@raw html
<iframe style="height: 315px; width: 560px" src="https://www.youtube.com/embed/4fzElP1xeAw?si=bAhIljvyuTHg32H8" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
```

```@raw html
<iframe style="height: 315px; width: 560px" src="https://www.youtube.com/embed/z8o83UORuqQ" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
```