

# Validation
A number of functions are made available to assist in validation of the estimated models. We illustrate by an example

Generate some test data:
```@example validation
using ControlSystemIdentification, ControlSystemsBase, Random
using ControlSystemIdentification: newpem
using DisplayAs # hide
Random.seed!(1)
T          = 200
nx         = 2
nu         = 1
ny         = 1
x0         = randn(nx)
σy         = 0.5
sim(sys,u) = lsim(sys, u, 1:T)[1]
sys        = tf(1, [1, 2*0.1, 0.1])
sysn       = tf(σy, [1, 2*0.1, 0.3])
# Training data
u          = randn(nu,T)
y          = sim(sys, u)
yn         = y + sim(sysn, randn(size(u)))
dn         = iddata(yn, u, 1)
# Validation data
uv         = randn(nu, T)
yv         = sim(sys, uv)
ynv        = yv + sim(sysn, randn(size(uv)))
dv         = iddata(yv, uv, 1)
dnv        = iddata(ynv, uv, 1)
```
We then fit a couple of models
```@example validation
res = [newpem(dn, nx, focus=:prediction, uncertainty=Val(true), nparticles=100, show_trace=false) for nx = [2,3,4]];
nothing # hide
```
With `uncertainty = Val(true)`, each result contains, in addition to the estimated model `sys`, a model `sysp` whose parameters are [MonteCarloMeasurements.jl](https://github.com/baggepinnen/MonteCarloMeasurements.jl) `Particles` drawn from the asymptotic distribution of the estimate, see [Uncertainty estimates for `newpem`](@ref).

After fitting the models, we validate the results using the validation data and the functions `simplot` and `predplot` (cf. Matlab sys.id's `compare`). The magnitudes of the frequency responses of the system and noise models are computed for each particle with `bodev`, and the plot recipe of MonteCarloMeasurements shows their distribution together with the frequency responses of the nominal models. The noise model `innovation_form(sys)` has unit gain at high frequencies and is scaled by the standard deviation ``\sqrt{R}`` of the innovations, so that its magnitude is comparable to that of the true noise filter, which is driven by white noise of unit variance. The true system and noise filter are discretized with a zero-order hold, as in the simulation of the data:
```@example validation
using Plots, MonteCarloMeasurements
gr(fmt=:png) # hide
ω   = exp10.(range(-2, stop=log10(pi), length=150))
fig = plot(layout=4, size=(1000,700))
for (i, r) in enumerate(res)
    simplot!( r.sys, dnv, r.x0; sp=1, ploty=false)
    predplot!(r.sys, dnv, r.x0; sp=2, ploty=false)
    # The pivoting in freqresp compares numbers, and balancing is not defined for Particles
    magp = vec(@unsafe bodev(r.sysp, ω; balance=false)[1])
    magn = vec(@unsafe bodev(innovation_form(r.sysp), ω; balance=false)[1])
    bodeplot!(r.sys, ω; balance=false, plotphase=false, sp=3, c=i, lab="nx = $(r.sys.nx)")
    bodeplot!(innovation_form(r.sys)*sqrt(r.sys.R[1]), ω; balance=false, plotphase=false, sp=4, c=i, lab="nx = $(r.sys.nx)")
    plot!(ω, magp; sp=3, c=i, lab="")
    plot!(ω, magn .* sqrt(r.sys.R[1]); sp=4, c=i, lab="")
end
plot!(dnv.y' .* [1 1], lab="y", l=(:dash, :black), sp=[1 2])
bodeplot!(c2d(ss(sys), 1),  ω, balance=false, plotphase=false, subplot=3, lab="True", l=(:black, :dash), legend = :bottomleft, title="System model")
bodeplot!(c2d(ss(sysn), 1), ω, balance=false, plotphase=false, subplot=4, lab="True", l=(:black, :dash), legend = :bottomleft, title="Noise model")
DisplayAs.PNG(current()) # hide
```

In the figure, simulation output is compared to the true model on the top left and prediction on top right. The system models and noise models are visualized in the bottom plots. All models capture the system dynamics reasonably well, and the uncertainty of the system models is small. The noise models are considerably more uncertain.
The true system has 4 poles (two in the process and two in the noise process) but a simpler model may sometimes work better.


Prediction models may also be evaluated using a `h`-step prediction, here `h` is short for "horizon".
```@example validation
figh = plot()
for i in eachindex(res)
    sysh, x0h, opt = res[i]
    predplot!(sysh, dnv, x0h, ploty=false, h=5)
end
plot!(dnv.y', lab="y", l=(:dash, :black))
figh
```
It's generally a good idea to validate estimated model with a prediction horizon larger than one, in particular, it may be valuable to verify the performance for a prediction horizon that corresponds roughly to the dominant time constant of the process.


See also [`simulate`](@ref), [`predplot`](@ref), [`simplot`](@ref), [`coherenceplot`](@ref)



## Different length predictors
When the prediction horizon gets longer, the mapping from $u \rightarrow ŷ$ approaches that of the simulation system, while the mapping $y \rightarrow ŷ$ gets smaller and smaller.
```@example validation
using LinearAlgebra
G   = c2d(DemoSystems.resonant(), 0.1)
K   = kalman(G, I(G.nx), I(G.ny))
sys = add_input(G, K, I(G.ny)) # Form an innovation model with inputs u and e

T = 10000
u = randn(G.nu, T)
e = 0.1randn(G.ny, T)
y = lsim(sys, [u; e]).y
d = iddata(y, u, G.Ts)
Gh,_ = newpem(d, G.nx, zeroD=true)

# Create predictors with different horizons
p1   = observer_predictor(Gh)
p2   = observer_predictor(Gh, h=2)
p10  = observer_predictor(Gh, h=10)
p100 = observer_predictor(Gh, h=100)

bodeplot([p1, p2, p10, p100], plotphase=false, lab=["1" "" "2" "" "10" "" "100" ""])
bodeplot!(sys, ticks=:default, plotphase=false, l=(:black, :dash), lab=["sim" ""], title=["From u" "From y"])
```

The prediction error as a function of prediction horizon approaches the simulation error.
```@example validation
using Statistics
hs = [1:40; 45:5:80]
perrs = map(hs) do h
    yh = predict(Gh, d; h)
    ControlSystemIdentification.rms(d.y - yh) |> mean
end
serr = ControlSystemIdentification.rms(d.y - simulate(Gh, d)) |> mean

plot(hs, perrs, lab="Prediction errors", xlabel="Horizon", ylabel="RMS error")
hline!([serr], lab="Simulation error", l=:dash, legend=:bottomright, ylims=(0, Inf))
```

## Validation API

- [`predplot`](@ref)
- [`simplot`](@ref)
- [`coherenceplot`](@ref)
- [`autocorplot`](@ref)
- [`crosscorplot`](@ref)
- [`modelfit`](@ref)
- [`ControlSystemIdentification.rms`](@ref)
- [`ControlSystemIdentification.mse`](@ref)
- [`ControlSystemIdentification.sse`](@ref)

```@docs
ControlSystemIdentification.predict
ControlSystemIdentification.simulate
ControlSystemIdentification.sse
ControlSystemIdentification.mse
ControlSystemIdentification.rms
ControlSystemIdentification.fpe
ControlSystemIdentification.aic
```


## Video tutorials

Relevant video tutorials are available here:



```@raw html
<iframe style="height: 315px; width: 560px" src="https://www.youtube.com/embed/MhTgXMn0bbo?si=DFHmktW9NnRt1aiw" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
```
```@raw html
<iframe style="height: 315px; width: 560px" src="https://www.youtube.com/embed/l9oJKxKivW8?si=sZ_MzxmV0TPE4SzB" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
```