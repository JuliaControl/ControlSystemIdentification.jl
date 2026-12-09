# Closed-loop identification
This example will investigate how different identification algorithms perform on closed-loop data, i.e., when the input to the system is produced by a controller using output feedback.

We will consider a very simple system $G(z) = \dfrac{1}{z - 0.9}$ with colored output noise and various inputs formed by output feedback $u = -Ly + r(t)$, where $r$ will vary between the experiments.

It is well known that in the absence of $r$ and with a simple regulator, identifiability is poor, indeed, if
```math
y_{k+1} = a y_k + b u_k, \quad u_k = L y_k
```
we get the closed-loop system
```math
y_{k+1} = (a + bL)y_k
```
where we can not distinguish $a$ and $b$. The introduction of $r$ resolves this
```math
\begin{aligned}
y_{k+1} &= a y_k + b u_k \\
u_k &= L y_k + r \\
y_{k+1} &= (a + bL)y_k + b r_k
\end{aligned}
```
The very first experiment below will illustrate the problem when there is no excitation through $r$.

We start by defining a model of the true system, a function that simulates some data and adds colored output noise, as well as a function that estimates four different models and plots their frequency responses. We will consider four estimation methods
1. [`arx`](@ref), a prediction-error approach based on a least-squares estimate.
2. A subspace-based method [`subspaceid`](@ref), known to be biased in the presence of output feedback.
3. [`pbsid`](@ref), a predictor-based subspace method (PBSIDopt, Chiuso 2007) that estimates a one-step VARX predictor and is therefore applicable to closed-loop data.
4. The prediction-error method (PEM) [`newpem`](@ref)

The ARX, PBSID and PEM methods are consistent in the presence of output feedback, see [^Ljung], provided that the data is sufficiently exciting and that the model structure contains the true system, while the standard subspace-based method is not. (Note: the subspace-based method is used to form the initial guess for the iterative PEM algorithm)

The controller in these experiments feeds back the measured output without delay, so the input at time ``k`` is correlated with the noise at time ``k``. The plant is known to be strictly proper, and all methods are therefore restricted to ``D = 0``: ARX through its input delay, `newpem` by default, and `pbsid` through the keyword `zeroD = true`.

```@example closedloop
using ControlSystemsBase, ControlSystemIdentification, Plots, MonteCarloMeasurements, Random
gr(fmt=:png) # hide
Random.seed!(1)
G = tf(1, [1, -0.9], 1) # True system
w = exp10.(range(-2, log10(pi), length=200))

function generate_data(u; T)
    E = c2d(tf(1 / 100, [1, 0.01, 0.1]), 1) # Noise model for colored noise 
    e = lsim(E, randn(1, T)).y              # Noise realization
    function u_noise(x, t)
        y = x .+ e[t] # Add the measured noise to the state to simulate feedback of measurement noise
        u(y, t)
    end
    res = lsim(G, u_noise, 1:T, x0 = [1])
    d = iddata(res)
    d.y .+= e # Add the measurement noise to the output that is stored in the data object
    d
end

function estimate_and_plot(d, nx=1; title, focus=:prediction, uncertainty=true)
    Gh1 = arx(d, 1, 1)

    sys0, sys0p = subspaceid(d, nx; focus, uncertainty=Val(true), nboot=100)

    sys_pbsid = pbsid(d, nx; zeroD=true)

    res = ControlSystemIdentification.newpem(d, nx; sys0, focus, show_trace=false, uncertainty=Val(uncertainty), nparticles=100)

    figb = bodeplot(
        [G, Gh1, sys0.sys, sys_pbsid.sys, res.sys], w;
        ticks = :default,
        title,
        lab = ["True system" "ARX" "Subspace" "PBSID" "PEM"],
        plotphase = false,
    )
    if uncertainty
        # The pivoting in freqresp compares numbers, and balancing is not defined for Particles
        for (i, sysp) in ((3, sys0p), (5, res.sysp))
            magp = vec(@unsafe bodev(sysp, w; balance=false)[1])
            plot!(figb, w, magp; c=i, lab="")
        end
    end

    figd = plot(d)
    plot(figb, figd)
end
```

The subspace and PEM estimates are computed with `uncertainty = Val(true)`, and the frequency responses of their particles are shown as bands together with the frequency responses of the nominal estimates. The particles of [`subspaceid`](@ref) are obtained with a residual bootstrap, in which data are simulated with the estimated model and the recorded input, i.e., without the feedback, and the particles of [`newpem`](@ref) are drawn from the asymptotic distribution of the prediction-error estimate. Neither of the uncertainty estimates accounts for bias, such as the bias of the subspace-based method caused by the feedback. The asymptotic distribution of the PEM estimate further assumes that the model structure contains the system; the first-order models below do not contain the second-order noise dynamics, and the bands describe the variance of the estimates within the first-order model structure.

In the first experiment, we have **no reference excitation**. Since the input is $u = -Ly$ exactly, the recorded data are explained equally well by many models, for example by the static model $y = -u/L$, and $G$ is not identifiable. With a small amount of data ($T=80$), the estimates are accordingly far from the true system. The information matrix of the prediction-error estimate is singular, and [`newpem`](@ref) with `uncertainty = Val(true)` throws an error stating that the parameters are not locally identifiable. The residual bootstrap of [`subspaceid`](@ref) simulates data without the feedback, which are informative, and the resulting particles do not reflect the lack of identifiability. The uncertainty estimates are therefore omitted in this experiment.
```@example closedloop
L = 0.5 # Feedback gain u = -L*x
u = (x, t) -> -L * x
title = "-Lx"
estimate_and_plot(generate_data(u, T=80), title=title*",  T=80", uncertainty=false)
```

with a larger amount of data $T=8000$, we get equally terrible estimates
```@example closedloop
estimate_and_plot(generate_data(u, T=8000), title=title*",  T=8000", uncertainty=false)
```

This indicates that we can not hope to estimate a model if the system is driven by noise only.


We now consider a simple, **periodic excitation** $r = \sin(t)$
```@example closedloop
L = 0.5 # Feedback gain u = -L*x
u = (x, t) -> -L * x .+ 5sin(t)
title = "-Lx + 5sin(t)"
estimate_and_plot(generate_data(u, T=80), title=title*",  T=80")
```

In this case, ARX and PEM perform well, while the subspace-based methods do not
```@example closedloop
estimate_and_plot(generate_data(u, T=8000), title=title*",  T=8000")
```

More data does not help the subspace-based methods. For the standard subspace method, the reason is the bias caused by the feedback. For PBSID, the reason is insufficient excitation: with ``u = -Ly + r``, the past inputs and outputs are related through ``u + Ly = r``, and the ``p`` delayed samples of the sinusoid ``r`` span only a two-dimensional space. The regressor matrix of the VARX predictor of order ``p`` thus has rank ``p+2`` rather than ``2p``, and the Markov parameters of the predictor are not uniquely determined for ``p > 2``. ARX and PEM with a first-order model require only two independent regressors. With past and future horizons of two, the PBSID estimate is accurate also for this data set, at the expense of a larger truncation error of the predictor
```@example closedloop
d = generate_data(u, T=80)
bodeplot([G, pbsid(d, 1; zeroD=true).sys, pbsid(d, 1; zeroD=true, f=2, p=2).sys], ticks=:default, plotphase=false, lab=["True system" "PBSID, p = 12" "PBSID, p = 2"])
```

With **a more complex excitation** (random white-spectrum noise), all methods perform well despite a small amount of data
```@example closedloop
L = 0.5 # Feedback gain u = -L*x
u = (x, t) -> -L * x .+ 5randn()
title = "-Lx + 5randn()"
estimate_and_plot(generate_data(u, T=80), title=title*",  T=80")
```


If the **feedback is strong but the excitation is weak**, the results are rather poor for all methods, it's thus important to have enough energy in the excitation compared to the feedback path.
```@example closedloop
L = 1 # Feedback gain u = -L*x
u = (x, t) -> -L * x .+ 0.1randn()
title = "-Lx + 0.1randn()"
estimate_and_plot(generate_data(u, T=80), title=title*",  T=80")
```

In this case, we can try to increase the model order of the PEM, PBSID and subspace-based methods to see if they are able to learn the noise model (which has two poles)
```@example closedloop
estimate_and_plot(generate_data(u, T=8000), 3, title=title*",  T=8000")
```
learning the noise model can sometimes work reasonably well, but requires more data. PEM and PBSID estimate the plant accurately when the state dimension is sufficient to represent both the plant and the noise model, while ARX with first-order polynomials cannot represent the noise model. You may extract the learned noise model using [`noise_model`](@ref).



## Detecting the presence of feedback
It is sometimes possible to detect the presence of feedback in a dataset by looking at the cross-correlation between input and output. For a causal system, there shouldn't be any correlation for negative lags, but feedback literally feeds outputs back to the input, leading to a reverse causality:
```@example closedloop
L = 0.5 # Feedback gain u = -L*x
u = (x, t) -> -L * x .+ randn.()
title = "-Lx + 5sin(t)"
crosscorplot(generate_data(u, T=500), -5:10, m=:circle)
```
Here, the plot clearly has significant correlation for both positive and negative lag, indicating the presence of feedback. The controller used here is a static P-controller, leading to a one-step correlation backwards in time. With a dynamic controller (like a PI controller), the effect would be more significant.

If we remove the feedback, we get
```@example closedloop
L = 0.0 # no feedback
u = (x, t) -> -L * x .+ randn.()
title = "-Lx + 5sin(t)"
crosscorplot(generate_data(u, T=500), -5:10, m=:circle)
```
now, the correlation for negative lags and zero lag is mostly non-significant (below the dashed lines).



[^Ljung]: Ljung, Lennart. "System identification---Theory for the user", Ch 13.