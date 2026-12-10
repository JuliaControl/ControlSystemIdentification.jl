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

In this case, ARX, PBSID and PEM perform well, while the standard subspace method does not
```@example closedloop
estimate_and_plot(generate_data(u, T=8000), title=title*",  T=8000")
```

More data does not help the standard subspace method, whose estimate is biased by the feedback. A single sinusoid is a poor excitation signal for closed-loop identification: since ``u + Ly = r``, the delayed samples of the past inputs and outputs span only a low-dimensional space, and the order of the VARX predictor that [`pbsid`](@ref) can determine from the data is limited to two. The default horizons of `pbsid` account for this, see [`ControlSystemIdentification.pbsid_horizons`](@ref).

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
It is sometimes possible to detect the presence of feedback in a dataset by looking at the cross-correlation between input and output. For a causal system excited by a white input, there shouldn't be any correlation for negative lags, but feedback literally feeds outputs back to the input, leading to a reverse causality:
```@example closedloop
L = 0.5 # Feedback gain u = -L*x
u = (x, t) -> -L * x .+ randn.()
title = "-Lx + 5sin(t)"
crosscorplot(generate_data(u, T=500), -5:10, m=:circle)
```
Here, the plot clearly has significant correlation for both positive and negative lag, indicating the presence of feedback. The controller used here is a static P-controller without delay, leading to a correlation at lag zero, which decays over the negative lags with the dynamics of the closed-loop system. With a dynamic controller (like a PI controller), the effect would be more significant.

If we remove the feedback, we get
```@example closedloop
L = 0.0 # no feedback
u = (x, t) -> -L * x .+ randn.()
title = "-Lx + 5sin(t)"
crosscorplot(generate_data(u, T=500), -5:10, m=:circle)
```
now, the correlation for negative lags and zero lag is mostly non-significant (below the dashed lines).

If the input is not white, the cross-correlation can be nonzero for negative lags also without feedback, since the output at time ``t`` is correlated with the earlier inputs, which may in turn be correlated with the later inputs. Below, the input is white noise filtered through a first-order low-pass filter, and there is no feedback
```@example closedloop
r = lsim(tf(1, [1, -0.95], 1), randn(1, 500)).y # Colored input signal
u = (x, t) -> r[:, t]
crosscorplot(generate_data(u, T=500), -5:10, m=:circle)
```
The correlation for negative lags is significant although the data is collected in open loop. The cross-correlation for negative lags is thus a reliable indication of feedback only if the input is white.

### A test for feedback based on prediction of the input
A test that is not affected by the color of the input asks whether the output contains information about the input that is not contained in the past of the input itself (a Granger-causality test). In open loop, the input is generated independently of the noise acting on the output, and the past and present outputs do not improve a prediction of ``u(t)`` from ``u(t-1), …, u(t-n)``. Under feedback, the input depends on the output. The test compares the residual sums of squares of two linear regressions of ``u(t)``: one on ``u(t-1), …, u(t-n)`` only, and one on ``u(t-1), …, u(t-n)`` and ``y(t), y(t-1), …, y(t-n)``, using an ``F``-test. The current output ``y(t)`` is included to detect feedback without delay, which assumes that the plant has no direct feedthrough; if the plant has a direct feedthrough, ``y(t)`` must be excluded. The order ``n`` must be large enough for the past input to describe the dynamics of the input itself; otherwise, the past outputs, which depend on the past inputs, improve the prediction of the input also in open loop. The result should therefore not change when ``n`` is increased. Both regressions include an intercept, and the degrees of freedom of the test are computed from the ranks of the regressor matrices.
```@example closedloop
using Distributions, LinearAlgebra

function feedback_test(d, n = 10)
    u, y = vec(input(d)), vec(output(d))
    # Regressor matrix with columns u(t-1), …, u(t-n), y(t), y(t-1), …, y(t-n)
    ut, Φ = ControlSystemIdentification.getARXregressor(u, y, n, n + 1; inputdelay = 0)
    Φ = [ones(length(ut)) Φ]  # Intercept
    Φ0 = Φ[:, 1:n+1]          # Regression on the past of the input only
    rss(Φ) = sum(abs2, ut - Φ * (Φ \ ut))
    rss0, rss1 = rss(Φ0), rss(Φ)
    q, dof = rank(Φ) - rank(Φ0), length(ut) - rank(Φ)
    F = ((rss0 - rss1) / q) / (rss1 / dof)
    (; F, p = ccdf(FDist(q, dof), F)) # A small p-value indicates feedback
end

L = 0.5
T = 20000
r = lsim(tf(1, [1, -0.95], 1), randn(1, T)).y
(
    feedback_white_reference = feedback_test(generate_data((x, t) -> -L * x .+ randn(), T = T)),
    open_loop_colored_input  = feedback_test(generate_data((x, t) -> r[:, t], T = T)),
    feedback_colored_reference = feedback_test(generate_data((x, t) -> -L * x .+ r[:, t], T = T)),
)
```
At a significance level of 1 %, the test indicates feedback for both closed-loop data sets, but not for the open-loop data set with the colored input, for which the cross-correlation above indicates feedback.

The feedback can be detected only through its effect on the noise: if the output is predicted exactly by the past inputs, a closed-loop data set is indistinguishable from an open-loop data set with a colored input, and the dependence of the input on the past output is then explained equally well by the past input. The noise in this example has a small innovation variance, and the test therefore requires a relatively large data set to detect the feedback. The same dependence of the input on the noise is the cause of the bias of the methods that are not consistent under feedback, such as the standard subspace-based method above.

A related test is available through [`residualplot`](@ref), which shows the cross-correlation between the input and the prediction errors of an estimated model also for negative lags. If the model contains the system and the noise model, the prediction errors in open loop are uncorrelated with the input for all lags, while under feedback they are correlated with the future inputs, and also with the present input if the feedback has no delay.



[^Ljung]: Ljung, Lennart. "System identification---Theory for the user", Ch 13.