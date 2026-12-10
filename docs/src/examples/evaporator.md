In this example, we will estimate a model for a four-stage evaporator to reduce the water content of a product, for example milk. The 3 inputs are feed flow, vapor flow to the first evaporator stage and cooling water flow. The three outputs are the dry matter content, the flow and the temperature of the outcoming product.

The example comes from [STADIUS's Identification Database](https://homes.esat.kuleuven.be/~smc/daisy/daisydata.html) 

> Zhu Y., Van Overschee P., De Moor B., Ljung L.,
> Comparison of three classes of identification methods. Proc. of SYSID '94, 

```@example evaporator
using DelimitedFiles, Plots
using ControlSystemIdentification, ControlSystemsBase
gr(fmt=:png) # hide

url = "https://ftp.esat.kuleuven.be/pub/SISTA/data/process_industry/evaporator.dat.gz"
zipfilename = "/tmp/evaporator.dat.gz"
path = Base.download(url, zipfilename)
run(`gunzip -f $path`)
data = readdlm(path[1:end-3])
# Inputs:
# 	u1: feed flow to the first evaporator stage
# 	u2: vapor flow to the first evaporator stage
# 	u3: cooling water flow
# Outputs:
# 	y1: dry matter content
# 	y2: flow of the outcoming product
# 	y3: temperature of the outcoming product
u = data[:, 1:3]'  
y = data[:, 4:6]'
d = iddata(y, u, 1) 
```
Before we estimate any model, we inspect the data
```@example evaporator
plot(d, layout=6)
```

We split the data in two, and use the first part for estimation and the second for validation. A model of order around 8 is reasonable (the paper uses 6-13). This system requires the option `zeroD=false` to be able to capture a direct feedthrough: the recorded temperature ``y_3`` responds to the cooling water flow ``u_3`` within the same sample, and with ``D = 0``, the prediction errors of ``y_3`` are several times larger.

The initial estimate for the prediction-error method is obtained with the predictor-based subspace method [`pbsid`](@ref). On this data set, the optimization started from the `pbsid` estimate converges to a lower value of the criterion, and in considerably fewer iterations, than the optimization started from the default initial estimate obtained with [`subspaceid`](@ref).
```@example evaporator
dtrain = d[1:3300] # first experiment ends after 3300 seconds
dval = d[3301:end]

sys0 = pbsid(dtrain, 8, zeroD=false)
model,_ = newpem(dtrain, 8; zeroD=false, sys0)
nothing # hide
```

```@example evaporator
predplot(model, dval, h=1, layout=d.ny)
predplot!(model, dval, h=5, ploty=false)
```
The figures above show the result of predicting $h={1, 5}$ steps into the future.

We can visualize the estimated model in the frequency domain as well. 
```@example evaporator
w = exp10.(LinRange(-2, log10(pi/d.Ts), 200))
sigmaplot(model.sys, w, lab="PEM", plotphase=false)
```

Let's compare prediction performance to the paper
```@example evaporator
ys = predict(model, dval, h=5)
ControlSystemIdentification.mse(dval.y-ys)
```
The authors got the following errors: [0.24, 0.39, 0.14]

