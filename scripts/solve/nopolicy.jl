using Revise

## Setup
import ArgParse
import SHA
import Roots
import FastGaussQuadrature
import JLD2
import StaticArrays as SA
import FastInterpolations as FI
import LinearAlgebra as LA
import SciMLBase
import OrdinaryDiffEq as ODE
import FastClosures: @closure
import UnPack: @unpack

includet("../../src/primitives/calibration.jl")
includet("../../src/primitives/signal.jl")
includet("../../src/primitives/climate.jl")
includet("../../src/agents/firm.jl")
includet("../../src/agents/households.jl")
includet("../../src/agents/energy.jl")
includet("../../src/agents/banking.jl")
includet("../../src/agents/government.jl")
includet("../../src/solve/equilibrium.jl")
includet("../../src/solve/model.jl")
includet("../../src/utils.jl")
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/committed/dynamics.jl")
includet("../../src/solve/committed/carbon.jl")
includet("../../src/solve/committed/issuance.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS, calibrationargumentsettings())
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
filename = nopolicyfilename(model, xᶜ₀)
if ispath(filename)
    error("Refusing to overwrite saved results: $(filename).")
end

## Solve
a = model.dirty.η * model.dirty.kᵈ
tail = issuancecontinuation(model, a, xᶜ₀)
path = issuancepath(model, tail, xᶜ₀, model.climate.m₀)

## Save
times = 0.:0.25:max(comparisonhorizon, 14 / model.household.r)
states = map(path, times)
allocations = threadedmap(u -> issuanceallocation(model, u, a), states)
mkpath(dirname(filename))
JLD2.jldopen(filename, "w") do file
    file["problem/parameterhash"] = modelhash(model)
    file["problem/startyear"] = startyear
    file["problem/xᶜ₀"] = xᶜ₀
    file["solution/order"] = ["xᶜ", "q", "b", "m"]
    saveallocationpath!(file, "solution/path", times, allocations, map(last, states))
    saveprimitives!(file, model)
end
if verbose >= 1
    @info "Saved no-policy benchmark" filename stationarycapacity=max(xᶜ₀, tail.steady[1]) threads=Threads.nthreads()
end
