using Revise

## Setup
import ArgParse
import SHA
import Roots
import JLD2
import StaticArrays as SA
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
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/nopolicy/solve.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
benchmarkmodel = GeneralEquilibriumModel(calibration, model.energy, Climate(0.))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
years = scriptdatebounds(options)
filename = deadlinefilename("nopolicy", model, xᶜ₀, years)
ispath(filename) && error("Refusing to overwrite saved results: $(filename).")

## Solve
trace, origin, steady = solvenopolicy(benchmarkmodel, xᶜ₀)
state = t -> origin + t < 0. ? SA.SVector{4}(trace(origin + t)) : steady
allocation = (u, sᶜ) -> begin
    xᶜ, q, vᵈ, vᶜ = u
    untaxedcollateralallocation(model, xᶜ, q, collateral(model.bank, vᵈ, vᶜ), sᶜ)
end
carbonproblem = SciMLBase.ODEProblem((sᶜ, p, t) -> allocation(state(t), sᶜ).e, model.climate.sᶜ₀, (0., comparisonhorizon))
carbonpath = ODE.solve(carbonproblem, ODE.Tsit5(); abstol=1e-9, reltol=1e-9)
SciMLBase.successful_retcode(carbonpath) || error("No-policy carbon balance failed. Return code: $(carbonpath.retcode).")

## Save
times = 0.:0.25:comparisonhorizon
carbon = map(carbonpath, times)
states = map(state, times)
allocations = threadedmap(j -> allocation(states[j], carbon[j]), eachindex(states))
mkpath(dirname(filename))
JLD2.jldopen(filename, "w") do file
    file["problem/parameterhash"] = modelhash(model)
    file["problem/startyear"] = first(years)
    file["problem/xᶜ₀"] = xᶜ₀
    file["solution/steady"] = collect(steady)
    saveallocationpath!(file, "solution/path", times, allocations, carbon)
    saveprimitives!(file, model)
end
@info "Saved no-policy benchmark" filename stationarycapacity=steady[1] threads=Threads.nthreads()
