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
includet("../../src/solve/committed/dynamics.jl")
includet("../../src/solve/committed/carbon.jl")
includet("../../src/solve/committed/netzero.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
years = scriptdatebounds(options)
filename = deadlinefilename("netzero", model, xᶜ₀, years)
ispath(filename) && error("Refusing to overwrite saved results: $(filename).")

## Solve
displacement = 1e-5
steady, capacities, values, slopes = solvenetzero(model, xᶜ₀, displacement)

## Save
mkpath(dirname(filename))
JLD2.jldopen(filename, "w") do file
    file["problem/parameterhash"] = modelhash(model)
    file["problem/deadline"] = last(years)
    file["problem/xᶜ₀"] = xᶜ₀
    file["solution/steady"] = collect(steady)
    file["solution/xᶜ"] = capacities
    file["solution/order"] = ["q", "b", "discounted output", "discounted payoff at sᶜ=0"]
    file["solution/values"] = values
    file["solution/slopes"] = slopes
    saveprimitives!(file, model)
end
@info "Saved zero-issuance continuation" filename stationarycapacity=steady[1] threads=Threads.nthreads()
