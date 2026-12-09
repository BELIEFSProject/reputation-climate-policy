using Revise

## Setup
import ArgParse
import SHA
import Roots
import Optim
import Printf
import StaticArrays as SA
import JLD2
import QuadGK
import FastInterpolations as FI

import ADTypes
import SciMLBase
import BoundaryValueDiffEq as BVD
import OrdinaryDiffEq as ODE
import NonlinearSolve
import LinearAlgebra as LA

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
includet("../../src/solve/committed/solve.jl")
includet("../../src/solve/committed/diagnostics.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
years = scriptdatebounds(options)
start, deadline = years
T = Float64(deadline - start)
filename = deadlinefilename("committed", model, xᶜ₀, years)
source = deadlinefilename("netzero", model, xᶜ₀, years)
tail = loadnetzero(source)

if ispath(filename)
    error("Refusing to overwrite saved results: $(filename).")
end

## Solve
parameters = NetZeroCommittedParameters(model, xᶜ₀, tail)
reference = committedstationary(model, 0., model.climate.sᶜ₀)
scale = committedscale(parameters, reference)
guess = haskey(options, :source) ? loadcollateralguess(options[:source], model, T) : committedguess(parameters, T)
meshes = (21, 41, 81, 161)
solution, meshchanges = solvecommitment(parameters, guess, scale, T, meshes; tolerance = 1e-2)

## Diagnostics
terminal = SA.SVector{8}(solution(1.)) .* scale
valuations, valuationresiduals = committedvaluation(solution, scale, parameters; tolerance=1e-6)
carbonresiduals = committedcarbonbalance(solution, scale, parameters; tolerance=1e-6)
feasibility = committedfeasibility(solution, scale, model)
checkstates = map(s -> SA.SVector{8}(solution(s)) .* scale, range(0., 1.; length=31))
gains = threadedmap(checkstates) do u
    collateralpolicygain(model, u, first(committedpolicy(parameters, u)), 21)
end
gain = maximum(gains)
feasibility <= 1e-6 || error("Committed path violates economic feasibility: $(feasibility).")
maximum(abs, valuationresiduals) <= 1e-3 || error("Discounted private valuation errors: $(valuationresiduals).")
maximum(abs, carbonresiduals) <= 1e-3 || error("Carbon balance and valuation errors: $(carbonresiduals).")
gain <= 1e-7 || error("Issuance search found a Hamiltonian gain of $(gain) before the deadline.")

## Save
before = 0.:0.25:T
states = map(t -> SA.SVector{8}(solution(t / T)) .* scale, before)
allocations = threadedmap(u -> first(committedpolicy(parameters, u)), states)
after = T:0.25:comparisonhorizon
capacity = netzerocapacity(model, tail, terminal[1], comparisonhorizon - T)
capacities = map(t -> capacity(t - T), after)
continuation = threadedmap(capacities) do xᶜ
    values, _, _ = netzeroterminal(model, tail, xᶜ, terminal[4])
    netzeroallocation(model, xᶜ, values[1], values[2], terminal[4])
end
savecommitted(filename, solution, scale, model) do file
    file["problem/startyear"] = start
    file["problem/deadline"] = deadline
    file["problem/continuationsource"] = source
    file["diagnostics/valuations"] = collect(valuations)
    file["diagnostics/valuationresiduals"] = collect(valuationresiduals)
    file["diagnostics/carbonresiduals"] = collect(carbonresiduals)
    file["diagnostics/feasibility"] = feasibility
    file["diagnostics/hamiltoniangain"] = gain
    file["diagnostics/meshchanges"] = meshchanges
    saveallocationpath!(file, "solution/before", before, allocations, map(u -> u[4], states))
    saveallocationpath!(file, "solution/after", after, continuation, fill(terminal[4], length(after)))
end
Printf.@printf("Saved committed path to %d and its continuation. Deadline investment %.6f.\n", deadline, first(continuation).investment)
@info "Saved committed solution" filename
