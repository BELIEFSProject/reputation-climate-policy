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
import FastGaussQuadrature
import CairoMakie
import LaTeXStrings: @L_str

import ADTypes
import SciMLBase
import BoundaryValueDiffEq as BVD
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
includet("../../src/utils.jl")
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/committed/dynamics.jl")
includet("../../src/solve/committed/carbon.jl")
includet("../../src/solve/committed/solve.jl")
includet("../../src/solve/committed/diagnostics.jl")
includet("../../src/utils/arguments.jl")
includet("../../src/utils/saving.jl")

options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio

## Solve
# Climate parameters are illustrative in normalised emissions units; only γᵀ follows Dietz–Venmans.
if verbose >= 2
    @info "Cumulative-carbon climate" curvature=model.climate.γ response=model.climate.β initialcarbon=model.climate.m₀ initialwarming=model.climate.β*model.climate.m₀
end
horizon, step = 10., 10.
nodes = 11
τguess = 0.1 * model.dirty.γᵈ * model.dirty.kᵈ / model.dirty.η
quadraturenodes, weights = FastGaussQuadrature.gausslaguerre(48)
parameters = CumulativeCommittedParameters(model, xᶜ₀, quadraturenodes, weights)
reference = committedstationary(model, τguess, model.climate.m₀)
scale = committedscale(parameters, reference)
guess = if haskey(options, :source)
    previousguess, previousscale = loadcommittedguess(options[:source])
    previoushorizon = JLD2.jldopen(file -> file["problem/horizon"], options[:source], "r")
    @closure s -> previousguess(min(s * horizon / previoushorizon, 1.)) .* previousscale
else
    committedguess(parameters, reference, horizon)
end

solution, scale, history = solvecommitted(parameters, guess, scale, horizon, step; nodes, tolerance=1e-8, maxiters=40, horizontolerance=1e-4, horizonlimit=600., verbose)

## Diagnostics
states = map(u -> SA.SVector{10}(u) .* scale, solution.u)
initial, terminal = first(states), last(states)
allocations = map(u -> first(committedpolicy(model, u)), states)
feasibility = max(committedfeasibility(solution, scale, model), maximum(-diff(map(u -> u[5], states))) / scale[5], abs(initial[5] - model.climate.m₀) / scale[5])
if !(feasibility <= 1e-6)
    error("The cumulative-carbon path violates economic feasibility: $(feasibility).")
end

valuations, valuationresiduals = committedvaluation(solution, scale, model; tolerance=1e-6)
carbonresiduals = committedcarbonbalance(solution, scale, parameters; tolerance=1e-6)
if !(maximum(abs, valuationresiduals) <= 1e-3)
    error("Private discounted cash-flow errors exceed 1e-3 in scaled units.")
end

if !(maximum(abs, carbonresiduals) <= 1e-3)
    error("Carbon accumulation or shadow-value residuals exceed 1e-3 in scaled units.")
end

# Check the infinite continuation with twice as many quadrature nodes, without another BVP solve.
finenodes, fineweights = FastGaussQuadrature.gausslaguerre(96)
fineparameters = CumulativeCommittedParameters(model, xᶜ₀, finenodes, fineweights)
tail = cumulativetail(parameters, terminal[1], terminal[3], terminal[2], terminal[5])
finetail = cumulativetail(fineparameters, terminal[1], terminal[3], terminal[2], terminal[5])
tailerror = max(abs(tail[6] - finetail[6]) / (scale[1] * scale[6]), maximum(abs.((tail[3] - finetail[3]) ./ SA.SVector(scale[6], scale[8], scale[7]))), abs(tail[7] - finetail[7]) / scale[10])
if !(tailerror <= 1e-7)
    error("The carbon continuation needs more quadrature nodes: scaled discrepancy=$(tailerror).")
end

if verbose >= 1
    Printf.@printf("Horizon %.1f years; xc: %.6f → %.6f; carbon: %.6f → %.6f\n", solution.prob.p.horizon, initial[1], terminal[1], initial[5], terminal[5])
    Printf.@printf("Scaled BVP residual %.3e; feasibility %.3e; private valuation %.3e; carbon balance %.3e; carbon valuation %.3e; tail quadrature %.3e\n", maximum(abs, solution.resid), feasibility, maximum(abs, valuationresiduals), carbonresiduals[1], carbonresiduals[2], tailerror)
end

## Save
filename = savecommitted(committedfilename(model), solution, scale, model) do file
    file["diagnostics/valuations"] = collect(valuations)
    file["diagnostics/valuationresiduals"] = collect(valuationresiduals)
    file["diagnostics/carbonresiduals"] = collect(carbonresiduals)
    file["diagnostics/tailquadrature"] = tailerror
    for name in fieldnames(eltype(history))
        file["diagnostics/continuation/$(name)"] = map(stage -> getfield(stage, name), history)
    end
end
if verbose >= 1
    @info "Saved cumulative-carbon committed solution" filename
end

## Figures
if isinteractive()
    times = solution.t .* solution.prob.p.horizon
    CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
    carbonfigure = CairoMakie.Figure(size=(1200, 700))
    labels = (L"x_c\;[\mathrm{TW}]", L"q\;[\mathrm{GDP}/\mathrm{TW}]", L"m\;[\mathrm{GtCO_2e}]", L"\tau\;[\mathrm{GDP}/\mathrm{GtCO_2e}]", L"e\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"-\lambda_m\;[\mathrm{GDP}/\mathrm{GtCO_2e}]")
    paths = (map(u -> u[1], states), map(u -> u[2], states), map(u -> u[5], states), map(a -> a.τ, allocations), map(a -> a.e, allocations), map(u -> -u[10], states))
    for j in eachindex(paths)
        axis = CairoMakie.Axis(carbonfigure[fld(j - 1, 3) + 1, mod(j - 1, 3) + 1]; xlabel="Calendar time (years)", ylabel=labels[j])
        CairoMakie.lines!(axis, times, paths[j]; color="#0072B2")
    end
    display(carbonfigure)
end
