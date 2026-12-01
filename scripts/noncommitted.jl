using Revise

## Setup
import Roots
import Printf
import StaticArrays as SA
import SparseArrays
import LinearAlgebra as LA
import CairoMakie
import LaTeXStrings: @L_str

import ADTypes
import SciMLBase
import BoundaryValueDiffEq as BVD
import NonlinearSolve
import FiniteDiff

import FastClosures: @closure
import UnPack: @unpack

includet("../src/primitives/calibration.jl")
includet("../src/primitives/signal.jl")
includet("../src/primitives/climate.jl")
includet("../src/agents/firm.jl")
includet("../src/agents/households.jl")
includet("../src/agents/energy.jl")
includet("../src/agents/banking.jl")
includet("../src/agents/government.jl")
includet("../src/solve/equilibrium.jl")
includet("../src/solve/model.jl")
includet("../src/solve/committed/solve.jl")
includet("../src/solve/noncommitted/solve.jl")

calibration = Calibration()
model = GeneralEquilibriumModel(calibration)
xᶜ₀ = 0.4

## Constant announcement
# Use the current full-information tail issuance as a fixed announcement, not its fixed levy.
committedsolution, scale = solvecommitted(model, xᶜ₀; horizon=400.0, nodes=101, tolerance=1e-5, adaptive=false, maxiters=200, verbose=false)
terminalstate = SA.SVector{8}(committedsolution(1)) .* scale
aᶜ = first(committedtail(model, terminalstate[1], terminalstate[3], terminalstate[2])).a

## Solve
# Numerical parameters: grid, valuation relaxation, policy iterations and incentive tolerance.
grid = NonCommittedGrid(; beliefs=31, capacities=61, lower=0.05, upper=3.0)
departurecandidate = solvefulldeparture(model, aᶜ; grid, tolerance=1e-8, maxiters=1000, relaxation=0.25)
incentivetolerance = 1e-7
starts = (:departure, :pooling, (aᶜ + model.dirty.η * model.dirty.kᵈ) / 2)
solutions = map(start -> solvenoncommitted(model, aᶜ; grid, initial=start, tolerance=incentivetolerance, valuationtolerance=1e-8, maxiters=100, guess=departurecandidate), starts)
policysolution = first(solutions)
candidate = policysolution.evaluation

## Diagnostics
marketgap = maximum(a -> abs(a.allocation.x - energyaggregate(a.allocation.xᵈ, a.allocation.xᶜ, model.energy)), candidate.allocations)
creditgap = maximum(a -> max(a.allocation.L - a.allocation.L̄, zero(a.allocation.L)), candidate.allocations)
# Green equity includes the non-negative installation option vᶜ-qxᶜ.
optiongap = maximum(max.(candidate.q .* reshape(grid.xᶜ, 1, :) .- candidate.vᶜ, zero(eltype(candidate.u))))
violations = count(>(incentivetolerance), view(candidate.gain, 2:length(grid.φ)-1, :))
Printf.@printf("Constant committed issuance: %.8f; policy iterations: %d\n", aᶜ, policysolution.iterations)
Printf.@printf("PDE residuals: q=%.3e vd=%.3e vc=%.3e government=%.3e\n", candidate.residuals...)
Printf.@printf("Market residual=%.3e credit violation=%.3e\n", marketgap, creditgap)
Printf.@printf("Installation option-value bound violation=%.3e\n", optiongap)
Printf.@printf("Incentive violations: %d/%d interior nodes; maximum Hamiltonian gain=%.3e complementarity=%.3e\n", violations, (length(grid.φ) - 2) * length(grid.xᶜ), maximum(candidate.gain), maximum(abs, policysolution.complementarity))
for (start, result) in zip(starts, solutions)
    difference = maximum(abs, result.aⁿᶜ - policysolution.aⁿᶜ)
    Printf.@printf("Start %s: iterations=%d policy difference=%.3e maximum gain=%.3e\n", string(start), result.iterations, difference, maximum(result.evaluation.gain))
end
for region in (:departure, :pooling, :interior, :uninformative)
    Printf.@printf("%s: %d interior nodes\n", string(region), count(==(region), policysolution.regions))
end
# A non-vanishing first-cell difference under refinement identifies a boundary discontinuity.
beliefjump = maximum(abs, candidate.u[2, :] - candidate.u[1, :])
Printf.@printf("First belief-cell value difference=%.3e; refine beliefs to resolve the known-type boundary\n", beliefjump)

## Figures
fields = (policysolution.aⁿᶜ, candidate.∂φu, candidate.gain, map(a -> a.allocation.investment, candidate.allocations), map(a -> a.allocation.μ, candidate.allocations), map(a -> a.σφ, candidate.allocations))
titles = ("Non-committed issuance", "Reputation derivative", "Hidden-deviation Hamiltonian gain", "Clean investment", "Credit multiplier", "Belief diffusion")
units = (L"a^{\mathrm{nc}}\;[\mathrm{emissions}/\mathrm{year}]", L"\partial_\phi u^{\mathrm{nc}}\;[\mathrm{value}]", L"[\mathrm{value}/\mathrm{year}]", L"[\mathrm{capacity}/\mathrm{year}]", L"[\mathrm{year}^{-1}]", L"[\mathrm{year}^{-1/2}]")
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=16)
noncommittedfigure = CairoMakie.Figure(size=(1200, 1200))
CairoMakie.Label(noncommittedfigure[0, 1:4], "Stationary non-committed candidate; committed issuance = $(round(aᶜ; digits=4))"; fontsize=21)
for j in 1:6
    row, column = fld(j - 1, 2) + 1, 2mod(j - 1, 2) + 1
    paneltitle = iszero(maximum(abs, fields[j])) ? titles[j] * " (zero)" : titles[j]
    axis = CairoMakie.Axis(noncommittedfigure[row, column]; xlabel=L"\phi", ylabel=L"x_c\;[\mathrm{capacity}]", title=paneltitle)
    limits = j == 2 ? (-max(maximum(abs, fields[j]), eps()), max(maximum(abs, fields[j]), eps())) : (0., maximum(fields[j]) > 0 ? maximum(fields[j]) : j == 3 ? incentivetolerance : 1.)
    heatmap = CairoMakie.contourf!(axis, grid.φ, grid.xᶜ, fields[j]; levels=range(limits[1], limits[2]; length=16), colormap=j == 2 ? :balance : :viridis, colorrange=limits)
    CairoMakie.Colorbar(noncommittedfigure[row, column + 1], heatmap; label=units[j])
end
CairoMakie.Label(noncommittedfigure[4, 1:4], "CES energy; both governments face the same private implementation cost. Units are normalised."; fontsize=14)
noncommittedfigure
