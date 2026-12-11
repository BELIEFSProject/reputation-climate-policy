using Revise

## Setup
import ArgParse
import SHA
import Roots
import FastGaussQuadrature
import Optim
import Printf
import StaticArrays as SA
import SparseArrays
import LinearAlgebra as LA
import CairoMakie
import LaTeXStrings: @L_str

import ADTypes
import SciMLBase
import NonlinearSolve
import FiniteDiff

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
includet("../../src/utils/arguments.jl")
includet("../../src/utils.jl")
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/solve/noncommitted/operator.jl")
includet("../../src/solve/noncommitted/solve.jl")
includet("../../src/solve/noncommitted/policy.jl")
includet("../../src/solve/noncommitted/stationary.jl")

options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration)
aᶜ = 0.10 * model.dirty.η * model.dirty.kᵈ # Illustrative constant issuance.

## Numerical inputs
# Positive implementation costs identify a regular policy at every node; no singular mask is imposed.
φ = range(0., 1., 101)
xᶜ = range(0.05, 3., 102) .* model.dirty.kᵈ
grid = NonCommittedGrid(φ, xᶜ)
tolerance = 1e-7

## Solve
# check=false retains an unsuccessful candidate for inspection; converged still requires every check.
guess = solvefulldeparture(model, aᶜ, grid; tolerance = min(tolerance, 1e-8), verbose)
initialtaxratio = 0.5 # inital tax ratio τⁿᶜ / τᶜ
candidate = solvestationarynoncommitted(model, aᶜ, grid, initialtaxratio, guess; tolerance, maxiters=100, check=false, verbose)
evaluation = candidate.evaluation

## Diagnostics
if verbose >= 1
    Printf.@printf("Constant issuance %.4f; accepted candidate: %s; retcode: %s\n", aᶜ, string(candidate.converged), string(candidate.solution.retcode))
    Printf.@printf("Scaled equations: q=%.3e vd=%.3e vc=%.3e government=%.3e policy=%.3e\n", candidate.residuals...)
    Printf.@printf("Physical PDE residuals: q=%.3e vd=%.3e vc=%.3e government=%.3e\n", evaluation.residuals...)
    Printf.@printf("Hidden-deviation gain %.3e; interior policy nodes %d\n", maximum(evaluation.gain), count(==(:interior), candidate.regions))
    Printf.@printf("Levy ratio range [%.6f, %.6f]; first belief-cell value difference %.3e\n", extrema(candidate.ratio)..., maximum(abs, evaluation.u[2, :] - evaluation.u[1, :]))
end
if !candidate.converged
    @warn "The trial partition is not a verified equilibrium; inspect residuals before interpreting its policy."
end

# The five blocks are the three private PDEs, government HJB and regular policy FOC.
residual = similar(candidate.solution.u)
stationaryresidual!(residual, candidate.solution.u, candidate.parameters)
equations = reshape(residual, length(grid.φ), length(grid.xᶜ), 5)

## Figures
fields = (candidate.ratio, evaluation.q, evaluation.u, evaluation.∂u, map(a -> a.allocation.μ, evaluation.allocations), log10.(max.(dropdims(maximum(abs, equations; dims=3); dims=3), eps(eltype(residual)))))
titles = ("Non-committed levy / committed levy", "Clean marginal value", "Government payoff", "Reputation derivative", "Credit multiplier", "Largest scaled equation residual (log10)")
units = (L"\tau^{nc}/\tau^c", L"[\mathrm{GDP}/\mathrm{TW}]", L"[\mathrm{value}]", L"[\mathrm{value}]", L"[\mathrm{year}^{-1}]", L"\log_{10}|\mathrm{residual}|")
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=16)
stationaryfigure = CairoMakie.Figure(size=(1200, 1100))
CairoMakie.Label(stationaryfigure[0, 1:4], candidate.converged ? "Stationary CES model with implementation costs" : "Stationary trial: equilibrium checks failed"; fontsize=21)
for k in 1:6
    row, column = fld(k - 1, 2) + 1, 2mod(k - 1, 2) + 1
    axis = CairoMakie.Axis(stationaryfigure[row, column]; xlabel=L"\phi", ylabel=L"x_c\;[\mathrm{TW}]", title=titles[k])
    limits = k == 1 ? (0., 1.) : extrema(fields[k])
    limits = k == 4 ? (-max(maximum(abs, fields[k]), tolerance), max(maximum(abs, fields[k]), tolerance)) : limits
    limits = limits[1] == limits[2] ? (limits[1] - 1, limits[2] + 1) : limits
    panel = CairoMakie.heatmap!(axis, grid.φ, grid.xᶜ, fields[k]; colorrange=limits, colormap=k == 4 ? :balance : :viridis)
    CairoMakie.Colorbar(stationaryfigure[row, column + 1], panel; label=units[k])
end
CairoMakie.Label(stationaryfigure[4, 1:4], "The NC levy is zero at absorbing beliefs. Private values at φ=1 use the committed announcement."; fontsize=13)
stationaryfigure
