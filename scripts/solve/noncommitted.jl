using Revise

## Setup
import Dates
import ArgParse
import SHA
import Roots
import Optim
import Printf
import StaticArrays as SA
import SparseArrays
import LinearAlgebra as LA
import JLD2
import FastInterpolations as FI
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
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/solve/noncommitted/operator.jl")
includet("../../src/solve/noncommitted/solve.jl")
includet("../../src/solve/noncommitted/policy.jl")
includet("../../src/solve/noncommitted/stationary.jl")
includet("../../src/solve/noncommitted/transition.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration)

## Committed announcement
# The full-information Ramsey path supplies a given announcement; it is not reoptimised under type uncertainty.
source = get(options, :source) do
    committedfilename(model)
end
if !isfile(source)
    error("Committed solution not found: $(source). Run scripts/solve/committed.jl with the same calibration and confirm that it saves successfully, or supply an existing file with --source.")
end
model = loadmodel(source)
model isa FlowModel || error("This solver uses flow damages. A cumulative-carbon announcement requires the carbon state in the noncommitted grid.")
dates, announcements, a∞ = JLD2.jldopen(source, "r") do file
    file["solution/time"], file["solution/allocation/a"], file["problem/tailissuance"]
end
horizon = last(dates)
announcement = FI.linear_interp(dates, announcements)
aᶜ = @closure t -> t < horizon ? announcement(t) : a∞
@info "Loaded committed announcement" source horizon parameterhash=modelhash(model)

## Numerical inputs
m = range(-8., 8., 51)
xᶜ = range(0.05, 3., 50)
grid = LogitGrid(m, xᶜ)
t = range(0., horizon; length=ceil(Int, horizon / 1.5) + 1)
tolerance = 1e-7
initialtaxratio = 0.5

## Solve
# Continue with the stationary Markov equilibrium after the Ramsey schedule switches to a∞.
terminal = solvestationarynoncommitted(model, a∞, grid, initialtaxratio; tolerance)
solution = solvenoncommitted(model, aᶜ, grid, t, terminal; tolerance)
candidate = noncommittedevaluation(solution, 1)

## Diagnostics
marketgap = maximum(a -> abs(a.allocation.x - energyaggregate(a.allocation.xᵈ, a.allocation.xᶜ, model.energy)), candidate.allocations)
creditgap = maximum(a -> max(a.allocation.L - a.allocation.L̄, zero(a.allocation.L)), candidate.allocations)
optiongap = maximum(max.(candidate.q .* reshape(grid.xᶜ, 1, :) .- candidate.vᶜ, zero(eltype(candidate.u))))
boundarygap = maximum(abs, solution.values[1:length(m):end, 1:4, :] .- solution.values[1:length(m):end, 1:4, end])
Printf.@printf("Calendar horizon %.1f years; time steps %d; stationary tail issuance %.8f\n", horizon, length(t) - 1, a∞)
Printf.@printf("Maximum scaled equations: q=%.3e vd=%.3e vc=%.3e government=%.3e policy=%.3e\n", vec(maximum(solution.residuals; dims=2))...)
Printf.@printf("Maximum hidden gain %.3e; upper-boundary investment %.3e; known-type lower-tail variation %.3e\n", maximum(solution.gain), maximum(solution.upperinvestment), boundarygap)
Printf.@printf("Market residual=%.3e credit violation=%.3e\n", marketgap, creditgap)
Printf.@printf("Installation option-value bound violation=%.3e\n", optiongap)

## Save
filename = savenoncommitted(noncommittedfilename(model), solution) do file
    file["problem/source"] = abspath(source)
end
@info "Saved time-dependent non-committed equilibrium" filename

## Figures
if isinteractive()
    dates = (1, length(t) ÷ 4 + 1, length(t))
    fields = (5, 1, 4)
    titles = ("Non-committed levy / committed levy", "Clean marginal value", "Government payoff")
    units = (L"\tau^{nc}/\tau^c", L"q\;[\mathrm{value}/\mathrm{capacity}]", L"u^{nc}\;[\mathrm{value}]")
    CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=16)
    noncommittedfigure = CairoMakie.Figure(size=(1200, 1200))
    CairoMakie.Label(noncommittedfigure[0, 1:6], "Time-dependent non-committed equilibrium"; fontsize=21)
    for (row, k) in enumerate(dates), (column, field) in enumerate(fields)
        values = reshape(view(solution.values, :, field, k), size(grid))
        limits = field == 5 ? (0., 1.) : extrema(view(solution.values, :, field, :))
        axis = CairoMakie.Axis(noncommittedfigure[row, 2column - 1]; xlabel=L"m=\log(\phi/(1-\phi))", ylabel=L"x_c\;[\mathrm{capacity}]", title="$(titles[column]); t=$(round(t[k]; digits=1)) years")
        panel = CairoMakie.heatmap!(axis, m, xᶜ, values; colorrange=limits, colormap=:viridis)
        CairoMakie.Colorbar(noncommittedfigure[row, 2column], panel; label=units[column])
    end
    CairoMakie.Label(noncommittedfigure[4, 1:6], "Given Ramsey announcement, followed by its constant-issuance tail. Quantities and values are normalised."; fontsize=14)
    noncommittedfigure
end
