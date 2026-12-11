## Setup
import Printf
import JLD2
import ArgParse
import SHA
import Roots
import FastGaussQuadrature
import Optim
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

include("../../src/primitives/calibration.jl")
include("../../src/primitives/signal.jl")
include("../../src/primitives/climate.jl")
include("../../src/agents/firm.jl")
include("../../src/agents/households.jl")
include("../../src/agents/energy.jl")
include("../../src/agents/banking.jl")
include("../../src/agents/government.jl")
include("../../src/solve/equilibrium.jl")
include("../../src/solve/model.jl")
include("../../src/utils.jl")
include("../../src/solve/committed/equilibrium.jl")
include("../../src/solve/committed/ces.jl")
include("../../src/solve/noncommitted/types.jl")
include("../../src/solve/noncommitted/equilibrium.jl")
include("../../src/solve/noncommitted/operator.jl")
include("../../src/solve/noncommitted/solve.jl")
include("../../src/solve/noncommitted/policy.jl")
include("../../src/solve/noncommitted/stationary.jl")
include("../../src/solve/noncommitted/transition.jl")
include("../../src/utils/saving.jl")
include("../../src/utils/arguments.jl")

## Saved announcement
# Reuse the sampled announcement and terminal private values; no Ramsey problem is solved here.
options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration)
source = get(options, :source) do
    noncommittedfilename(model)
end
sourceφ, xᶜ, t, announcements, sourcevalues = JLD2.jldopen(source, "r") do file
    file["solution/φ"], file["solution/xᶜ"], file["solution/time"], file["solution/announcement"], file["solution/values"]
end
φ = range(0., 1., 13)
grid = NonCommittedGrid(φ, xᶜ)
previous = Array{eltype(sourcevalues)}(undef, prod(size(grid)), 5, length(t))
for k in eachindex(t)
    noncommittedguess!(view(previous, :, :, k), grid, sourceφ, view(sourcevalues, :, :, k))
end
model = loadmodel(source)
a∞ = last(announcements)
aᶜ = time -> begin
    j = clamp(searchsortedlast(t, time), 1, length(t) - 1)
    weight = (time - t[j]) / (t[j + 1] - t[j])
    (1 - weight) * announcements[j] + weight * announcements[j + 1]
end
tolerance = 1e-7

## Stationary continuation
values = previous[:, :, end]
ratio = reshape(values[:, 5], size(grid))
guess = evaluatenoncommitted(fixedstocktaxallocation, model, a∞, ratio, grid, values[:, 1:3]; verbose=max(0, verbose - 1))
terminal = solvestationarynoncommitted(model, a∞, grid, ratio, guess; tolerance, verbose)
if verbose >= 2
    Printf.@printf("Original upper-capacity ratios: %s\n", string(round.(ratio[:, end]; digits=5)))
    Printf.@printf("Updated upper-capacity ratios:  %s\n", string(round.(terminal.ratio[:, end]; digits=5)))
end

## Belief refinement
refinedgrid = NonCommittedGrid(range(first(grid.φ), last(grid.φ), 2length(grid.φ) - 1), grid.xᶜ)
refinedvalues = Matrix{eltype(values)}(undef, prod(size(refinedgrid)), 5)
coarsevalues = stationaryvalues(terminal.solution.u, terminal.parameters)
for j in eachindex(grid.xᶜ), i in eachindex(refinedgrid.φ)
    left = clamp(searchsortedlast(grid.φ, refinedgrid.φ[i]), 1, length(grid.φ) - 1)
    weight = (refinedgrid.φ[i] - grid.φ[left]) / (grid.φ[left + 1] - grid.φ[left])
    k = i + (j - 1) * length(refinedgrid.φ)
    node = left + (j - 1) * length(grid.φ)
    for field in 1:5
        refinedvalues[k, field] = (1 - weight) * coarsevalues[node, field] + weight * coarsevalues[node + 1, field]
    end
end
refinedratio = reshape(refinedvalues[:, 5], size(refinedgrid))
refinedguess = evaluatenoncommitted(fixedstocktaxallocation, model, a∞, refinedratio, refinedgrid, refinedvalues[:, 1:3]; verbose=max(0, verbose - 1))
refinedterminal = solvestationarynoncommitted(model, a∞, refinedgrid, refinedratio, refinedguess; tolerance, verbose)
if verbose >= 2
    Printf.@printf("Refined upper-capacity ratios:  %s\n", string(round.(refinedterminal.ratio[:, end]; digits=5)))
    Printf.@printf("Belief refinement: ratio difference %.3e; government-value difference %.3e\n", maximum(abs, refinedterminal.ratio[1:2:end, :] - terminal.ratio), maximum(abs, refinedterminal.evaluation.u[1:2:end, :] - terminal.evaluation.u))
end

## Time-dependent solution
solution = solvenoncommitted(model, aᶜ, grid, t, terminal; tolerance, verbose)
filename = savenoncommitted(noncommittedfilename(model), solution) do file
    file["problem/source"] = abspath(source)
end
if verbose >= 1
    Printf.@printf("Time-dependent residual %.3e; hidden gain %.3e\n", maximum(solution.residuals), maximum(solution.gain))
end
if verbose >= 1
    @info "Saved corrected non-committed equilibrium" filename
end

## Figures
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=16)
figure = CairoMakie.Figure(size=(1200, 1000))
CairoMakie.Label(figure[0, 1:6], "Belief discretisation: original and separate transition rates"; fontsize=21)
for (column, k) in enumerate((1, length(t) ÷ 4 + 1, length(t)))
    for (row, fields) in enumerate((previous, solution.values))
        axis = CairoMakie.Axis(figure[row, 2column - 1]; xlabel=L"\phi", ylabel=L"x_c\;[\mathrm{TW}]", title="$(row == 1 ? "Original" : "Separate rates"); t=$(round(t[k]; digits=1)) years")
        panel = CairoMakie.heatmap!(axis, grid.φ, grid.xᶜ, reshape(view(fields, :, 5, k), size(grid)); colorrange=(0., 1.), colormap=:viridis)
        CairoMakie.Colorbar(figure[row, 2column], panel; label=L"\tau^{nc}/\tau^c")
    end
end
axis = CairoMakie.Axis(figure[3, 1:6]; xlabel=L"\phi", ylabel=L"\tau^{nc}/\tau^c", title="Stationary policy at the upper capacity boundary")
CairoMakie.lines!(axis, grid.φ, ratio[:, end]; label="Original", color="#999999", linestyle=:dash)
CairoMakie.lines!(axis, grid.φ, terminal.ratio[:, end]; label="Separate rates, $(length(grid.φ)) beliefs", color="#0072B2")
CairoMakie.lines!(axis, refinedgrid.φ, refinedterminal.ratio[:, end]; label="Separate rates, $(length(refinedgrid.φ)) beliefs", color="#D55E00")
CairoMakie.axislegend(axis; position=:rt)
figurefile = joinpath("figures", "noncommitted", splitext(basename(filename))[1] * "-beliefs.png")
mkpath(dirname(figurefile))
CairoMakie.save(figurefile, figure)
if verbose >= 1
    @info "Saved belief-grid comparison" figurefile
end
