using Revise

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
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/solve/noncommitted/operator.jl")
includet("../../src/solve/noncommitted/solve.jl")
includet("../../src/solve/noncommitted/policy.jl")
includet("../../src/solve/noncommitted/stationary.jl")
includet("../../src/solve/noncommitted/transition.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

## Saved announcement
# Select the saved announcement to reuse; run from the project root.
options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration)
source = get(options, :source) do
    noncommittedfilename(model)
end
φ, xᶜ, t, announcements, previous = JLD2.jldopen(source, "r") do file
    file["solution/φ"], file["solution/xᶜ"], file["solution/time"], file["solution/announcement"], file["solution/values"][:, :, end]
end
model = loadmodel(source)
a∞ = last(announcements)
aᶜ = @closure time -> begin
    j = clamp(searchsortedlast(t, time), 1, length(t) - 1)
    weight = (time - t[j]) / (t[j + 1] - t[j])
    (1 - weight) * announcements[j] + weight * announcements[j + 1]
end

## Numerical inputs
# New numerical inputs: logit half-widths and spacing. Capacity and calendar dates are reused.
domains = (2., 4., 6., 8.)
step = 0.5
tolerance = 1e-7

## Stationary domain refinement
terminals = map(domains) do bound
    grid = LogitGrid(range(-bound, bound; step), xᶜ)
    values = noncommittedguess(grid, φ, previous)
    ratio = reshape(values[:, 5], size(grid))
    ratio[1, :] .= 0
    ratio[end, :] .= 0
    guess = evaluatenoncommitted(fixedstocktaxallocation, model, a∞, ratio, grid, values[:, 1:3]; verbose=max(0, verbose - 1))
    candidate = solvestationarynoncommitted(model, a∞, grid, ratio, guess; tolerance, verbose=max(0, verbose - 1))
    if verbose >= 2
        @info "Stationary logit domain" bound nodes=size(grid) residual=maximum(candidate.residuals) gain=maximum(candidate.evaluation.gain)
    end
    candidate
end
for k in 2:length(terminals)
    earlier, later = terminals[k - 1], terminals[k]
    firstrows = findall(ℓ -> abs(ℓ) <= 2, earlier.parameters.grid.ℓ)
    lastrows = findall(ℓ -> abs(ℓ) <= 2, later.parameters.grid.ℓ)
    Printf.@printf("Logit half-width %.0f → %.0f on |ℓ|≤2: ratio %.3e; government value %.3e; q %.3e\n", domains[k - 1], domains[k], maximum(abs, earlier.ratio[firstrows, :] - later.ratio[lastrows, :]), maximum(abs, earlier.evaluation.u[firstrows, :] - later.evaluation.u[lastrows, :]), maximum(abs, earlier.evaluation.q[firstrows, :] - later.evaluation.q[lastrows, :]))
end

## Time-dependent equilibrium
terminal = last(terminals)
grid = terminal.parameters.grid
solution = solvenoncommitted(model, aᶜ, grid, t, terminal; tolerance, verbose)
filename = savenoncommitted(noncommittedfilename(model), solution) do file
    file["problem/source"] = abspath(source)
    file["diagnostics/logitdomains"] = collect(domains)
    file["diagnostics/logitstep"] = step
    for (k, candidate) in enumerate(terminals)
        file["diagnostics/domain/$(k)/coordinate"] = candidate.parameters.grid.ℓ
        file["diagnostics/domain/$(k)/values"] = stationaryvalues(candidate.solution.u, candidate.parameters)
        file["diagnostics/domain/$(k)/scale"] = collect(candidate.parameters.scale)
        file["diagnostics/domain/$(k)/residuals"] = collect(candidate.residuals)
    end
end
if verbose >= 1
    Printf.@printf("Logit path: residual %.3e; hidden gain %.3e; upper investment %.3e\n", maximum(solution.residuals), maximum(solution.gain), maximum(solution.upperinvestment))
end
if verbose >= 1
    @info "Saved logit equilibrium and domain checks" filename
end

## Figures
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=16)
figure = CairoMakie.Figure(size=(1200, 1000))
CairoMakie.Label(figure[0, 1:6], "Non-committed equilibrium on a logit grid"; fontsize=21)
for (column, k) in enumerate((1, length(t) ÷ 4 + 1, length(t)))
    for (row, field) in enumerate((5, 4))
        axis = CairoMakie.Axis(figure[row, 2column - 1]; xlabel=L"\ell=\log(\phi/(1-\phi))", ylabel=L"x_c\;[\mathrm{TW}]", title="$(field == 5 ? "Levy ratio" : "Government payoff"); t=$(round(t[k]; digits=1)) years")
        limits = field == 5 ? (0., 1.) : extrema(view(solution.values, :, field, :))
        panel = CairoMakie.heatmap!(axis, grid.ℓ, xᶜ, reshape(view(solution.values, :, field, k), size(grid)); colorrange=limits, colormap=:viridis)
        CairoMakie.Colorbar(figure[row, 2column], panel; label=field == 5 ? L"\tau^{nc}/\tau^c" : L"u^{nc}\;[\mathrm{value}]")
    end
end
axis = CairoMakie.Axis(figure[3, 1:6]; xlabel=L"\ell", ylabel=L"\tau^{nc}/\tau^c", title="Stationary domain refinement at the upper capacity boundary")
for (k, candidate) in enumerate(terminals)
    CairoMakie.lines!(axis, candidate.parameters.grid.ℓ, candidate.ratio[:, end]; label="Half-width $(domains[k])", color=CairoMakie.wong_colors()[mod1(k, 7)])
end
CairoMakie.axislegend(axis; position=:rt)
figurefile = joinpath("figures", "noncommitted", splitext(basename(filename))[1] * "-logit.png")
mkpath(dirname(figurefile))
CairoMakie.save(figurefile, figure)
if verbose >= 1
    @info "Saved logit comparison" figurefile
end
figure
