using Revise

## Setup
import Dates
import JLD2
import Statistics
import ArgParse
import SHA
import Roots
import Optim
import StaticArrays as SA
import FastInterpolations as FI
import DifferentialEquations as DE
import StochasticDiffEq as SDE
import SciMLBase
import CairoMakie
import LaTeXStrings: @L_str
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
includet("../../src/simulate/markov.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

## Policies
# Run from the project root; overrides select the matching saved equilibrium.
options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration)
source = get(options, :source) do
    noncommittedfilename(model)
end
nodes, xᶜ, t, announcements, values, coordinate = JLD2.jldopen(source, "r") do file
    file["solution/coordinate"], file["solution/xᶜ"], file["solution/time"], file["solution/announcement"], file["solution/values"], file["problem/beliefcoordinate"]
end
model = loadmodel(source)
grid = coordinate == "m" ? LogitGrid(nodes, xᶜ) : NonCommittedGrid(nodes, xᶜ)
dimensions = (length(nodes), length(xᶜ), length(t))
aᶜ = FI.linear_interp(t, announcements)
# Clamping permits trial steps across the grid edge; the callback stops the realised path there.
q = FI.linear_interp((nodes, xᶜ, t), reshape(view(values, :, 1, :), dimensions); extrap=FI.ClampExtrap())
vᵈ = FI.linear_interp((nodes, xᶜ, t), reshape(view(values, :, 2, :), dimensions); extrap=FI.ClampExtrap())
vᶜ = FI.linear_interp((nodes, xᶜ, t), reshape(view(values, :, 3, :), dimensions); extrap=FI.ClampExtrap())
ratio = FI.linear_interp((nodes, xᶜ, t), reshape(view(values, :, 5, :), dimensions); extrap=FI.ClampExtrap())
noncommitted = MarkovParameters(model, grid, aᶜ, q, vᵈ, vᶜ, ratio, Val(:noncommitted))
committed = MarkovParameters(model, grid, aᶜ, q, vᵈ, vᶜ, ratio, Val(:committed))

## Simulate
φ₀, x₀ = 0.9, model.dirty.kᵈ * (0.46 / 3.61) # Initial capacity ratio in Baldwin et al. (2020).
initialstate = MarkovState(log(φ₀ / (1 - φ₀)), x₀, 0., 0., 0.)
horizon = last(t)
times = 0.:1.:horizon
trajectories = get(options, :trajectories, 1_000)
seed = get(options, :seed, UInt64(20261202))
dt = get(options, :dt, 0.1)
callback = DE.ContinuousCallback(markovboundary, DE.terminate!; save_positions=(false, true))
ncproblem = DE.SDEProblem(markovdrift, markovdiffusion, initialstate, (0., horizon), noncommitted)
cproblem = DE.SDEProblem(markovdrift, markovdiffusion, initialstate, (0., horizon), committed)
ncensemble = DE.EnsembleProblem(ncproblem)
censemble = DE.EnsembleProblem(cproblem)
ncpaths = DE.solve(ncensemble, SDE.EM(), DE.EnsembleThreads(); trajectories, seed, dt, adaptive=false, saveat=times, save_everystep=false, callback)
cpaths = DE.solve(censemble, SDE.EM(), DE.EnsembleThreads(); trajectories, seed, dt, adaptive=false, saveat=times, save_everystep=false, callback)
ensembles = (ncpaths, cpaths)
names = ("noncommitted", "committed")

## Diagnostics
for (name, paths) in zip(names, ensembles)
    all(path -> SciMLBase.successful_retcode(path), paths.u) || error("Failed $(name) simulation.")
    exits = count(path -> path.retcode == SciMLBase.ReturnCode.Terminated, paths.u)
    @info "Government simulation" government=name trajectories exits horizon
end
filename = savesimulations(simulationfilename("government", model), source, ensembles, names, seed, dt)
@info "Saved simulations" filename

## Figures
# Compare all paths over their common support; never condition means on surviving inside the grid.
lasttime = minimum(last(path.t) for paths in ensembles for path in paths.u)
dates = filter(time -> time ≤ lasttime, times)
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1250, 1000))
CairoMakie.Label(figure[0, 1:3], "Paths conditional on the true government type"; fontsize=21)

labels = (L"\phi\;[\mathrm{probability}]", L"x_c\;[\mathrm{capacity}]", L"q\;[\mathrm{value}/\mathrm{capacity}]", L"\tau\;[\mathrm{value}/\mathrm{emissions}]", L"e\;[\mathrm{emissions}/\mathrm{year}]", L"L\;[\mathrm{value}]", L"\int_0^t e_s\,ds\;[\mathrm{emissions}]", L"\int_0^t e^{-rs}w_s\,ds\;[\mathrm{value}]", L"\int_0^t e^{-rs}(w_s-\kappa_\tau\tau_s^2/2)\,ds\;[\mathrm{value}]")

axes = [CairoMakie.Axis(figure[fld(k - 1, 3) + 1, mod(k - 1, 3) + 1]; xlabel="Calendar time (years)", ylabel=label) for (k, label) in enumerate(labels)]
for (paths, name, colour) in zip(ensembles, ("Non-committed", "Committed"), ("#D55E00", "#0072B2"))
    states = [path(time) for time in dates, path in paths.u]
    allocations = [markovallocation(states[j, i], paths.u[i].prob.p, dates[j]) for j in eachindex(dates), i in eachindex(paths.u)]
    series = (logistic.(getproperty.(states, :m)), getproperty.(states, :xᶜ), map(a -> a.allocation.q, allocations), map(a -> markovlevy(first(paths.u).prob.p.government, a), allocations), map(a -> a.allocation.e, allocations), map(a -> a.allocation.L, allocations), getproperty.(states, :emissions), getproperty.(states, :welfare), getproperty.(states, :payoff))
    for (axis, data) in zip(axes, series)
        lower = [Statistics.quantile(row, 0.1) for row in eachrow(data)]
        upper = [Statistics.quantile(row, 0.9) for row in eachrow(data)]
        CairoMakie.band!(axis, dates, lower, upper; color=(colour, 0.15))
        CairoMakie.lines!(axis, dates, vec(Statistics.mean(data; dims=2)); color=colour, label=name)
    end
end
CairoMakie.Legend(figure[4, 1:3], first(axes); orientation=:horizontal)
CairoMakie.Label(figure[5, 1:3], "Means and 10–90% path intervals. Quantities and values are normalised. Common support: $(round(last(dates); digits=1)) years."; fontsize=13)
figurefile = joinpath("figures", "simulations", splitext(basename(filename))[1])
mkpath(dirname(figurefile))
CairoMakie.save(figurefile * ".png", figure)
CairoMakie.save(figurefile * ".pdf", figure)
figure
