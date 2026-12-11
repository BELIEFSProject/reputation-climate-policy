using Revise

## Setup
import JLD2
import Statistics
import ArgParse
import SHA
import Roots
import FastGaussQuadrature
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
includet("../../src/utils.jl")
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/solve/announcement.jl")
includet("../../src/simulate/markov.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

## Policies
# Run from the project root; overrides select the matching saved equilibrium.
options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
source = markovsource(options, calibration)
noncommitted, horizon = loadmarkov(source, Val(:noncommitted))
committed = markovparameters(noncommitted, Val(:committed))
model = noncommitted.model

## Simulate
φ₀ = 0.9
x₀ = noncommitted isa CarbonMarkovParameters ? first(noncommitted.grid.xᶜ) : model.dirty.kᵈ * calibration.initialcleanratio
initialstate = MarkovState(log(φ₀ / (1 - φ₀)), x₀, 0., 0., 0.)
tstops = markovstops(noncommitted)
times = 0.:1.:horizon
trajectories = get(options, :trajectories, 1_000)
seed = get(options, :seed, UInt64(20261202))
dt = get(options, :dt, 0.1)
callback = DE.ContinuousCallback(markovboundary, DE.terminate!; save_positions=(false, true))
ncproblem = DE.SDEProblem(markovdrift, markovdiffusion, initialstate, (0., horizon), noncommitted)
cproblem = DE.SDEProblem(markovdrift, markovdiffusion, initialstate, (0., horizon), committed)
ncensemble = DE.EnsembleProblem(ncproblem)
censemble = DE.EnsembleProblem(cproblem)
ncpaths = DE.solve(ncensemble, SDE.EM(), DE.EnsembleThreads(); trajectories, seed, dt, adaptive=false, saveat=times, tstops, save_everystep=false, callback)
cpaths = DE.solve(censemble, SDE.EM(), DE.EnsembleThreads(); trajectories, seed, dt, adaptive=false, saveat=times, tstops, save_everystep=false, callback)
ensembles = (ncpaths, cpaths)
names = ("noncommitted", "committed")

## Diagnostics
for (name, paths) in zip(names, ensembles)
    if !all(path -> SciMLBase.successful_retcode(path), paths.u)
        error("Failed $(name) simulation.")
    end

    exits = count(path -> path.retcode == SciMLBase.ReturnCode.Terminated, paths.u)
    if verbose >= 2
        @info "Government simulation" government=name trajectories exits horizon
    end
end
filename = savesimulations(simulationfilename("government", model, source), source, ensembles, names, seed, dt)
if verbose >= 1
    @info "Saved simulations" filename
end

## Figures
# Compare all paths over their common support; never condition means on surviving inside the grid.
lasttime = minimum(last(path.t) for paths in ensembles for path in paths.u)
dates = filter(time -> time ≤ lasttime, times)
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1250, 1000))
CairoMakie.Label(figure[0, 1:3], "Paths conditional on the true government type"; fontsize=21)

labels = (L"\phi\;[\mathrm{probability}]", L"x_c\;[\mathrm{TW}]", L"q\;[\mathrm{GDP}/\mathrm{TW}]", L"\tau\;[\mathrm{GDP}/\mathrm{GtCO_2e}]", L"e\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"L\;[\mathrm{value}]", L"\int_0^t e_s\,ds\;[\mathrm{GtCO_2e}]", L"\int_0^t e^{-rs}w_s\,ds\;[\mathrm{value}]", L"\int_0^t e^{-rs}(w_s-\kappa_\tau\tau_s^2/2)\,ds\;[\mathrm{value}]")

axes = [CairoMakie.Axis(figure[fld(k - 1, 3) + 1, mod(k - 1, 3) + 1]; xlabel="Calendar time (years)", ylabel=label) for (k, label) in enumerate(labels)]
for (paths, name, colour) in zip(ensembles, ("Non-committed", "Committed"), ("#D55E00", "#0072B2"))
    states = [path(time) for time in dates, path in paths.u]
    allocations = [markovallocation(states[j, i], paths.u[i].prob.p, dates[j]) for j in eachindex(dates), i in eachindex(paths.u)]
    government = first(paths.u).prob.p.government
    series = (logistic.(getproperty.(states, :ℓ)), getproperty.(states, :xᶜ), issuanceaverage.(a -> a.allocation.q, allocations), issuanceaverage.(a -> markovlevy(government, a), allocations), issuanceaverage.(a -> a.allocation.e, allocations), issuanceaverage.(a -> a.allocation.L, allocations), getproperty.(states, :emissions), getproperty.(states, :welfare), getproperty.(states, :payoff))
    for (axis, data) in zip(axes, series)
        lower = [Statistics.quantile(row, 0.1) for row in eachrow(data)]
        upper = [Statistics.quantile(row, 0.9) for row in eachrow(data)]
        CairoMakie.band!(axis, dates, lower, upper; color=(colour, 0.15))
        CairoMakie.lines!(axis, dates, vec(Statistics.mean(data; dims=2)); color=colour, label=name)
    end
end
CairoMakie.Legend(figure[4, 1:3], first(axes); orientation=:horizontal)
CairoMakie.Label(figure[5, 1:3], "Means and 10–90% path intervals. Monetary values are in reference GDP units. Common support: $(round(last(dates); digits=1)) years."; fontsize=13)
figurefile = joinpath("figures", "simulations", splitext(basename(filename))[1])
mkpath(dirname(figurefile))
CairoMakie.save(figurefile * ".png", figure)
CairoMakie.save(figurefile * ".pdf", figure)
figure
