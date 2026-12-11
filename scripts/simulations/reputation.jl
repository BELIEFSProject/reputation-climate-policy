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
import ColorSchemes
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
parameters, horizon = loadmarkov(source, Val(:noncommitted))
model = parameters.model

## Simulate
priors = (0.1, 0.5, 0.9)
x₀ = parameters isa CarbonMarkovParameters ? first(parameters.grid.xᶜ) : model.dirty.kᵈ * calibration.initialcleanratio
initialstates = [MarkovState(log(φ / (1 - φ)), x₀, 0., 0., 0.) for φ in priors]
tstops = markovstops(parameters)
times = 0.:horizon
trajectories = get(options, :trajectories, 100)
seed = get(options, :seed, UInt64(11148705))
dt = get(options, :dt, 0.1)
callback = DE.ContinuousCallback(markovboundary, DE.terminate!; save_positions=(false, true))
problem = DE.SDEProblem(markovdrift, markovdiffusion, first(initialstates), (0., horizon), parameters)
ensemble = DE.EnsembleProblem(problem; prob_func=(problem, context) -> DE.remake(problem; u0=initialstates[mod1(context.sim_id, length(priors))]), safetycopy=false)
paths = DE.solve(ensemble, SDE.EM(), DE.EnsembleThreads(); trajectories=trajectories * length(priors), seed, dt, adaptive=false, saveat=times, tstops, save_everystep=false, callback)

## Diagnostics
if !all(path -> SciMLBase.successful_retcode(path), paths.u)
    error("Failed reputation simulation.")
end

exits = count(path -> path.retcode == SciMLBase.ReturnCode.Terminated, paths.u)
if verbose >= 2
    @info "Reputation simulations" priors trajectories exits horizon
end
filename = savesimulations(simulationfilename("reputation", model, source), source, (paths,), ("noncommitted",), seed, dt)
if verbose >= 1
    @info "Saved simulations" filename
end

## Figures
lasttime = minimum(last(path.t) for path in paths.u)
dates = filter(time -> time <= lasttime, times)
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1250, 1000))
CairoMakie.Label(figure[0, 1:3], "Initial reputation under a non-committed government"; fontsize=21)
labels = (L"\phi\;[\mathrm{probability}]", L"x_c\;[\mathrm{TW}]", L"q\;[\mathrm{GDP}/\mathrm{TW}]", L"\tau^{nc}\;[\mathrm{GDP}/\mathrm{GtCO_2e}]", L"e\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"L\;[\mathrm{value}]", L"\int_0^t e_s\,ds\;[\mathrm{GtCO_2e}]")
sectorlabels = parameters isa CarbonMarkovParameters ? (L"b\;[\mathrm{value}]", L"x_d\;[\mathrm{TW}]") : (L"v_d\;[\mathrm{value}]", L"v_c\;[\mathrm{value}]")
labels = (labels..., sectorlabels...)
axes = [CairoMakie.Axis(figure[fld(k - 1, 3) + 1, mod(k - 1, 3) + 1]; xlabel="Calendar time (years)", ylabel=label) for (k, label) in enumerate(labels)]

for (k, φ) in enumerate(priors)
    colour = get(ColorSchemes.viridis, φ)
    group = paths.u[k:length(priors):end]
    states = [path(time) for time in dates, path in group]
    allocations = [markovallocation(states[j, i], group[i].prob.p, dates[j]) for j in eachindex(dates), i in eachindex(group)]
    sectorseries = if parameters isa CarbonMarkovParameters
        issuanceaverage.(a -> a.allocation.b, allocations), issuanceaverage.(a -> a.allocation.xᵈ, allocations)
    else
        map(a -> a.allocation.vᵈ, allocations), map(a -> a.allocation.vᶜ, allocations)
    end
    series = (logistic.(getproperty.(states, :ℓ)), getproperty.(states, :xᶜ), issuanceaverage.(a -> a.allocation.q, allocations), issuanceaverage.(a -> a.τⁿᶜ, allocations), issuanceaverage.(a -> a.allocation.e, allocations), issuanceaverage.(a -> a.allocation.L, allocations), getproperty.(states, :emissions), sectorseries...)
    for (axis, data) in zip(axes, series)
        lower = [Statistics.quantile(row, 0.1) for row in eachrow(data)]
        upper = [Statistics.quantile(row, 0.9) for row in eachrow(data)]
        CairoMakie.band!(axis, dates, lower, upper; color=(colour, 0.12))
        CairoMakie.lines!(axis, dates, vec(Statistics.mean(data; dims=2)); color=colour, label="Initial reputation $(φ)")
    end
end
CairoMakie.Legend(figure[4, 1:3], first(axes); orientation=:horizontal)
CairoMakie.Label(figure[5, 1:3], "Means and 10–90% path intervals. Monetary values are in reference GDP units. Common support: $(round(last(dates); digits=1)) years."; fontsize=13)
figurefile = joinpath("figures", "simulations", splitext(basename(filename))[1])
mkpath(dirname(figurefile))
CairoMakie.save(figurefile * ".png", figure)
CairoMakie.save(figurefile * ".pdf", figure)
figure
