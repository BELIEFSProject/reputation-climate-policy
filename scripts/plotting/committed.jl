using Revise

## Setup
import ArgParse
import SHA
import JLD2
import Roots
import Statistics
import Printf
import SpecialFunctions
import StaticArrays as SA
import FastInterpolations as FI
import CairoMakie
import LaTeXStrings: @L_str
import OrdinaryDiffEq as ODE
import SciMLBase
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
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/simulate/markov.jl")
includet("../../src/simulate/comparison.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
years = scriptdatebounds(options)
start, deadline = years
committedfile = deadlinefilename("committed", model, xᶜ₀, years)
nopolicyfile = deadlinefilename("nopolicy", model, xᶜ₀, years)
noncommittedfile = deadlinefilename("noncommitted", model, xᶜ₀, years)
simulationfile = simulationfilename("government", model, noncommittedfile)
reputationfile = simulationfilename("reputation", model, noncommittedfile)
isfile(committedfile) || error("Committed path not found: $(committedfile). Run scripts/solve/committed.jl with the same calibration.")
isfile(nopolicyfile) || error("No-policy path not found: $(nopolicyfile). Run scripts/solve/nopolicy.jl with the same calibration.")
isfile(simulationfile) || error("Non-committed paths not found: $(simulationfile). Run scripts/simulations/government.jl with the same calibration and deadline.")
isfile(reputationfile) || error("Reputation paths not found: $(reputationfile). Run scripts/simulations/reputation.jl with the same calibration and deadline.")

## Read saved paths
names = (:xᶜ, :investment, :q, :b, :a, :τ, :e, :h, :sᶜ, :xᵈ, :pᶜ, :L, :n, :y, :welfare, :payoff)
labels = (L"x_c\;[\mathrm{capacity}]", L"\dot{x}_c\;[\mathrm{capacity}/\mathrm{year}]", L"q\;[\mathrm{value}/\mathrm{capacity}]", L"b\;[\mathrm{value}]", L"a\;[\mathrm{emissions}/\mathrm{year}]", L"\tau\;[\mathrm{value}/\mathrm{emissions}]", L"e\;[\mathrm{emissions}/\mathrm{year}]", L"h\;[\mathrm{emissions}/\mathrm{year}]", L"s_c\;[\mathrm{emissions}]", L"x_d\;[\mathrm{energy}/\mathrm{year}]", L"p_c\;[\mathrm{value}/\mathrm{energy}]", L"L\;[\mathrm{value}]", L"n\;[\mathrm{labour}/\mathrm{year}]", L"y\;[\mathrm{value}/\mathrm{year}]", L"w\;[\mathrm{value}/\mathrm{year}]", L"g\;[\mathrm{value}/\mathrm{year}]")
before, after, transition, continuation = JLD2.jldopen(committedfile, "r") do file
    before = start .+ file["solution/before/time"]
    after = start .+ file["solution/after/time"]
    transition = map(name -> file["solution/before/$(name)"], names)
    continuation = map(name -> file["solution/after/$(name)"], names)
    before, after, transition, continuation
end
dates, benchmark = JLD2.jldopen(nopolicyfile, "r") do file
    start .+ file["solution/path/time"], map(name -> file["solution/path/$(name)"], names)
end

## Non-committed comparison
parameters, _ = loadmarkov(noncommittedfile, Val(:noncommitted))
tail = loadnetzero(deadlinefilename("netzero", model, xᶜ₀, years))
priors = (0.9, 0.5)
colours = ("#009E73", "#A34786")
groups = map((simulationfile, reputationfile), priors) do file, φ
    filter(path -> isapprox(logistic(path[2][1, 1]), φ), noncommittedpaths(file))
end
counts = map(length, groups)
all(n -> n >= 2, counts) || error("The saved simulations must contain at least two non-committed paths for each initial reputation $(priors).")
support = minimum(last(first(path)) for group in groups for path in group)
tⁿᶜ = filter(t -> t <= support, before .- start)
tailtimes = support >= parameters.deadline ? after .- start : similar(after, 0)
beforeⁿᶜ, afterⁿᶜ = start .+ tⁿᶜ, start .+ tailtimes
responses = map(groups) do paths
    noncommittedcomparison(paths, parameters, tail, names, tⁿᶜ, tailtimes)
end

## Plot
function plotinterval!(axis, t, lower, upper, colour, style)
    isempty(t) && return
    CairoMakie.band!(axis, t, lower, upper; color=(colour, 0.28))
    CairoMakie.lines!(axis, t, lower; color=(colour, 0.85), linewidth=1, linestyle=style)
    CairoMakie.lines!(axis, t, upper; color=(colour, 0.85), linewidth=1, linestyle=style)
end

CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1440, 1150))
CairoMakie.Label(figure[0, 1:4], "Net-zero deadline in $(deadline)"; fontsize=21)
detail = CairoMakie.Figure(size=(1440, 1150))
CairoMakie.Label(detail[0, 1:4], "95% confidence intervals centred on the mean, $(deadline) deadline"; fontsize=21)
styles = (:dash, :dot)
for j in eachindex(names)
    row, column = fld(j - 1, 4) + 1, mod(j - 1, 4) + 1
    axis = CairoMakie.Axis(figure[row, column]; xlabel="Calendar year", ylabel=labels[j], xticks=2025:35:2170, xtickformat=years -> string.(round.(Int, years)))
    CairoMakie.vlines!(axis, [deadline]; color=:grey, linestyle=:dot)
    detailaxis = CairoMakie.Axis(detail[row, column]; xlabel="Calendar year", ylabel=labels[j], xticks=2025:35:2170, xtickformat=years -> string.(round.(Int, years)), ytickformat=values -> [Printf.@sprintf("%.1e", value) for value in values])
    CairoMakie.hlines!(detailaxis, [0.]; color=(:grey, 0.5), linewidth=1)
    CairoMakie.vlines!(detailaxis, [deadline]; color=:grey, linestyle=:dot)
    bounds = map(responses, colours, styles) do (pre, post), colour, style
        plotinterval!(axis, beforeⁿᶜ, getindex.(pre.lower, j), getindex.(pre.upper, j), colour, style)
        plotinterval!(axis, afterⁿᶜ, getindex.(post.lower, j), getindex.(post.upper, j), colour, style)
        edge = plotinterval!(detailaxis, beforeⁿᶜ, getindex.(pre.lower .- pre.mean, j), getindex.(pre.upper .- pre.mean, j), colour, style)
        plotinterval!(detailaxis, afterⁿᶜ, getindex.(post.lower .- post.mean, j), getindex.(post.upper .- post.mean, j), colour, style)
        edge
    end
    line = CairoMakie.lines!(axis, before, transition[j]; color="#0072B2")
    CairoMakie.lines!(axis, after, continuation[j]; color="#0072B2")
    response = map(responses, colours, styles) do (pre, post), colour, style
        series = CairoMakie.lines!(axis, beforeⁿᶜ, getindex.(pre.mean, j); color=colour, linestyle=style)
        CairoMakie.lines!(axis, afterⁿᶜ, getindex.(post.mean, j); color=colour, linestyle=style)
        series
    end
    counterfactual = CairoMakie.lines!(axis, dates, benchmark[j]; color="#D55E00", linestyle=:dashdot)
    if j == 1
        CairoMakie.Legend(figure[5, 1:4], [line, response..., counterfactual], ["Full-information commitment", "Non-committed, φ₀ = 0.9", "Non-committed, φ₀ = 0.5", "No policy"]; orientation=:horizontal)
        CairoMakie.Legend(detail[5, 1:4], [bounds...], ["φ₀ = 0.9", "φ₀ = 0.5"]; orientation=:horizontal)
    end
end
CairoMakie.Label(figure[6, 1:4], "Pointwise 95% confidence intervals for the simulated means (φ₀ = 0.9, n = $(counts[1]) and φ₀ = 0.5, n = $(counts[2])).\nNon-committed issuance is the minimum consistent with its levy."; fontsize=13)
CairoMakie.Label(detail[6, 1:4], "Endpoints are shown relative to each prior’s simulated mean in the units of the corresponding outcome."; fontsize=13)

## Save
figurefile = joinpath("figures", "committed", first(splitext(basename(committedfile))) * "-comparison-ci")
outputs = (figurefile * "-outlined.png", figurefile * "-outlined.pdf", figurefile * "-detail.png", figurefile * "-detail.pdf")
any(ispath, outputs) && error("Refusing to overwrite saved figures: $(figurefile).")
mkpath(dirname(figurefile))
for (output, graphic) in zip(outputs, (figure, figure, detail, detail))
    CairoMakie.save(output, graphic)
end
@info "Saved government comparison" outputs
figure
