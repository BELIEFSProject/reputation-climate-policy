using Revise

## Setup
import ArgParse
import SHA
import JLD2
import Roots
import FastGaussQuadrature
import Statistics
import Printf
import SpecialFunctions
import StaticArrays as SA
import FastInterpolations as FI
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
includet("../../src/solve/committed/dynamics.jl")
includet("../../src/solve/committed/carbon.jl")
includet("../../src/solve/announcement.jl")
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/simulate/markov.jl")
includet("../../src/simulate/comparison.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
committedfile = get(options, :source) do
    model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
    committedfilename(model, calibration.kᵈ * calibration.initialcleanratio)
end
if !isfile(committedfile)
    error("Committed path not found: $(committedfile). Run scripts/solve/committed.jl.")
end

model = loadmodel(committedfile)
_, start, xᶜ₀, _ = loadannouncement(committedfile)
nopolicyfile = nopolicyfilename(model, xᶜ₀)
noncommittedfile = noncommittedfilename(committedfile)
simulationfile = simulationfilename("government", model, noncommittedfile)
reputationfile = simulationfilename("reputation", model, noncommittedfile)
if !isfile(nopolicyfile)
    error("No-policy path not found: $(nopolicyfile). Run scripts/solve/nopolicy.jl with the same calibration.")
end

if !isfile(simulationfile)
    error("Non-committed paths not found: $(simulationfile). Run scripts/simulations/government.jl with the same calibration.")
end

if !isfile(reputationfile)
    error("Reputation paths not found: $(reputationfile). Run scripts/simulations/reputation.jl with the same calibration.")
end

## Read saved paths
names = (:xᶜ, :investment, :q, :b, :a, :τ, :e, :h, :m, :xᵈ, :pᶜ, :L, :n, :y, :welfare, :payoff)
labels = (L"x_c\;[\mathrm{TW}]", L"\dot{x}_c\;[\mathrm{TW}/\mathrm{year}]", L"q\;[\mathrm{GDP}/\mathrm{TW}]", L"b\;[\mathrm{value}]", L"a\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"\tau\;[\mathrm{GDP}/\mathrm{GtCO_2e}]", L"e\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"h\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"m\;[\mathrm{GtCO_2e}]", L"x_d\;[\mathrm{TW}]", L"p_c\;[\mathrm{GDP}/\mathrm{TW}]", L"L\;[\mathrm{value}]", L"n\;[\mathrm{labour}/\mathrm{year}]", L"y\;[\mathrm{value}/\mathrm{year}]", L"w\;[\mathrm{value}/\mathrm{year}]", L"g\;[\mathrm{value}/\mathrm{year}]")
before, after, transition, continuation, nodal = JLD2.jldopen(committedfile, "r") do file
    before = start .+ file["solution/time"]
    after = start .+ file["solution/tail/path/time"]
    order, nodes = Symbol.(file["solution/order"]), file["solution/states"]
    nodal = map(name -> findfirst(==(name), order), names)
    transition = map(names, nodal) do name, row
        isnothing(row) ? file["solution/path/$(name)"] : nodes[row, :]
    end
    continuation = map(name -> file["solution/tail/path/$(name)"], names)
    before, after, transition, continuation, nodal
end
dates, benchmark = JLD2.jldopen(nopolicyfile, "r") do file
    time = file["solution/path/time"]
    keep = searchsortedlast(time, last(after) - start)
    start .+ time[1:keep], map(name -> file["solution/path/$(name)"][1:keep], names)
end

## Non-committed comparison
parameters, _ = loadmarkov(noncommittedfile, Val(:noncommitted))
priors = (0.9, 0.5)
colours = ("#009E73", "#A34786")
groups = map((simulationfile, reputationfile), priors) do file, φ
    filter(path -> isapprox(logistic(path[2][1, 1]), φ), noncommittedpaths(file))
end
counts = map(length, groups)
if !all(n -> n >= 2, counts)
    error("The saved simulations must contain at least two non-committed paths for each initial reputation $(priors).")
end

support = minimum(last(first(path)) for group in groups for path in group)
tⁿᶜ = 0.:1.:support
datesⁿᶜ = start .+ tⁿᶜ
responses = map(groups) do paths
    noncommittedcomparison(paths, parameters, names, tⁿᶜ)
end

## Plot
function plotinterval!(axis, t, lower, upper, colour, style)
    if isempty(t)
        return
    end

    CairoMakie.band!(axis, t, lower, upper; color=(colour, 0.28))
    CairoMakie.lines!(axis, t, lower; color=(colour, 0.85), linewidth=1, linestyle=style)
    CairoMakie.lines!(axis, t, upper; color=(colour, 0.85), linewidth=1, linestyle=style)
end

CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1440, 1150))
CairoMakie.Label(figure[0, 1:4], "Committed, non-committed and no-policy paths"; fontsize=21)
detail = CairoMakie.Figure(size=(1440, 1150))
CairoMakie.Label(detail[0, 1:4], "95% confidence intervals centred on the mean"; fontsize=21)
styles = (:dash, :dot)
for j in eachindex(names)
    row, column = fld(j - 1, 4) + 1, mod(j - 1, 4) + 1
    axis = CairoMakie.Axis(figure[row, column]; xlabel="Calendar year", ylabel=labels[j], xtickformat=years -> string.(round.(Int, years)))
    CairoMakie.vlines!(axis, [first(after)]; color=:grey, linestyle=:dot)
    detailaxis = CairoMakie.Axis(detail[row, column]; xlabel="Calendar year", ylabel=labels[j], xtickformat=years -> string.(round.(Int, years)), ytickformat=values -> [Printf.@sprintf("%.1e", value) for value in values])
    CairoMakie.hlines!(detailaxis, [0.]; color=(:grey, 0.5), linewidth=1)
    CairoMakie.vlines!(detailaxis, [first(after)]; color=:grey, linestyle=:dot)
    bounds = map(responses, colours, styles) do band, colour, style
        plotinterval!(axis, datesⁿᶜ, getindex.(band.lower, j), getindex.(band.upper, j), colour, style)
        plotinterval!(detailaxis, datesⁿᶜ, getindex.(band.lower .- band.mean, j), getindex.(band.upper .- band.mean, j), colour, style)
    end
    line = if isnothing(nodal[j])
        values = transition[j]
        CairoMakie.stairs!(axis, before, vcat(values, last(values)); color="#0072B2", step=:post)
    else
        CairoMakie.lines!(axis, before, transition[j]; color="#0072B2")
    end
    CairoMakie.lines!(axis, after, continuation[j]; color="#0072B2", linestyle=:dash)
    response = map(responses, colours, styles) do band, colour, style
        CairoMakie.lines!(axis, datesⁿᶜ, getindex.(band.mean, j); color=colour, linestyle=style)
    end
    counterfactual = CairoMakie.lines!(axis, dates, benchmark[j]; color="#D55E00", linestyle=:dashdot)
    if j == 1
        CairoMakie.Legend(figure[5, 1:4], [line, response..., counterfactual], ["Full-information commitment", "Non-committed, φ₀ = 0.9", "Non-committed, φ₀ = 0.5", "No policy"]; orientation=:horizontal)
        CairoMakie.Legend(detail[5, 1:4], [bounds...], ["φ₀ = 0.9", "φ₀ = 0.5"]; orientation=:horizontal)
    end
end
CairoMakie.Label(figure[6, 1:4], "Pointwise 95% confidence intervals for the simulated means (φ₀ = 0.9, n = $(counts[1]) and φ₀ = 0.5, n = $(counts[2])).\nMixed-regime flows are weighted by duration. Non-committed issuance is the minimum consistent with its levy."; fontsize=13)
CairoMakie.Label(detail[6, 1:4], "Endpoints are shown relative to each prior’s simulated mean in the units of the corresponding outcome."; fontsize=13)

## Save
figurefile = joinpath("figures", "committed", first(splitext(basename(committedfile))) * "-comparison-ci")
outputs = (figurefile * "-outlined.png", figurefile * "-outlined.pdf", figurefile * "-detail.png", figurefile * "-detail.pdf")
if any(ispath, outputs)
    error("Refusing to overwrite saved figures: $(figurefile).")
end

mkpath(dirname(figurefile))
for (output, graphic) in zip(outputs, (figure, figure, detail, detail))
    CairoMakie.save(output, graphic)
end
if verbose >= 1
    @info "Saved government comparison" outputs
end
figure
