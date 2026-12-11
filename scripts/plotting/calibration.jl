using Revise

## Setup
import ArgParse
import SHA
import Roots
import FastGaussQuadrature
import CairoMakie
import LaTeXStrings: @L_str
import FastInterpolations as FI
import StaticArrays as SA
import LinearAlgebra as LA
import SciMLBase
import OrdinaryDiffEq as ODE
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
includet("../../src/solve/committed/issuance.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS, calibrationargumentsettings())
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
m₀ = model.climate.m₀

## Constant-issuance benchmarks
a = range(0., model.dirty.η * model.dirty.kᵈ, 101)

profiles = threadedmap(a) do issuance
    reference = issuancereference(model, issuance)
    tail = issuancecontinuation(model, issuance, xᶜ₀, reference)
    initial = issuanceallocation(model, issuancepath(model, tail, xᶜ₀, m₀)(0.), issuance)
    xᶜ = max(xᶜ₀, reference.xᶜ)
    stationary = StationaryIssuance(issuance, tail.steady)
    steady = issuanceallocation(model, issuancepath(model, stationary, xᶜ, m₀)(0.), issuance)
    initial, steady
end

initial, steady = first.(profiles), last.(profiles)

## Figures
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1150, 670))
CairoMakie.Label(figure[0, 1:3], "Calibration under constant permit issuance"; fontsize=21)
xlabel = L"a\;[\mathrm{GtCO_2e}/\mathrm{year}]"
labels = (L"x_c\;[\mathrm{TW}]", L"q/c", L"e\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"\tau\;[\mathrm{USD}/\mathrm{tCO_2e}]", L"L/\bar{L}")
outcomes = (p -> p.xᶜ, p -> p.q / model.clean.c, p -> p.e, p -> p.τ / calibration.taxfactor, p -> p.L / p.L̄)
for j in eachindex(labels)
    axis = CairoMakie.Axis(figure[fld(j - 1, 3) + 1, mod1(j, 3)]; xlabel, ylabel=labels[j])
    line = CairoMakie.lines!(axis, a, map(outcomes[j], initial); color="#0072B2")
    limit = CairoMakie.lines!(axis, a, map(outcomes[j], steady); color="#D55E00", linestyle=:dash)
    if j in (2, 5)
        CairoMakie.hlines!(axis, [1.]; color=:grey, linestyle=:dot)
    end
    if j == 1
        CairoMakie.Legend(figure[3, 1:3], [line, limit], ["At inherited capacity", "Stationary private allocation"]; orientation=:horizontal)
    end
end
axis = CairoMakie.Axis(figure[2, 3]; xlabel="Warming (°C)", ylabel="GDP loss (%)")
warming = range(0., 4.; length=101)
CairoMakie.lines!(axis, warming, map(t -> 100 * (1 - d(t / model.climate.β, model.climate)), warming); color="#0072B2")
CairoMakie.vlines!(axis, [model.climate.β * m₀]; color=:grey, linestyle=:dot)

figure

## Save
name = get(options, :calibration, "baldwin")
filename = joinpath("figures", "calibration", name * "-" * modelhash(model))
outputs = (filename * ".png", filename * ".pdf")
if any(ispath, outputs)
    error("Refusing to overwrite saved figures: $(filename).")
end

mkpath(dirname(filename))
for output in outputs
    CairoMakie.save(output, figure)
end
if verbose >= 2
    @info "No-policy calibration" initialcapacity=xᶜ₀ stationarycapacity=last(steady).xᶜ initialinvestment=last(initial).investment initialemissions=last(initial).e
end
if verbose >= 1
    @info "Saved calibration figures" outputs
end
figure


