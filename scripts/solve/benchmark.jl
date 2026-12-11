using Revise

## Setup
import ArgParse
import SHA
import Roots
import Printf
import StaticArrays as SA
import CairoMakie
import LaTeXStrings: @L_str

import SciMLBase
import OrdinaryDiffEq as ODE
import ForwardDiff
import LinearAlgebra as LA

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

includet("../../src/solve/noclimate/dynamics.jl")
includet("../../src/solve/noclimate/observables.jl")

options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
calibration = Calibration(options)
household = Household(calibration)
firm = CESFirm(calibration)
dirty = DirtyEnergy(calibration)
clean = CleanEnergy(calibration)
climate = CumulativeClimate(0., calibration.β, calibration.m₀)
bank = Bank(calibration)
signal = Signal(calibration)
government = Government(calibration)
# This closed-form two-state illustration retains additive energy; the full CES benchmark is solvenopolicy.
model = GeneralEquilibriumModel(household, firm, AdditiveEnergy(), dirty, clean, climate, bank, signal, government)
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio

## Solve
solution, origin, ū = solvenoclimate(model, xᶜ₀)
initialstate = solution(origin)
if verbose >= 1
    Printf.@printf("No-climate benchmark: initial xc=%.8f q=%.8f; terminal xc=%.8f q=%.8f; stationary residual=%.3e\n", initialstate[1], initialstate[2], ū[1], ū[2], maximum(abs, dynamics(ū, model, 0.)))
end

## Figures
times = range(0., max(-origin, 150.); length=501)
allocations = map(t -> noclimateallocation(origin + t <= 0. ? solution(origin + t) : ū, model), times)
reference = noclimateallocation(ū, model)
# Quantities and numeraire values are normalised; flows are annual.
labels = (L"q\;[\mathrm{GDP}/\mathrm{TW}]", L"x_c\;[\mathrm{TW}]", L"x\;[\mathrm{TW}]", L"p\;[\mathrm{GDP}/\mathrm{TW}]", L"z\;[\mathrm{energy}/\mathrm{labour}]", L"n\;[\mathrm{labour}/\mathrm{year}]", L"\omega\;[\mathrm{value}/\mathrm{labour}]", L"y\;[\mathrm{value}/\mathrm{year}]", L"x_d\;[\mathrm{TW}]", L"\dot{x}_c\;[\mathrm{TW}/\mathrm{year}]", L"e\;[\mathrm{GtCO_2e}/\mathrm{year}]", L"L\;[\mathrm{value}]", L"\pi_d\;[\mathrm{value}/\mathrm{year}]", L"\pi_c\;[\mathrm{value}/\mathrm{year}]", L"w\;[\mathrm{value}/\mathrm{year}]")
colour, referencecolour = "#0072B2", "#666666"

CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
benchmarkfigure = CairoMakie.Figure(size=(1440, 1120))
CairoMakie.Label(benchmarkfigure[0, 1:4], "No climate damages: stable transition"; fontsize=21)
for (j, name) in enumerate(fieldnames(eltype(allocations)))
    row, column = fld(j - 1, 4) + 1, mod(j - 1, 4) + 1
    axis = CairoMakie.Axis(benchmarkfigure[row, column]; xlabel="Calendar time (years)", ylabel=labels[j])
    CairoMakie.lines!(axis, times, map(a -> getfield(a, name), allocations); color=colour)
    CairoMakie.hlines!(axis, [getfield(reference, name)]; color=referencecolour, linestyle=:dash)
end
phaseaxis = CairoMakie.Axis(benchmarkfigure[4, 4]; xlabel=labels[2], ylabel=labels[1], title="Phase portrait")
CairoMakie.lines!(phaseaxis, map(a -> a.xᶜ, allocations), map(a -> a.q, allocations); color=colour)
CairoMakie.scatter!(phaseaxis, [reference.xᶜ], [reference.q]; color=referencecolour, markersize=10)
CairoMakie.Label(benchmarkfigure[5, 1:4], "Blue: computed path; grey dashed lines and point: steady state. Quantities and values are normalised."; fontsize=13)
benchmarkfigure
