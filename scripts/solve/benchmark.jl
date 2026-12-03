using Revise

## Setup
import ArgParse
import SHA
import Roots
import Printf
import StaticArrays as SA
import CairoMakie
import LaTeXStrings: @L_str

import ADTypes
import SciMLBase
import BoundaryValueDiffEq as BVD
import OrdinaryDiffEq as ODE
import NonlinearSolve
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
calibration = Calibration(options)
household = Household(calibration)
firm = CESFirm(calibration)
dirty = DirtyEnergy(calibration)
clean = CleanEnergy(calibration)
climate = Climate(calibration)
bank = Bank(calibration)
signal = Signal(calibration)
government = Government(calibration)
# This closed-form two-state illustration retains additive energy; the full CES benchmark is solvenopolicy.
model = GeneralEquilibriumModel(household, firm, AdditiveEnergy(), dirty, clean, climate, bank, signal, government)
xᶜ₀ = calibration.kᵈ * (0.46 / 3.61) # Initial capacity ratio in Baldwin et al. (2020).

## Equilibrium
p̄ = household.r * clean.c

z̄ = ((((1 + household.r * bank.δᴸ) * p̄ / (firm.A * firm.α))^(firm.ρ / (1 - firm.ρ)) - firm.α) / (1 - firm.α))^(-1 / firm.ρ)

n̄ = ((1 - firm.α) * p̄ / (firm.α * household.ν)) * z̄^(1 - firm.ρ)

x̄ = z̄ * n̄
x̄ᵈ = p̄ / dirty.γᵈ
x̄ᶜ = x̄ - x̄ᵈ
q̄ = p̄ / household.r

## Simulation
ū = SA.SVector(x̄ᶜ, q̄)
# Differentiate static clearing and take the positive-investment side at q=c.
∂zp = ForwardDiff.derivative(z -> energyprice(z, unconstrainedlabour(z, household, firm, household.r, bank.δᴸ), household, firm), z̄)
∂zr = ForwardDiff.derivative(Base.Fix2(noclimateresidual, (x̄ᶜ, model)), z̄)
J = SA.SMatrix{2, 2}(
    0.,             -∂zp / ∂zr, 
    1 / clean.ξ,    household.r
)
λ, V = LA.eigen(J)
v₋ = SA.SVector{2}(V[:, argmin(λ)])
v₋ = v₋[1] > 0 ? -v₋ : v₋
initialstate = ū + 1e-2v₋

## ODE Problem
problem = ODE.ODEProblem(dynamics, ū, (0., 1.), model)

solution = ODE.solve(problem; u0=initialstate, tspan=(0., -10_000.), callback=noclimatecallback())

## Figures
times = range(minimum(solution.t), maximum(solution.t); length=501)
allocations = map(t -> noclimateallocation(solution(t), model), times)
reference = noclimateallocation(ū, model)
# Quantities and numeraire values are normalised; flows are annual.
labels = (L"q\;[\mathrm{value}/\mathrm{capacity}]", L"x_c\;[\mathrm{capacity}]", L"x\;[\mathrm{energy}/\mathrm{year}]", L"p\;[\mathrm{value}/\mathrm{energy}]", L"z\;[\mathrm{energy}/\mathrm{labour}]", L"n\;[\mathrm{labour}/\mathrm{year}]", L"\omega\;[\mathrm{value}/\mathrm{labour}]", L"y\;[\mathrm{value}/\mathrm{year}]", L"x_d\;[\mathrm{energy}/\mathrm{year}]", L"\dot{x}_c\;[\mathrm{capacity}/\mathrm{year}]", L"e\;[\mathrm{emissions}/\mathrm{year}]", L"L\;[\mathrm{value}]", L"\pi_d\;[\mathrm{value}/\mathrm{year}]", L"\pi_c\;[\mathrm{value}/\mathrm{year}]", L"w\;[\mathrm{value}/\mathrm{year}]")
colour, referencecolour = "#0072B2", "#666666"

CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
benchmarkfigure = CairoMakie.Figure(size=(1440, 1120))
CairoMakie.Label(benchmarkfigure[0, 1:4], "No climate damages: backward trace"; fontsize=21)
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
