using Revise

## Setup
import ArgParse
import SHA
import JLD2
import Roots
import StaticArrays as SA
import FastInterpolations as FI
import FastGaussQuadrature
import SciMLBase
import OrdinaryDiffEq as ODE

import LinearAlgebra as LA
import SparseArrays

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
includet("../../src/solve/committed/issuance.jl")
includet("../../src/solve/announcement.jl")
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/solve/noncommitted/operator.jl")
includet("../../src/solve/noncommitted/carbon.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

## Announcement
options = parseparameterarguments(ARGS)
source = get(options, :source) do
    calibration = Calibration(options)
    model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
    xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
    committedfilename(model, xᶜ₀)
end
isfile(source) || error("Committed announcement not found: $(source). Run scripts/solve/committed.jl with the same calibration.")
model = loadmodel(source)
announcement, start, xᶜ₀, horizon = loadannouncement(source)
filename = noncommittedfilename(source)
ispath(filename) && error("Refusing to overwrite saved results: $(filename).")

## Grid
sᶜ₀ = model.climate.sᶜ₀
xmax = 1.15 * max(xᶜ₀, issuancereference(model, minimum(announcement.a)).xᶜ, issuancereference(model, model.dirty.η * model.dirty.kᵈ).xᶜ)
m = range(-8., 8.; length=17)
xᶜ = range(xᶜ₀, xmax; length=21)
sᶜ = range(sᶜ₀, sᶜ₀ + 10 * model.dirty.η * model.dirty.kᵈ; length=13)
grid = CarbonGrid(m, xᶜ, sᶜ)
t = announcementmesh(announcement, 2.)
nodes, weights = FastGaussQuadrature.gausslaguerre(48)

## Solve
@info "Solving the non-committed response" source horizon=last(t) grid=size(grid) dates=length(t) threads=Threads.nthreads()
solution = solvenoncommitted(model, announcement, grid, t, nodes, weights)

## Diagnostics
i = argmin(abs.(m))
q, b, u, ratio = view(solution.values, i, :, 1)
initial = noncommittedtaxallocation(model, belief(grid, i), xᶜ₀, q, b, sᶜ₀, solution.aᶜ[1], ratio)
@info "Non-committed initial allocation" φ=belief(grid, i) q b u τᶜ=initial.τᶜ τⁿᶜ=initial.τⁿᶜ emissions=initial.allocation.e
@info "Non-committed equilibrium checks" residual=maximum(solution.residuals) gain=maximum(solution.gain) upperinvestment=maximum(solution.upperinvestment)

## Save
savecarbonnoncommitted(filename, solution, source, start, horizon, announcement)
@info "Saved cumulative-carbon non-committed equilibrium" filename
