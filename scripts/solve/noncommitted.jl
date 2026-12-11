using Revise

## Setup
import ArgParse
import SHA
import JLD2
import Roots
import StaticArrays as SA
import FastInterpolations as FI
import FastGaussQuadrature
import ADTypes
import FiniteDiff
import NonlinearSolve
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
includet("../../src/utils.jl")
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
includet("../../src/solve/noncommitted/singular.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

## Announcement
options = parseparameterarguments(ARGS)
verbose = get(options, :verbose, 1)
source = get(options, :source) do
    calibration = Calibration(options)
    model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
    xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
    committedfilename(model, xᶜ₀)
end
if !isfile(source)
    error("Committed announcement not found: $(source). Run scripts/solve/committed.jl with the same calibration.")
end

model = loadmodel(source)
announcement, start, xᶜ₀, horizon = loadannouncement(source)
filename = noncommittedfilename(source)
if ispath(filename)
    error("Refusing to overwrite saved results: $(filename).")
end

## Grid
m₀ = model.climate.m₀
amin = minimum(a -> iszero(a.share) ? a.high : a.low, announcement.a)
xmax = 1.15 * max(xᶜ₀, issuancereference(model, amin).xᶜ, issuancereference(model, model.dirty.η * model.dirty.kᵈ).xᶜ)
ℓ = range(-8., 8., 16)
xᶜ = range(xᶜ₀, xmax, 17)
m = range(m₀, m₀ + 10 * model.dirty.η * model.dirty.kᵈ, 18)
grid = CarbonGrid(ℓ, xᶜ, m)
t = announcementmesh(announcement, 2.)
nodes, weights = defaultquadrature

## Solve
if verbose >= 1
    @info "Solving the non-committed response" source horizon=last(t) grid=size(grid) dates=length(t) threads=Threads.nthreads()
end
solution = solvenoncommitted(model, announcement, grid, t, nodes, weights; verbose)

## Diagnostics
if verbose >= 2
    i = argmin(abs.(ℓ))
    q, b, u, ratio = view(solution.values, i, :, 1)
    initial = carbonallocation(model, belief(grid, i), xᶜ₀, q, b, m₀, announcement(first(t)), ratio)
    @info "Non-committed initial allocation" φ=belief(grid, i) q b u τᶜ=issuanceaverage(a -> a.τᶜ, initial) τⁿᶜ=issuanceaverage(a -> a.τⁿᶜ, initial) emissions=issuanceaverage(a -> a.allocation.e, initial)
end
if verbose >= 1
    @info "Non-committed equilibrium checks" residual=maximum(solution.residuals) gain=maximum(solution.gain) policygap=maximum(solution.policygap) interior=sum(solution.interior) upperinvestment=maximum(solution.upperinvestment)
end

## Save
savecarbonnoncommitted(filename, solution, source, start, horizon, announcement)
if verbose >= 1
    @info "Saved cumulative-carbon non-committed equilibrium" filename
end
