using Revise

## Setup
import ArgParse
import SHA
import JLD2
import Roots
import StaticArrays as SA
import FastInterpolations as FI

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
includet("../../src/solve/committed/netzero.jl")
includet("../../src/solve/noncommitted/types.jl")
includet("../../src/solve/noncommitted/equilibrium.jl")
includet("../../src/solve/noncommitted/operator.jl")
includet("../../src/solve/noncommitted/carbon.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

## Announcement
options = parseparameterarguments(ARGS)
source = get(options, :source) do
    calibration = Calibration(options)
    model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
    xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
    deadlinefilename("committed", model, xᶜ₀, scriptdatebounds(options))
end
isfile(source) || error("Committed announcement not found: $(source). Run scripts/solve/committed.jl with the same calibration and deadline.")
model = loadmodel(source)
model isa CumulativeModel || error("The announcement must come from the cumulative-carbon committed solver.")
years, xᶜ₀, dates, issuance = JLD2.jldopen(source, "r") do file
    years = (file["problem/startyear"], file["problem/deadline"])
    years, file["problem/xᶜ₀"], file["solution/before/time"], file["solution/before/a"]
end
filename = deadlinefilename("noncommitted", model, xᶜ₀, years)
ispath(filename) && error("Refusing to overwrite saved results: $(filename).")
tail = loadnetzero(deadlinefilename("netzero", model, xᶜ₀, years))
announcement = FI.linear_interp(dates, issuance)

## Grid
T = last(dates)
sᶜ₀ = model.climate.sᶜ₀
reference = committedstationary(model, 0., sᶜ₀)
xmax = 1.15 * max(xᶜ₀, reference.xᶜ, tail.steady[1])
m = range(-8., 8.; length=17)
xᶜ = range(xᶜ₀, xmax; length=21)
sᶜ = range(sᶜ₀, sᶜ₀ + 10 * model.dirty.η * model.dirty.kᵈ; length=13)
grid = CarbonGrid(m, xᶜ, sᶜ)
t = range(0., T; length=ceil(Int, T / 2) + 1)

## Solve
@info "Solving the non-committed response" source deadline=last(years) grid=size(grid) dates=length(t) threads=Threads.nthreads()
solution = solvenoncommitted(model, announcement, grid, t, tail)

## Diagnostics
i = argmin(abs.(m))
q, b, u, ratio = view(solution.values, i, :, 1)
initial = noncommittedtaxallocation(model, belief(grid, i), xᶜ₀, q, b, sᶜ₀, solution.aᶜ[1], ratio)
@info "Non-committed initial allocation" φ=belief(grid, i) q b u τᶜ=initial.τᶜ τⁿᶜ=initial.τⁿᶜ emissions=initial.allocation.e
@info "Non-committed equilibrium checks" residual=maximum(solution.residuals) gain=maximum(solution.gain) upperinvestment=maximum(solution.upperinvestment)

## Save
savecarbonnoncommitted(filename, solution, source, years, dates, issuance)
@info "Saved cumulative-carbon non-committed equilibrium" filename
