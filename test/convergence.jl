using Test
import Roots
import Optim
import Printf
import ArgParse
import SHA
import JLD2
import QuadGK
import FastInterpolations as FI
import StaticArrays as SA
import LinearAlgebra as LA
import ForwardDiff
import ADTypes
import SciMLBase
import BoundaryValueDiffEq as BVD
import OrdinaryDiffEq as ODE
import NonlinearSolve
import FastClosures: @closure
import UnPack: @unpack

include("../src/primitives/calibration.jl")
include("../src/primitives/signal.jl")
include("../src/primitives/climate.jl")
include("../src/agents/firm.jl")
include("../src/agents/households.jl")
include("../src/agents/energy.jl")
include("../src/agents/banking.jl")
include("../src/agents/government.jl")
include("../src/solve/equilibrium.jl")
include("../src/solve/model.jl")
include("../src/solve/committed/equilibrium.jl")
include("../src/solve/committed/ces.jl")
include("../src/solve/committed/dynamics.jl")
include("../src/solve/committed/carbon.jl")
include("../src/solve/committed/netzero.jl")
include("../src/solve/committed/solve.jl")
include("../src/solve/committed/diagnostics.jl")
include("../src/solve/noclimate/dynamics.jl")
include("../src/solve/noclimate/observables.jl")
include("../src/solve/nopolicy/solve.jl")
include("../src/utils/arguments.jl")
include("../src/utils/saving.jl")
include("../src/utils/threading.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio

## No climate, additive energy and slack credit
model = GeneralEquilibriumModel(calibration, AdditiveEnergy(), Climate(0.))
trace, origin, steady = solvenoclimate(model, xᶜ₀)
@test trace(origin)[1] ≈ xᶜ₀ atol=1e-9
@test maximum(abs, dynamics(steady, model, 0.)) < 1e-10
Printf.@printf("Additive benchmark: xc %.8f → %.8f; q %.8f → %.8f; steady residual %.3e\n", trace(origin)[1], steady[1], trace(origin)[2], steady[2], maximum(abs, dynamics(steady, model, 0.)))

## No policy, CES energy and endogenous collateral
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), Climate(0.))
path, origin, steady = solvenopolicy(model, xᶜ₀)
@test path(origin)[1] ≈ xᶜ₀ atol=1e-9
@test maximum(abs, dynamics(steady, model, 0.)) < 1e-10
Printf.@printf("CES benchmark: xc %.8f → %.8f; q %.8f → %.8f; steady residual %.3e\n", path(origin)[1], steady[1], path(origin)[2], steady[2], maximum(abs, dynamics(steady, model, 0.)))

## Fixed-date commitment with an investing zero-issuance continuation
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
tail = NetZeroContinuation(solvenetzero(model, xᶜ₀, 1e-5)...)
parameters = NetZeroCommittedParameters(model, xᶜ₀, tail)
reference = committedstationary(model, 0., model.climate.sᶜ₀)
scale = committedscale(parameters, reference)
years = scriptdatebounds(options)
start, deadline = years
T = Float64(deadline - start)
guess = haskey(options, :source) ? loadcollateralguess(options[:source], model, T) : committedguess(parameters, T)
solution, meshchanges = solvecommitment(parameters, guess, scale, T, (21, 41, 81, 161))
@test maximum(abs, solution.resid) <= 1e-8
@test last(meshchanges) <= 1e-4
@test committedfeasibility(solution, scale, model) <= 1e-6
values, residuals = committedvaluation(solution, scale, parameters; tolerance=1e-6)
carbon = committedcarbonbalance(solution, scale, parameters; tolerance=1e-6)
@test maximum(abs, residuals) < 1e-3
@test maximum(abs, carbon) < 1e-3
terminal = SA.SVector{8}(solution(1.)) .* scale
@test committedtailallocation(terminal, parameters).e == 0.
mktempdir() do directory
    filename = joinpath(directory, basename(deadlinefilename("committed", model, xᶜ₀, years)))
    savecommitted(filename, solution, scale, model, values, residuals)
    reload = loadcollateralguess(filename, model, T)
    @test reload(0.) ≈ solution(0.) .* scale
end
@info "Converged fixed-deadline path" deadline residual=maximum(abs, solution.resid) meshchange=last(meshchanges) valuation=residuals carbon
