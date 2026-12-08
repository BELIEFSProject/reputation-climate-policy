using Test
import Roots
import Optim
import Printf
import ArgParse
import SHA
import JLD2
import QuadGK
import FastGaussQuadrature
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
include("../src/solve/committed/solve.jl")
include("../src/solve/committed/diagnostics.jl")
include("../src/solve/noclimate/dynamics.jl")
include("../src/solve/noclimate/observables.jl")
include("../src/solve/nopolicy/solve.jl")
include("../src/utils/arguments.jl")
include("../src/utils/saving.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
xᶜ₀ = calibration.kᵈ * 0.46 / 3.61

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

## Committed cumulative-carbon problem, small-grid diagnostic
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
nodes, weights = FastGaussQuadrature.gausslaguerre(48)
parameters = CumulativeCommittedParameters(model, xᶜ₀, nodes, weights)
reference = committedstationary(model, 0.1, model.climate.sᶜ₀)
scale = committedscale(parameters, reference)
guess = if haskey(options, :source)
    supplied, previousscale = loadcommittedguess(options[:source])
    previoushorizon = JLD2.jldopen(file -> file["problem/horizon"], options[:source], "r")
    @closure s -> supplied(min(10s / previoushorizon, 1.)) .* previousscale
else
    committedguess(parameters, reference, 10.)
end
filename = joinpath(mktempdir(; cleanup=false), "committed.jld2")
pilot, scale = solvecommitted(parameters, guess, scale, 10.; nodes=7, tolerance=1e-8, maxiters=40, verbose=false)
pilotfilename = joinpath(dirname(filename), "pilot.jld2")
savecommitted(pilotfilename, pilot, scale, model)
@info "Short-horizon candidate retained" pilotfilename
endpoint = SA.SVector{10}(pilot(1.)) .* scale
before = first(committedpolicy(model, endpoint))
after = committedtailallocation(endpoint, parameters)
Printf.@printf("Terminal policy: pre-terminal levy %.8f; continuation levy %.8f; emissions %.8f → %.8f\n", before.τ, after.τ, before.e, after.e)
display([dynamics(SA.SVector{10}(pilot(s)) .* scale, parameters, 10s)[j] / (model.household.r * scale[j]) for s in (0.5, 0.8, 0.9, 0.99, 1.), j in 1:4])
guess = @closure s -> SA.SVector{10}(pilot(s)) .* scale
solution, scale, history = try
    solvecommitted(parameters, guess, scale, 10., 10.; nodes=7, tolerance=1e-8, maxiters=40, horizontolerance=1e-4, horizonlimit=600., verbose=true)
catch failure
    if failure isa Union{CommittedSolveFailure, CommittedHorizonFailure}
        savecommitted(filename, failure.solution, failure.scale, model)
        @info "Unconverged candidate retained for diagnosis" filename
    end
    rethrow()
end
@test maximum(abs, solution.resid) <= 1e-8
@test last(history).change <= 1e-4
@test committedfeasibility(solution, scale, model) <= 1e-6
values, residuals = committedvaluation(solution, scale, model; tolerance=1e-6)
carbon = committedcarbonbalance(solution, scale, parameters; tolerance=1e-6)
@test maximum(abs, residuals) < 1e-3
@test maximum(abs, carbon) < 1e-3
savecommitted(filename, solution, scale, model, values, residuals, history)
@info "Converged carbon path retained" filename horizon=solution.prob.p.horizon residual=maximum(abs, solution.resid) drift=committeddrift(solution, scale) valuation=residuals carbon
