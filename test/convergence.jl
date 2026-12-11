using Test
import Roots
import FastGaussQuadrature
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
include("../src/utils.jl")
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
include("../src/utils/threading.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio

## No climate, additive energy and slack credit
model = GeneralEquilibriumModel(calibration, AdditiveEnergy(), CumulativeClimate(0., calibration.β, calibration.m₀))
trace, origin, steady = solvenoclimate(model, xᶜ₀)
@test trace(origin)[1] ≈ xᶜ₀ atol=1e-9
@test maximum(abs, dynamics(steady, model, 0.)) < 1e-10
Printf.@printf("Additive benchmark: xc %.8f → %.8f; q %.8f → %.8f; steady residual %.3e\n", trace(origin)[1], steady[1], trace(origin)[2], steady[2], maximum(abs, dynamics(steady, model, 0.)))

## No policy, CES energy and endogenous collateral
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(0., calibration.β, calibration.m₀))
path, origin, steady = solvenopolicy(model, xᶜ₀)
@test path(origin)[1] ≈ xᶜ₀ atol=1e-9
@test maximum(abs, dynamics(steady, model, 0.)) < 1e-10
Printf.@printf("CES benchmark: xc %.8f → %.8f; q %.8f → %.8f; steady residual %.3e\n", path(origin)[1], steady[1], path(origin)[2], steady[2], maximum(abs, dynamics(steady, model, 0.)))
