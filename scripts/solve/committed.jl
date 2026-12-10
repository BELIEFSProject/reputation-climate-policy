using Revise

## Setup
import ArgParse
import SHA
import Roots
import JLD2
import FastGaussQuadrature
import FastInterpolations as FI
import StaticArrays as SA
import LinearAlgebra as LA
import NLopt
import Optim
import ADTypes
import NonlinearSolve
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
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/committed/dynamics.jl")
includet("../../src/solve/committed/carbon.jl")
includet("../../src/solve/committed/issuance.jl")
includet("../../src/solve/committed/collocation.jl")
includet("../../src/utils/threading.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS, calibrationargumentsettings())
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
nodes, weights = FastGaussQuadrature.gausslaguerre(48)
reference = issuancereference(model, model.dirty.η * model.dirty.kᵈ)
parameters = CommitmentParameters(model, xᶜ₀, nodes, weights, reference)
filename = committedfilename(model, xᶜ₀)
ispath(filename) && error("Refusing to overwrite saved results: $(filename).")

## Solve
horizons = 40:5:320
steps = (8., 4., 2., 1.)
window = 5.
solution, horizonchanges, meshchanges = solvecommitment(parameters, horizons, steps, window; pathtolerance = 1e-3)

## Diagnostics and save
diagnostics = commitmentdiagnostics(parameters, solution)
savecommitment(filename, parameters, solution, diagnostics, horizonchanges, meshchanges, window)
@info "Saved committed solution" filename horizon=last(solution.time) payoff=solution.payoff diagnostics
