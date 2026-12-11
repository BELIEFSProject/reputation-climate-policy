using Test
import Roots
import FastGaussQuadrature
import Optim
import StaticArrays as SA
import SparseArrays
import LinearAlgebra as LA

import ADTypes
import SciMLBase
import NonlinearSolve
import FiniteDiff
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
include("../src/solve/noncommitted/types.jl")
include("../src/solve/noncommitted/equilibrium.jl")
include("../src/solve/noncommitted/operator.jl")
include("../src/solve/noncommitted/solve.jl")
include("../src/solve/noncommitted/policy.jl")
include("../src/solve/noncommitted/stationary.jl")

@testset "Levy-ratio equilibrium and inverse issuance" begin
    model = GeneralEquilibriumModel(Calibration(; ρᵉ=1.0, κτ=0.0))
    for φ in (0., 0.5, 1.), ratio in (0., 0.3, 1.)
        a = fixedstocktaxallocation(model, φ, 0.4, 0.6, 3.0, 4.5, 0.1, ratio)
        @test a.τⁿᶜ ≈ ratio * a.τᶜ
        @test a.allocation.τ ≈ φ * a.τᶜ + (1 - φ) * a.τⁿᶜ
        @test a.allocation.x ≈ a.allocation.xᶜ + a.allocation.xᵈ
        @test a.allocation.L <= a.allocation.L̄ + 1e-12
        if φ < 1
            issuance = (a.allocation.a - φ * 0.1) / (1 - φ)
            @test 0.1 - 1e-12 <= issuance <= model.dirty.η * model.dirty.kᵈ
            @test permitprice(issuance, a.allocation.p, model.dirty) ≈ a.τⁿᶜ atol=1e-12
        end
    end
end

@testset "Simultaneous stationary equations and continuous boundary" begin
    model = GeneralEquilibriumModel(Calibration(; ρᵉ=1.0, κτ=0.0))
    grid = NonCommittedGrid(range(0., 1., 5), range(0.05, 3., 9))
    pooling = solvestationarynoncommitted(model, 0.1, grid, 0.95; verbose=false)
    @test pooling.converged
    @test maximum(pooling.residuals) <= 1e-7
    @test maximum(pooling.evaluation.gain) <= 1e-7
    @test maximum(abs, pooling.evaluation.u[2, :] - pooling.evaluation.u[1, :]) <= 1e-7
    @test all(≈(1), pooling.ratio)
    @test all(==(:pooling), pooling.regions[2:end-1, :])
    @test all(a -> a.τⁿᶜ > 0, pooling.evaluation.allocations)
    @test maximum(a -> a.allocation.investment, pooling.evaluation.allocations[:, end]) <= 1e-7

    singular = falses(length(grid.φ), length(grid.xᶜ))
    singular[2:3, 1:3] .= true
    parameters = NonCommittedStationaryParameters(model, grid, 0.1, singular, pooling.parameters.scale)
    state = copy(pooling.solution.u)
    values = reshape(state, :, 5)
    values[:, 5] .= 0.8
    residual = similar(state)
    stationaryresidual!(residual, state, parameters)
    blocks = reshape(residual, :, 5)
    @test maximum(abs, blocks[:, 1:4]) > 1e-5
    @test maximum(abs, blocks[vec(singular), 5]) < 1e-7
    @test blocks[5, 5] ≈ -0.2
    @test blocks[1, 5] == 0

    # The sparse stencil must include every numerical dependency, including boundary trace equations.
    jacobian = FiniteDiff.finite_difference_jacobian(y -> (r = similar(y); stationaryresidual!(r, y, parameters); r), state)
    coloured = stationaryjacobianprototype(parameters)
    pattern = Matrix(coloured) .!= 0
    @test maximum(abs, jacobian[.!pattern]) < 1e-9
    stationaryjacobian!(coloured, state, parameters)
    @test Matrix(coloured) ≈ jacobian rtol=1e-4 atol=1e-6
    trial = solvestationarynoncommitted(model, 0.1, grid, 0.95, pooling.evaluation; singular, verbose=false)
    @test trial.converged
    @test maximum(trial.residuals) <= 1e-7
    @test maximum(trial.evaluation.gain) <= 1e-7
    @test minimum(trial.ratio) > 0.99
    @test all(==(:pooling), trial.regions[2:end-1, :])
    failed = solvestationarynoncommitted(model, 0.1, grid, 0.8, pooling.evaluation; singular, maxiters=1, verbose=false, check=false)
    @test !failed.converged
    @test maximum(failed.residuals) > 1e-7
    @test_throws ErrorException solvestationarynoncommitted(model, 0.1, grid, 0.8, pooling.evaluation; singular, maxiters=1, verbose=false)
end
