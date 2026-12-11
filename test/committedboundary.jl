using Test
import Dates
import JLD2
import SHA
import Roots
import FastGaussQuadrature
import Optim
import StaticArrays as SA
import SciMLBase
import ADTypes
import BoundaryValueDiffEq as BVD
import NonlinearSolve
import LinearAlgebra as LA
import QuadGK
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
include("../src/solve/committed/solve.jl")
include("../src/solve/committed/diagnostics.jl")
include("../src/utils/saving.jl")

@testset "Stationary terminal value and investment complementarity" begin
    model = GeneralEquilibriumModel(Calibration())
    reference = committedstationary(model, 0.1)
    allocation, ∂f, ∂g = committedtail(model, reference.xᶜ, reference.vᵈ, reference.q)
    @test terminalvalue(allocation, model) ≈ allocation.payoff / model.household.r
    @test allocation.pᶜ ≈ model.household.r * model.clean.c
    @test allocation.vᵈ ≈ allocation.profit / model.household.r
    @test allocation.vᶜ ≈ allocation.q * allocation.xᶜ
    gradient = ∂g + 0.2 * ∂f
    λvᶜ = 0.3
    endpoint = SA.SVector(allocation.xᶜ, allocation.q, allocation.vᵈ, allocation.vᶜ, gradient[1] - allocation.q * λvᶜ, gradient[3] - allocation.xᶜ * λvᶜ - 0.1, gradient[2], λvᶜ)
    parameters = CommittedParameters(model, allocation.xᶜ)
    @test length(terminalboundary(endpoint, parameters)) == 4
    @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
    wrong = Base.setindex(endpoint, endpoint[5] + 0.1, 5)
    @test abs(last(terminalboundary(wrong, parameters))) > 1e-4
    scale = committedscale(model, allocation.xᶜ, reference)
    scaled = ScaledCommittedParameters(parameters, 150., scale)
    @test maximum(abs, terminalboundary(endpoint ./ scale, scaled)) < 1e-8
    wrong = Base.setindex(endpoint, endpoint[6] + 0.2, 6)
    @test abs(first(terminalboundary(wrong, parameters))) > 1e-4
    initial = SA.SVector(allocation.xᶜ, 4.5, 0.6, 3., 1., 0., 0., 0.)
    @test maximum(abs, initialboundary(initial ./ scale, scaled)) < 1e-8
    @test abs(initialboundary(Base.setindex(initial, 0.1, 6), parameters)[2]) > 0.01

    # Differentiate the feasible stationary family independently using its levy.
    left, right = committedstationary(model, 0.1 - 1e-5), committedstationary(model, 0.1 + 1e-5)
    derivative = (terminalvalue(right, model) - terminalvalue(left, model)) / 2e-5
    matched = ((endpoint[5] + allocation.q * λvᶜ) * (right.xᶜ - left.xᶜ) + endpoint[7] * (right.vᵈ - left.vᵈ)) / 2e-5
    @test derivative ≈ matched rtol=1e-4 atol=1e-6
    guess = committedguess(model, allocation.xᶜ / 2, reference, 150.)
    @test maximum(abs, initialboundary(guess(0.), CommittedParameters(model, allocation.xᶜ / 2))) < 1e-8
    @test guess(1.)[2] <= model.clean.c
    @test guess(1.)[4] ≈ guess(1.)[2] * guess(1.)[1]
    for s in (0.2, 0.7)
        investment = (guess(s + 1e-5)[1] - guess(s - 1e-5)[1]) / (2e-5 * 150.)
        @test investment ≈ cleaninvestment(guess(s)[2], model.clean) atol=1e-10
    end
end

@testset "Stationary excess capacity has q<c and zero terminal multiplier" begin
    model = GeneralEquilibriumModel(Calibration())
    inputs = (model, 0.1, model.household.r, model.clean.c - 0.5)
    ratio = positivezero(Base.Fix2(stationaryresidual, inputs), 1.)
    reference = terminalallocation(ratio, inputs)
    allocation, ∂f, ∂g = committedtail(model, reference.xᶜ, reference.vᵈ, reference.q)
    gradient = ∂g + 0.2 * ∂f
    λvᶜ = 0.3
    endpoint = SA.SVector(allocation.xᶜ, allocation.q, allocation.vᵈ, allocation.vᶜ, gradient[1] - allocation.q * λvᶜ, gradient[3] - allocation.xᶜ * λvᶜ, gradient[2], λvᶜ)
    parameters = CommittedParameters(model, allocation.xᶜ)
    @test allocation.q < model.clean.c
    @test allocation.investment == 0.
    @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
    for perturbation in (-0.1, 0.1)
        wrong = Base.setindex(endpoint, endpoint[6] + perturbation, 6)
        @test abs(first(terminalboundary(wrong, parameters))) > 1e-4
    end
end

@testset "Stationary policy bounds retain the multiplier signs" begin
    model = GeneralEquilibriumModel(Calibration())
    fulltax = positivezero(τ -> τ - model.dirty.ζ * model.dirty.η * committedstationary(model, τ).xᵈ, 0.1)
    for τ in (0., fulltax)
        reference = committedstationary(model, τ)
        allocation, ∂f, ∂g, ∂τ, ∂a = committedtail(model, reference.xᶜ, reference.vᵈ, reference.q)
        normal = τ == 0. ? ∂τ : ∂a
        @test τ == 0. ? abs(allocation.τ) < 1e-8 : abs(allocation.a) < 1e-8
        for multiplier in (-0.3, 0.3)
            gradient = ∂g + 0.2 * ∂f + multiplier * normal - SA.SVector(0., 0., 0.1)
            endpoint = SA.SVector(allocation.xᶜ, allocation.q, allocation.vᵈ, allocation.vᶜ, gradient[1], gradient[3], gradient[2], 0.)
            residual = terminalboundary(endpoint, CommittedParameters(model, allocation.xᶜ))
            @test multiplier > 0. ? maximum(abs, residual) < 1e-8 : abs(last(residual)) > 1e-4
        end
    end

    @testset "Fast policy and coarse horizon refinement" begin
        model = GeneralEquilibriumModel(Calibration())
        reference = committedstationary(model, 0.1)
        xᶜ₀ = reference.xᶜ / 2
        guess = committedguess(model, xᶜ₀, reference, 10.)
        for s in range(0., 1.; length = 5)
            allocation = first(committedpolicy(model, guess(s)))
            @test 0. <= allocation.a <= model.dirty.η * model.dirty.kᵈ
        end
        untaxed = committedtaxallocation(model, reference.xᶜ, reference.vᵈ, reference.vᶜ, reference.q, 0.)
        @test untaxed.τ == 0.
        @test untaxed.a == model.dirty.η * model.dirty.kᵈ

        scale = committedscale(model, xᶜ₀, reference)
        solution, scale, history = solvecommitted(model, xᶜ₀, guess, scale, 10., 1.; nodes = 7, continuationnodes = 3, tolerance = 1e-8, maxiters = 40, horizontolerance = 10., horizonlimit = 20., verbose = false)
        initial = SA.SVector{8}(solution(0.)) .* scale
        @test initial[6] ≈ 0. atol = 1e-7
        @test length(solution.t) > 5
        @test last(history).nodes == length(solution.t)
        @test last(history).horizon == 11.
    end
end
