using Test
import Roots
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
include("../src/solve/committed/equilibrium.jl")
include("../src/solve/committed/ces.jl")
include("../src/solve/committed/dynamics.jl")
include("../src/solve/committed/solve.jl")
include("../src/solve/committed/diagnostics.jl")

@testset "Committed boundary regimes satisfy the original KKT conditions" begin
    model = GeneralEquilibriumModel(Calibration())
    for path in (InvestingPath(), SwitchingInvestment()), investment in (InvestmentBoundary(), ExcessCapacity()), abatement in (FullAbatement(), PartialAbatement(), NoAbatement())
        boundary = CommittedBoundary(abatement, investment, path)
        reference = GeneralEquilibriumModel(Calibration(; cˣ=investment isa InvestmentBoundary || path isa InvestingPath ? 4. : 3.6))
        tax = abatement isa FullAbatement ? model.dirty.ζ * model.dirty.η * model.dirty.kᵈ : abatement isa NoAbatement ? 0. : 0.015
        a = committedstationary(reference, tax)
        a, ∂f, ∂g, ∂τ, ∂a = committedtail(model, a.xᶜ, a.vᵈ, a.q)
        ψ = abatement isa PartialAbatement ? 0. : 0.3
        ψI = investment isa InvestmentBoundary ? 0.1 : 0.
        normal = abatement isa NoAbatement ? ∂τ / model.dirty.ζ : ∂a
        gradient = ∂g + 0.2 * ∂f + ψ * normal - SA.SVector(0., 0., ψI)
        endpoint = SA.SVector(a.xᶜ, a.q, a.vᵈ, a.vᶜ, gradient[1], gradient[3], gradient[2], 0.)
        parameters = CommittedParameters(model, a.xᶜ, a.z, boundary)
        scale = SA.SVector(1., 4., 3., 4., 20., 5., 7., 5.)
        p = ScaledCommittedParameters(parameters, 100., scale)
        initial = SA.SVector(a.xᶜ, a.q, a.vᵈ, a.vᶜ, 0., 0., 0., 0.) ./ scale
        @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
        @test maximum(abs, terminalboundary(endpoint ./ scale, p)) < 1e-8
        @test committedboundarygap(initial, endpoint ./ scale, p) < 1e-8
        @test committedterminal(endpoint, parameters)[2] ≈ ψ atol=1e-8
        @test committedterminal(endpoint, parameters)[3] ≈ ψI atol=1e-8
        # A converged equality system with a wrong multiplier sign must be rejected.
        wronggradient = gradient - 0.6 * normal
        wrong = SA.SVector(a.xᶜ, a.q, a.vᵈ, a.vᶜ, wronggradient[1], wronggradient[3], wronggradient[2], 0.)
        @test committedboundarygap(initial, wrong ./ scale, p) > 1e-3
        # The fixed chart has the same derivative on both sides of q=c.
        left, right = Base.setindex(endpoint, endpoint[2] - 1e-5, 2), Base.setindex(endpoint, endpoint[2] + 1e-5, 2)
        ∂left = (terminalboundary(endpoint, parameters) - terminalboundary(left, parameters)) / 1e-5
        ∂right = (terminalboundary(right, parameters) - terminalboundary(endpoint, parameters)) / 1e-5
        @test ∂left ≈ ∂right rtol=2e-3 atol=2e-3
    end
end

@testset "Full-abatement Jacobian exposes an unidentified costate direction" begin
    model = GeneralEquilibriumModel(Calibration(; ζ=0.05, ρᵉ=0.46))
    a = committedstationary(model, 0.05)
    boundary = CommittedBoundary(FullAbatement(), InvestmentBoundary(), InvestingPath())
    guess = s -> SA.SVector(a.xᶜ, a.q, a.vᵈ, a.vᶜ, 0., 0., 0., 0.)
    failure = try
        solvecommitted(model, a.xᶜ, guess, boundary; horizon=50., nodes=6, maxiters=0, verbose=false)
    catch exception
        exception
    end
    @test failure isa CommittedSolveFailure
    decomposition = LA.svd(Matrix(committedjacobian(failure.solution)))
    direction = reshape(decomposition.V[:, end], 8, :)
    @test last(decomposition.S) / first(decomposition.S) < 1e-12
    @test sum(abs2, direction[1:4, :]) < 1e-12
end

@testset "Partial-abatement branch converges under the Baldwin calibration" begin
    model = GeneralEquilibriumModel(Calibration(; ζ=0.05, ρᵉ=0.46))
    boundary = CommittedBoundary(PartialAbatement(), InvestmentBoundary(), InvestingPath())
    xᶜ₀ = model.dirty.kᵈ * (0.46 / 3.61)
    guess = committedguess(model, xᶜ₀, 0.03, 100.)
    boundaries = (boundary, filter(b -> b != boundary, committedboundaries)...)
    solution, scale = solvecommitted(model, xᶜ₀, guess, boundaries; horizon=100., nodes=31, maxiters=20, verbose=false)
    values, residuals = committedvaluation(solution, scale, model)
    tail = first(committedterminal(SA.SVector{8}(last(solution.u)) .* scale, solution.prob.p.parameters))
    @test maximum(abs, solution.resid) < 1e-8
    @test committedboundarygap(solution, scale) < 1e-8
    @test tail.a > 0 && tail.h > 0
    @test maximum(abs, residuals) < 1e-3
    u = SA.SVector{8}(solution(0.1)) .* scale
    parameters = solution.prob.p.parameters
    piecewise = CommittedParameters(model, xᶜ₀, parameters.zguess, ComplementarityBoundary())
    @test dynamics(u, parameters, 10.) ≈ dynamics(u, piecewise, 10.) rtol=1e-12 atol=1e-12
    outside = Base.setindex(u ./ scale, (model.clean.c - 0.01) / scale[2], 2)
    @test committedinvestmentgap([outside], solution.prob.p) > 1e-3
end
