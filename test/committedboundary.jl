using Test
import Dates
import JLD2
import SHA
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
include("../src/utils/saving.jl")

@testset "Interior stationary terminal value and tangent condition" begin
    model = GeneralEquilibriumModel(Calibration())
    reference = committedstationary(model, 0.1)
    allocation, ∂f, ∂g = committedtail(model, reference.xᶜ, reference.vᵈ, reference.q)
    @test terminalvalue(allocation, model) ≈ allocation.payoff / model.household.r
    @test allocation.pᶜ ≈ model.household.r * model.clean.c
    @test allocation.vᵈ ≈ allocation.profit / model.household.r
    @test allocation.vᶜ ≈ allocation.q * allocation.xᶜ
    gradient = ∂g + 0.2 * ∂f
    λvᶜ = 0.3
    endpoint = SA.SVector(allocation.xᶜ, allocation.q, allocation.vᵈ, allocation.vᶜ, gradient[1] - allocation.q * λvᶜ, 0.7, gradient[2], λvᶜ)
    parameters = CommittedParameters(model, allocation.xᶜ)
    @test length(terminalboundary(endpoint, parameters)) == 4
    @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
    wrong = Base.setindex(endpoint, endpoint[5] + 0.1, 5)
    @test abs(last(terminalboundary(wrong, parameters))) > 1e-4
    scale = committedscale(model, allocation.xᶜ, reference)
    scaled = ScaledCommittedParameters(parameters, 150., scale)
    @test terminalboundary(endpoint ./ scale, scaled) ≈ terminalboundary(endpoint, parameters) ./ SA.SVector(scale[2], scale[3], scale[4], scale[5]) atol=1e-12
    initial = SA.SVector(allocation.xᶜ, 4.5, 0.6, 3., 1., 0., 0., 0.)
    @test maximum(abs, initialboundary(initial ./ scale, scaled)) < 1e-12

    # Differentiate the feasible stationary family independently using its levy.
    left, right = committedstationary(model, 0.1 - 1e-5), committedstationary(model, 0.1 + 1e-5)
    derivative = (terminalvalue(right, model) - terminalvalue(left, model)) / 2e-5
    matched = ((endpoint[5] + allocation.q * λvᶜ) * (right.xᶜ - left.xᶜ) + endpoint[7] * (right.vᵈ - left.vᵈ)) / 2e-5
    @test derivative ≈ matched rtol=1e-4 atol=1e-6
    guess = committedguess(model, allocation.xᶜ / 2, reference, 150.)
    @test maximum(abs, initialboundary(guess(0.), CommittedParameters(model, allocation.xᶜ / 2))) < 1e-12
    @test maximum(abs, terminalboundary(guess(1.), parameters)) < 1e-8
end
