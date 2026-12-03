using Test
import Roots
import StaticArrays as SA
import SciMLBase
import ADTypes
import BoundaryValueDiffEq as BVD
import NonlinearSolve
import LinearAlgebra as LA
import QuadGK
import JLD2
import SHA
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

@testset "Stationary issuance derivatives and both policy bounds" begin
    for calibration in (Calibration(), Calibration(; αᵉ=0.5, ρᵉ=1.))
        model = GeneralEquilibriumModel(calibration)
        for tax in (0., model.dirty.ζ * model.dirty.η * model.dirty.kᵈ)
            reference = committedstationary(model, tax)
            inputs = SA.SVector(reference.xᶜ, reference.vᵈ, reference.q)
            a, ∂f, ∂g, ∂τ, ∂a = committedtail(model, inputs...)
            for j in 1:3
                perturbation = SA.SVector(ntuple(k -> k == j ? 1e-5 : 0., 3))
                left, right = first(committedtail(model, (inputs - perturbation)...)), first(committedtail(model, (inputs + perturbation)...))
                @test ∂a[j] ≈ (right.a - left.a) / 2e-5 atol=1e-6 rtol=3e-4
            end
            normal = iszero(tax) ? ∂τ / model.dirty.ζ : ∂a
            gradient = ∂g + 0.2 * ∂f + 0.3 * normal - SA.SVector(0., 0., 0.1)
            endpoint = SA.SVector(a.xᶜ, a.q, a.vᵈ, a.vᶜ, gradient[1], gradient[3], gradient[2], 0.)
            parameters = CommittedParameters(model, a.xᶜ, a.z, ComplementarityBoundary())
            _, policy, investment, gap = committedterminal(endpoint, parameters)
            @test policy ≈ 0.3 atol=1e-8
            @test investment ≈ 0.1 atol=1e-8
            @test abs(gap) <= 1e-9
            @test maximum(abs, terminalboundary(endpoint, parameters)) <= 1e-8
            if !iszero(tax)
                drift = dynamics(endpoint, parameters, 0.)
                nearby = Base.setindex(endpoint, prevfloat(endpoint[2]), 2)
                @test dynamics(nearby, parameters, 0.)[6] ≈ drift[6] atol=1e-12
                inactive = Base.setindex(endpoint, endpoint[2] - 0.01, 2)
                @test iszero(dynamics(inactive, parameters, 0.)[6])
            end
        end
    end
end

model = GeneralEquilibriumModel(Calibration(; ζ=0.05, ρ=-0.5, αᵉ=0.5, ρᵉ=0.5))
solution, scale = solvecommitted(model, 0.4; horizon=1_500., nodes=151, tolerance=1e-8, maxiters=100, verbose=true)
values, residuals = committedvaluation(solution, scale, model)

@testset "Committed full-abatement calibration" begin
    state = SA.SVector{8}(solution(1)) .* scale
    tail, policy, investment, gap = committedterminal(state, solution.prob.p.parameters)
    @info "Full-abatement commitment" retcode=solution.retcode residual=maximum(abs, solution.resid) issuance=tail.a emissions=tail.e dirtyoutput=tail.xᵈ abatement=tail.h policymultiplier=policy investmentmultiplier=investment payoff=values[4] cashflow=maximum(abs, residuals)
    @test SciMLBase.successful_retcode(solution)
    @test maximum(abs, solution.resid) <= 1e-8
    @test abs(tail.a) <= 1e-7
    @test abs(tail.e) <= 1e-7
    @test tail.h ≈ model.dirty.η * tail.xᵈ atol=1e-7
    @test policy >= -1e-7
    @test maximum(abs, residuals) <= 1e-3
    mktempdir() do directory
        filename = joinpath(directory, "commitment.jld2")
        savecommitted(filename, solution, scale, model, values, residuals)
        JLD2.jldopen(filename, "r") do file
            @test abs(file["problem/tailissuance"]) <= 1e-7
            @test abs(file["solution/tail/e"]) <= 1e-7
            @test file["diagnostics/terminalissuancemultiplier"] >= -1e-7
        end
    end
end
