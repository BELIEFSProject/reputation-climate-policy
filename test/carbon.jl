using Test
import ArgParse
import SHA
import Roots
import Optim
import JLD2
import QuadGK
import FastGaussQuadrature
import StaticArrays as SA
import LinearAlgebra as LA
import ADTypes
import SciMLBase
import BoundaryValueDiffEq as BVD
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
include("../src/utils/arguments.jl")
include("../src/utils/saving.jl")

@testset "Cumulative damages and units" begin
    calibration = Calibration(parseparameterarguments(["--calibration", "illustrative", "--temperature-damage", "0.01", "--carbon-response", "0.02", "--initial-carbon", "100"]))
    climate = CumulativeClimate(calibration)
    @test climate.sᶜ₀ == 100.
    @test climate.β * climate.sᶜ₀ == 2.
    @test d(climate.sᶜ₀, climate) ≈ 1 - exp(-0.02)
    @test damages(0.1, 100., climate) == damages(0.9, 100., climate)
    @test d(120., climate) > d(100., climate)
    derivative = (d(100. + 1e-4, climate) - d(100. - 1e-4, climate)) / 2e-4
    @test last(damages(0.5, 100., climate)) ≈ derivative rtol=1e-7
    @test damages(0.5, 100., Climate(0.08)) == (0.04, 0.08, 0.)
end

@testset "Infinite carbon continuation, including zero emissions" begin
    nodes, weights = FastGaussQuadrature.gausslaguerre(48)
    climate, r, carbon = CumulativeClimate(0.01, 0.01, 120.), 0.04, 120.
    retained = exp(-climate.γ * (climate.β * carbon)^2 / 2)
    marginal = -climate.γ * climate.β^2 * carbon * retained
    zeroemissions = carboncontinuation(carbon, 0., r, climate, nodes, weights)
    @test zeroemissions ≈ SA.SVector(retained / r, marginal / r, marginal / r^2) rtol=1e-12
    for emissions in (0.1, 0.8)
        integral = carboncontinuation(carbon, emissions, r, climate, nodes, weights)
        direct, quadratureerror = QuadGK.quadgk(t -> exp(-r * t - climate.γ * (climate.β * (carbon + emissions * t))^2 / 2), 0., Inf; atol=1e-11, rtol=1e-11)
        @test integral[1] ≈ direct rtol=1e-10
        ∂sᶜ = (carboncontinuation(carbon + 1e-4, emissions, r, climate, nodes, weights)[1] - carboncontinuation(carbon - 1e-4, emissions, r, climate, nodes, weights)[1]) / 2e-4
        ∂e = (carboncontinuation(carbon, emissions + 1e-5, r, climate, nodes, weights)[1] - carboncontinuation(carbon, emissions - 1e-5, r, climate, nodes, weights)[1]) / 2e-5
        @test integral[2] ≈ ∂sᶜ rtol=1e-6
        @test integral[3] ≈ ∂e rtol=1e-6
    end
    @test carboncontinuation(carbon, 0.8, r, CumulativeClimate(0., 0.01, carbon), nodes, weights) ≈ SA.SVector(1 / r, 0., 0.) rtol=1e-12
end

@testset "Private equilibrium and carbon continuation derivatives" begin
    calibration = Calibration(:illustrative)
    flow = GeneralEquilibriumModel(calibration)
    model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
    nodes, weights = FastGaussQuadrature.gausslaguerre(48)
    reference = committedstationary(model, 0.1, model.climate.sᶜ₀)
    parameters = CumulativeCommittedParameters(model, reference.xᶜ / 2, nodes, weights)
    @test 10 in convergencevariables(parameters)
    @test horizonconverged(parameters, 1e-5, 0.8, 1e-4)
    @test !horizonconverged(parameters, 1e-3, 0., 1e-4)
    original = committedstationary(flow, 0.1)
    @test SA.SVector(reference.xᶜ, reference.q, reference.xᵈ, reference.vᵈ, reference.vᶜ) ≈ SA.SVector(original.xᶜ, original.q, original.xᵈ, original.vᵈ, original.vᶜ)
    point = SA.SVector(reference.xᶜ, reference.vᵈ, reference.q, model.climate.sᶜ₀)
    tail = cumulativetail(parameters, point...)
    @test tail[6] < reference.payoff / model.household.r
    @test tail[7] < 0.
    for j in 1:4
        step = 1e-5 * max(abs(point[j]), 1.)
        left, right = Base.setindex(point, point[j] - step, j), Base.setindex(point, point[j] + step, j)
        derivative = (cumulativetail(parameters, right...)[6] - cumulativetail(parameters, left...)[6]) / (2step)
        @test derivative ≈ (j == 4 ? tail[7] : tail[3][j]) rtol=5e-4 atol=1e-6
    end

    scale = committedscale(parameters, reference)
    guess = committedguess(parameters, reference, 150.)
    @test maximum(abs, initialboundary(guess(0.), parameters)) < 1e-10
    @test maximum(abs, initialboundary(guess(0.) ./ scale, ScaledCommittedParameters(parameters, 150., scale))) < 1e-10
    gradient = tail[3] + 0.2 * tail[2]
    λvᶜ = 0.3
    endpoint = SA.SVector(reference.xᶜ, reference.q, reference.vᵈ, reference.vᶜ, point[4], gradient[1] - reference.q * λvᶜ, gradient[3] - reference.xᶜ * λvᶜ - 0.1, gradient[2], λvᶜ, tail[7])
    @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
    @test maximum(abs, terminalboundary(endpoint ./ scale, ScaledCommittedParameters(parameters, 150., scale))) < 1e-8
    @test abs(last(terminalboundary(Base.setindex(endpoint, endpoint[10] + 0.1, 10), parameters))) > 1e-3
    advanced = committedextension(endpoint, parameters, 20.)
    @test advanced[5] ≈ endpoint[5] + 20 * tail[1].e
    @test terminalvalue(advanced, parameters) < terminalvalue(endpoint, parameters)
    metadata = Dict{String, Any}()
    savecommittedtail!(metadata, endpoint, parameters)
    @test metadata["solution/order"][5] == "sᶜ"
    @test metadata["solution/tail/value"] ≈ tail[6]
    @test metadata["problem/sᶜ₀"] == model.climate.sᶜ₀
end

function carbonhamiltonian(u, λ, a, model)
    allocation = committedallocation(model, u[1], u[3], u[4], u[2], a, u[5])
    drifts = SA.SVector(allocation.investment, model.household.r * u[2] - allocation.pᶜ, model.household.r * u[3] - allocation.profit, model.household.r * u[4] - cleanprofit(allocation.pᶜ, u[1], allocation.investment, model.clean), allocation.e)
    allocation.payoff + LA.dot(λ, drifts)
end

@testset "Canonical equations include the environmental shadow value" begin
    calibration = Calibration(:illustrative)
    model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
    nodes, weights = FastGaussQuadrature.gausslaguerre(48)
    reference = committedstationary(model, 0.1, model.climate.sᶜ₀)
    parameters = CumulativeCommittedParameters(model, reference.xᶜ, nodes, weights)
    u = SA.SVector(reference.xᶜ, reference.q + 0.2, reference.vᵈ, reference.vᶜ, model.climate.sᶜ₀)
    λ = SA.SVector(0.1, -0.03, -0.02, -0.01, -0.2)
    state = SA.SVector(u..., λ...)
    allocation = first(committedpolicy(model, state))
    rhs = dynamics(state, parameters, 0.)
    for j in 1:5
        step = 1e-5 * max(abs(u[j]), 1.)
        left, right = Base.setindex(u, u[j] - step, j), Base.setindex(u, u[j] + step, j)
        derivative = (carbonhamiltonian(right, λ, allocation.a, model) - carbonhamiltonian(left, λ, allocation.a, model)) / (2step)
        @test rhs[j + 5] ≈ model.household.r * λ[j] - derivative rtol=5e-4 atol=2e-6
    end
    @test rhs[5] == allocation.e
end

@testset "Carbon primitives round trip and distinguish initial conditions" begin
    calibration = Calibration(:illustrative)
    model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
    alternative = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration.γᵀ, calibration.β, calibration.sᶜ₀ + 1))
    @test modelhash(model) != modelhash(alternative)
    @test modelhash(model) != modelhash(GeneralEquilibriumModel(calibration))
    mktempdir() do directory
        filename = joinpath(directory, "carbon.jld2")
        JLD2.jldopen(filename, "w") do file
            for name in fieldnames(typeof(model))
                component = getfield(model, name)
                for field in fieldnames(typeof(component))
                    file["parameters/$(name)/$(field)"] = getfield(component, field)
                end
            end
            file["problem/objective"] = "Government payoff maximisation"
            file["solution/normalisedtime"] = [0., 1.]
            file["solution/states"] = hcat(collect(1.:10.), collect(2.:11.))
            file["solution/scale"] = collect(1.:10.)
        end
        @test modelhash(loadmodel(filename)) == modelhash(model)
        guess, scale = loadcommittedguess(filename)
        @test length(guess(0.5)) == 10
        @test guess(0.5) .* scale ≈ SA.SVector{10}(1.5:10.5)
    end
end
