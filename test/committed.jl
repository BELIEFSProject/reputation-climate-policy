using Test
import ArgParse
import SHA
import Dates
import JLD2
import Roots
import FastGaussQuadrature
import Optim
import StaticArrays as SA
import SciMLBase
import ADTypes
import BoundaryValueDiffEq as BVD
import NonlinearSolve
import OrdinaryDiffEq as ODE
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
include("../src/solve/nopolicy/solve.jl")
include("../src/utils/saving.jl")
include("../src/utils/arguments.jl")

@testset "Explicit primitives and CLI calibration" begin
    calibration = Calibration(parseparameterarguments(["--alpha", "0.4", "--preferred-tax", "50"]))
    model = GeneralEquilibriumModel(calibration)
    @test model.firm.α == 0.4
    @test model.household.r == calibration.r
    @test model.government.τ̄ ≈ 50 * calibration.taxfactor
    @test model.signal.σ == calibration.σ
    @test model.climate.γ == calibration.γᵀ
    model = GeneralEquilibriumModel(Calibration{Float32}(; A=2f0))
    @test model.household.r isa Float32
    @test model.firm.A == 2
    @test model.firm.ρ ≈ Float32(1 - inv(0.46))
    @test model.government.κτ isa Float32
    @test model.signal.σ isa Float32
    @test model.climate.γ isa Float32
end

function committedhamiltonian(u, λ, parameters)
    model = parameters.model
    a = first(committedpolicy(model, u[1], u[3], u[4], u[2], λ[2], λ[3], λ[4]))
    a.payoff + λ[1] * a.investment + λ[2] * (model.household.r * u[2] - a.pᶜ) + λ[3] * (model.household.r * u[3] - a.profit) + λ[4] * (model.household.r * u[4] - cleanprofit(a.pᶜ, u[1], a.investment, model.clean))
end

@testset "Household specialisation and CES market clearing" begin
    @test Household(0.7, 1, 0.04) isa LinearHousehold
    @test Household(0.7, 1 + 1e-9, 0.04) isa Household
    for ϕ in (0.5, 1.0, 2.0)
        model = GeneralEquilibriumModel(Calibration(; ϕ, αᵉ=0.5, ρᵉ=1.0, κτ=0.0))
        household, firm, bank = model.household, model.firm, model.bank
        @test model isa AbstractModel{typeof(household), typeof(firm)}
        for z in (0.2, 1.0, 3.0), employment in (0.4, 1.5)
            p = energyprice(z, employment, household, firm)
            @test p / wage(z, employment, household) ≈ firm.α / (1 - firm.α) * z^(firm.ρ - 1)
            @test inputratio(p, z * employment, model) ≈ z
            @test pricelabour(z, p, model) ≈ employment
        end
        for z in (0.2, 1.0, 3.0), limit in (0.01, 10.0)
            employment = labour(z, limit, household, firm, bank.δᴸ, household.r)
            loans = liquidity(z, employment, household, firm, bank.δᴸ)
            μ = shadowcost(z, employment, household, firm, bank.δᴸ, household.r)
            @test loans <= limit + 1e-12
            @test μ >= -1e-12
            @test μ * (limit - loans) ≈ 0 atol=1e-10
        end
    end
    for T in (Float32, BigFloat)
        household = Household(T(0.7), one(T), T(0.04))
        firm = CESFirm(one(T), T(0.3), T(-0.5))
        z, employment = T(0.8), T(1.2)
        p = energyprice(z, employment, household, firm)
        ratio = inputratio(p, z * employment, household, firm)
        @test household isa LinearHousehold{T}
        @test ratio isa T
        @test ratio ≈ z
    end
    model = GeneralEquilibriumModel(Calibration(; αᵉ=0.5, ρᵉ=1.0, κτ=0.0))
    for issuance in (0.0, 0.2, 0.8)
        allocation = committedallocation(model, 0.8, 0.6, 3.0, 4.5, issuance)
        @test inputratio(allocation.p, allocation.xᶜ + allocation.xᵈ, model) ≈ allocation.z
    end
end

@testset "No-policy comparison with bank constraints" begin
    model = GeneralEquilibriumModel(Calibration(; αᵉ=0.5, ρᵉ=1.0, κτ=0.0))
    trace, origin, steady = solvenopolicy(model, 0.4)
    @test SciMLBase.successful_retcode(trace)
    @test origin < -400
    initial = SA.SVector{4}(trace(origin))
    @test initial[1] ≈ 0.4 atol=1e-8
    @test initial[2] > model.clean.c
    states = map(t -> SA.SVector{4}(trace(origin + t)), (0., 100., 200., 400.))
    allocations = map(u -> committedtaxallocation(model, u[1], u[3], u[4], u[2], zero(u[2])), states)
    @test issorted(map(u -> u[1], states))
    @test all(a -> a.τ == 0 && a.h == 0, allocations)
    @test all(a -> a.L <= a.L̄ + 1e-8, allocations)
    @test first(allocations).μ > 0
    cashflows = t -> begin
        u = trace(origin + t)
        a = committedtaxallocation(model, u[1], u[3], u[4], u[2], zero(u[2]))
        exp(-model.household.r * t) * SA.SVector(a.p, a.profit, cleanprofit(a.pᶜ, u[1], a.investment, model.clean))
    end
    integral, error = QuadGK.quadgk(cashflows, zero(origin), -origin; atol=1e-8, rtol=1e-8)
    terminal = first(trace.u)
    presentvalues = integral + exp(model.household.r * origin) * SA.SVector(terminal[2], terminal[3], terminal[4])
    @test presentvalues ≈ SA.SVector(initial[2], initial[3], initial[4]) rtol=1e-7
end

@testset "No-policy inherited excess capacity" begin
    model = GeneralEquilibriumModel(Calibration(; cˣ=4.))
    reference = committedstationary(model, 0.)
    for xᶜ₀ in (reference.xᶜ, reference.xᶜ * 1.5, model.dirty.kᵈ * 0.46 / 3.61)
        path, origin, steady = solvenopolicy(model, xᶜ₀)
        @test origin == 0.
        @test path(0.) == path(100.) == steady
        @test steady[1] == xᶜ₀
        @test steady[2] <= model.clean.c + 1e-8
        @test maximum(abs, dynamics(steady, model, 0.)) < 1e-8
        allocation = committedtaxallocation(model, steady[1], steady[3], steady[4], steady[2], 0.)
        @test steady[3] ≈ allocation.profit / model.household.r
        @test steady[4] ≈ steady[2] * steady[1]
    end
end

@testset "No-policy investment in the preliminary calibration" begin
    model = GeneralEquilibriumModel(Calibration())
    xᶜ₀ = model.dirty.kᵈ * 0.46 / 3.61
    path, origin, steady = solvenopolicy(model, xᶜ₀)
    initial = SA.SVector{4}(path(origin))
    @test SciMLBase.successful_retcode(path)
    @test initial[1] ≈ xᶜ₀ atol=1e-9
    @test initial[2] > model.clean.c
    @test steady[1] > initial[1]
    @test path(origin + 25.)[1] > initial[1]
    @test_throws ErrorException solvenopolicy(model, xᶜ₀; horizon=0.01)
end

@testset "Interior canonical equations and clean investment value" begin
    model = GeneralEquilibriumModel(Calibration())
    parameters = CommittedParameters(model, 0.4)
    u = SA.SVector(0.4, 4.5, 0.6, 3., 1., 0., 0., 0.)
    @test maximum(abs, initialboundary(u, parameters)) < 1e-8
    rhs = dynamics(u, parameters, 0.)
    λ = SA.SVector{4}(u[5:8])
    for j in 1:4
        direction = SA.SVector{8}(ntuple(k -> k == j ? 1e-5 : 0., 8))
        derivative = (committedhamiltonian(u + direction, λ, parameters) - committedhamiltonian(u - direction, λ, parameters)) / 2e-5
        @test rhs[j + 4] ≈ model.household.r * λ[j] - derivative rtol=1e-3 atol=1e-6
    end
    allocation = first(committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8]))
    @test rhs[1] ≈ (u[2] - model.clean.c) / model.clean.ξ
    @test rhs[4] ≈ model.household.r * u[4] - cleanprofit(allocation.pᶜ, u[1], allocation.investment, model.clean)
    @test rhs[6] ≈ ((1 - u[8]) * u[2] - u[5]) / model.clean.ξ
    forward, backward = u + 1e-5 * rhs, u - 1e-5 * rhs
    optiondrift = ((forward[4] - forward[2] * forward[1]) - (backward[4] - backward[2] * backward[1])) / 2e-5
    @test optiondrift ≈ model.household.r * (u[4] - u[2] * u[1]) - model.clean.ξ * allocation.investment^2 / 2 atol=1e-8
    scale = SA.SVector(1., 4., 3.125, 4., 20., 5., 6.4, 5.)
    scaled = ScaledCommittedParameters(parameters, 80., scale)
    du = zeros(8)
    dynamics!(du, collect(u ./ scale), scaled, 0.)
    @test du ≈ 80 .* rhs ./ scale
end

@testset "Zero investment below the installation threshold" begin
    model = GeneralEquilibriumModel(Calibration())
    parameters = CommittedParameters(model, 0.4)
    u = SA.SVector(0.4, model.clean.c - 0.5, 0.6, 3., 1., 0.2, 0.1, 0.1125)
    rhs = dynamics(u, parameters, 0.)
    allocation = first(committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8]))
    @test allocation.investment == rhs[1] == rhs[6] == 0.
    @test rhs[4] ≈ model.household.r * u[4] - allocation.pᶜ * u[1]
    λ = SA.SVector{4}(u[5:8])
    for j in 1:4
        direction = SA.SVector{8}(ntuple(k -> k == j ? 1e-5 : 0., 8))
        derivative = (committedhamiltonian(u + direction, λ, parameters) - committedhamiltonian(u - direction, λ, parameters)) / 2e-5
        @test rhs[j + 4] ≈ model.household.r * λ[j] - derivative rtol=1e-3 atol=1e-6
    end
end

@testset "Saved objective conventions" begin
    mktempdir() do directory
        states = reshape(collect(1.0:16.0), 8, 2)
        for (j, objective) in enumerate(("", "Cost minimisation", "Welfare maximisation"))
            filename = joinpath(directory, "guess$(j).jld2")
            JLD2.jldopen(filename, "w") do file
                if !isempty(objective)
                    file["problem/objective"] = objective
                end
                file["solution/normalisedtime"] = [0.0, 1.0]
                file["solution/states"] = states
                file["solution/scale"] = ones(8)
            end
            guess, scale = loadcommittedguess(filename)
            expected = 0.75 .* states[:, 1] + 0.25 .* states[:, 2]
            if objective != "Welfare maximisation"
                expected[5:8] .*= -1
            end
            @test guess(0.25) .* scale ≈ expected
            JLD2.jldopen(filename, "r") do file
                @test file["solution/states"] == states
            end
        end
    end
end

@testset "Firm KKT conditions and permit clearing" begin
    dirty = DirtyEnergy(Calibration())
    for p in (0.10, 0.30, 1.0), τ in (0.02, 0.10, 0.80)
        xd = dirtyoutput(p, τ, dirty)
        h = dirtyabatement(τ, xd, dirty)
        profit = dirtyprofit(p, τ, xd, dirty)
        @test 0 <= xd <= dirty.kᵈ
        @test 0 <= h <= dirty.η * xd
        for trialxd in range(0, dirty.kᵈ; length=31), trialh in range(0, dirty.η * trialxd; length=31)
            trialprofit = p * trialxd - dirty.γᵈ * trialxd^2 / 2 - dirty.ζ * trialh^2 / 2 - τ * (dirty.η * trialxd - trialh)
            @test profit >= trialprofit - 1e-12
        end
        if 0 < h < dirty.η * xd && 0 < xd < dirty.kᵈ
            @test dirty.ζ * h ≈ τ
            @test (p - dirty.γᵈ * xd) / dirty.η ≈ τ
        end
        if h < dirty.η * xd
            @test permitprice(dirty.η * xd - h, p, dirty) ≈ τ
        end
    end
    @test dirtyoutput(0.30, 1.0, dirty) > 0
    @test dirtyemissions(1.0, dirtyoutput(0.30, 1.0, dirty), dirty) == 0
end

@testset "Zero-price permits and fixed issuance" begin
    model = GeneralEquilibriumModel(Calibration(; αᵉ=0.5, ρᵉ=1.0, κτ=0.0))
    for issuance in baldwinemissions .* (0.0, 0.2, 0.8, 1.0, 1.2)
        allocation = committedallocation(model, 0.8, 0.6, 3.0, 4.5, issuance)
        @test allocation.a == issuance
        @test allocation.x ≈ allocation.xᶜ + allocation.xᵈ
        @test allocation.e <= issuance + 1e-10
        @test allocation.τ * (issuance - allocation.e) ≈ 0 atol=1e-10
        @test allocation.τ ≈ permitprice(issuance, allocation.p, model.dirty)
    end
    untaxed = committedtaxallocation(model, 0.8, 0.6, 3.0, 4.5, 0.0)
    excess = committedallocation(model, 0.8, 0.6, 3.0, 4.5, 1.2 * baldwinemissions)
    @test excess.τ == 0
    @test excess.p ≈ untaxed.p
    @test excess.welfare ≈ untaxed.welfare
end
