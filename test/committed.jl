using Test
import ArgParse
import SHA
import Dates
import JLD2
import Roots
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
    @test model.climate.γ == calibration.γ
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
    a = first(committedpolicy(model, u[1], u[3], u[4], u[2], λ[2], λ[3], λ[4]; zguess=parameters.zguess))
    a.welfare + λ[1] * a.investment + λ[2] * (model.household.r * u[2] - a.p) + λ[3] * (model.household.r * u[3] - a.profit) + λ[4] * (model.household.r * u[4] - cleanprofit(a.p, u[1], a.investment, model.clean))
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
        exp(-model.household.r * t) * SA.SVector(a.p, a.profit, cleanprofit(a.p, u[1], a.investment, model.clean))
    end
    integral, error = QuadGK.quadgk(cashflows, zero(origin), -origin; atol=1e-8, rtol=1e-8)
    terminal = first(trace.u)
    presentvalues = integral + exp(model.household.r * origin) * SA.SVector(terminal[2], terminal[3], terminal[4])
    @test presentvalues ≈ SA.SVector(initial[2], initial[3], initial[4]) rtol=1e-7
end

@testset "Infeasible stationary-tail trials" begin
    model = GeneralEquilibriumModel(Calibration(; αᵉ=0.5, ρᵉ=1.0, κτ=0.0))
    xᶜ, vᵈ, q = eps(), 1.093967270380198, 831.4318180277892
    @test_throws DomainError committedtail(model, xᶜ, vᵈ, q)
    parameters = CommittedParameters(model, 0.4, 1.0, ComplementarityBoundary())
    trial = SA.SVector(xᶜ, q, vᵈ, q * xᶜ, 0.0, 0.0, 0.0, 0.0)
    boundary = terminalboundary(trial, parameters)
    @test all(isfinite, boundary)
    @test boundary[4] > 0
    tail = first(committedterminal(trial, parameters))
    @test tail.p ≈ model.household.r * model.clean.c
end

@testset "Green equity and physical equations" begin
    calibration = Calibration(; ζ=1.0, αᵉ=0.5, ρᵉ=1.0, κτ=0.0)
    model = GeneralEquilibriumModel(calibration)
    @test model.government.υ == model.dirty.γᵈ
    @test model.bank.θᶜ == model.bank.θ
    @test !hasproperty(model, :υ)
    @test lendinglimit(1.0, 2.0, model.bank) > lendinglimit(1.0, 0.0, model.bank)
    @test bankequity(1.0, 2.0, model.bank) - liquidityrequirement(lendinglimit(1.0, 2.0, model.bank), 1.0, 2.0, model.bank) ≈ 0 atol=1e-14
    @test w(1.0, 0.4, 0.1, 0.02, 0.8, 1.2, model.household, model.dirty, model.clean, model.government, 0.08) ≈ 0.6962

    # Compare analytical equilibrium derivatives with independent market-clearing perturbations.
    for (xᶜ, vᶜ, τ) in ((0.8, 0.5, 0.08), (0.8, 10.0, 0.08), (0.4, 3.0, 1.0), (0.05, 10.0, 0.02))
        reference = committedtaxallocation(model, xᶜ, 0.6, vᶜ, 4.5, τ)
        inputs = SA.SVector(xᶜ, 0.6, vᶜ, reference.a)
        a = committedallocation(model, inputs[1], inputs[2], inputs[3], 4.5, inputs[4])
        ∂w, ∂p, ∂π = committedderivatives(model, a, 0.0, 0.0)
        @test 0 < a.xᵈ <= model.dirty.kᵈ
        @test 0 <= a.h <= model.dirty.η * a.xᵈ
        @test a.e ≈ model.dirty.η * a.xᵈ - a.h
        @test a.τ ≈ permitprice(a.a, a.p, model.dirty)
        @test a.a >= a.e - 1e-10
        @test a.τ * (a.a - a.e) ≈ 0 atol=1e-10
        @test a.p ≈ reference.p
        @test a.welfare ≈ reference.welfare
        @test a.profit ≈ reference.profit
        for j in 1:4
            h = 1e-6 * max(abs(inputs[j]), 1.0)
            direction = SA.SVector{4}(ntuple(k -> k == j ? h : 0.0, 4))
            left, right = inputs - direction, inputs + direction
            denominator = 2h
            if j == 4 && left[4] < 0
                left = inputs
                denominator = h
            end
            al = committedallocation(model, left[1], left[2], left[3], 4.5, left[4])
            ar = committedallocation(model, right[1], right[2], right[3], 4.5, right[4])
            @test ∂w[j] ≈ (ar.welfare - al.welfare) / denominator rtol=1e-4 atol=1e-7
            @test ∂p[j] ≈ (ar.p - al.p) / denominator rtol=1e-4 atol=1e-7
            @test ∂π[j] ≈ (ar.profit - al.profit) / denominator rtol=1e-4 atol=1e-7
        end
    end

    reference = committedstationary(model, 0.03)
    @test reference.vᶜ ≈ reference.q * reference.xᶜ
    @test reference.p ≈ model.household.r * model.clean.c
    inputs = SA.SVector(reference.xᶜ, reference.vᵈ, reference.q)
    tail, ∂f, ∂g, ∂τ = committedtail(model, inputs[1], inputs[2], inputs[3])
    @test tail.e > 0
    for j in 1:3
        h = 1e-5 * max(abs(inputs[j]), 1.0)
        direction = SA.SVector{3}(ntuple(k -> k == j ? h : 0.0, 3))
        left, right = inputs - direction, inputs + direction
        al = first(committedtail(model, left[1], left[2], left[3]))
        ar = first(committedtail(model, right[1], right[2], right[3]))
        fl = left[2] - al.profit / model.household.r
        fr = right[2] - ar.profit / model.household.r
        @test ∂f[j] ≈ (fr - fl) / (2h) rtol=1e-4 atol=1e-7
        @test ∂g[j] ≈ (ar.welfare - al.welfare) / (2h * model.household.r) rtol=1e-4 atol=1e-7
        @test ∂τ[j] ≈ (ar.τ - al.τ) / (2h) rtol=1e-4 atol=1e-7
    end

    parameters = CommittedParameters(model, 0.4, reference.z, ComplementarityBoundary())
    scale = SA.SVector(1.0, 4.0, 3.125, 4.0, 20.0, 5.0, 6.4, 5.0)
    scaled = ScaledCommittedParameters(parameters, 80.0, scale)
    for (vᵈ, λvᵈ) in ((0.0, -0.2), (0.6, 0.0))
        boundary = SA.SVector(0.4, 4.5, vᵈ, 3.0, 1.0, 0.0, λvᵈ, 0.0)
        @test maximum(abs, initialboundary(boundary, parameters)) < 1e-12
        @test maximum(abs, initialboundary(boundary ./ scale, scaled)) < 1e-12
    end
    u = SA.SVector(0.4, 4.5, 0.6, 3.0, 1.0, -0.1, -0.2, -0.3)
    rhs = @inferred dynamics(u, parameters, 0.0)
    λ = SA.SVector(u[5], u[6], u[7], u[8])
    for j in 1:4
        h = 1e-5 * max(abs(u[j]), 1.0)
        direction = SA.SVector{8}(ntuple(k -> k == j ? h : 0.0, 8))
        slope = (committedhamiltonian(u + direction, λ, parameters) - committedhamiltonian(u - direction, λ, parameters)) / (2h)
        @test rhs[j + 4] ≈ model.household.r * λ[j] - slope rtol=1e-3 atol=1e-6
    end
    du = zeros(8)
    dynamics!(du, collect(u ./ scale), scaled, 0.0)
    @test du ≈ 80 .* rhs ./ scale
    a = first(committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8]))
    @test rhs[4] ≈ model.household.r * u[4] - cleanprofit(a.p, u[1], a.investment, model.clean)
    @test rhs[6] ≈ ((1 - u[8]) * u[2] - u[5]) / model.clean.ξ
    h = 1e-5
    forward = u + h * rhs
    backward = u - h * rhs
    optiondrift = ((forward[4] - forward[2] * forward[1]) - (backward[4] - backward[2] * backward[1])) / (2h)
    @test optiondrift ≈ model.household.r * (u[4] - u[2] * u[1]) - model.clean.ξ * a.investment^2 / 2 atol=1e-8

    endpoint = SA.SVector(inputs[1], inputs[3], inputs[2], inputs[1] * inputs[3], ∂g[1], ∂g[3], ∂g[2], 0.0)
    @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
    @test maximum(abs, terminalboundary(endpoint ./ scale, scaled)) < 1e-8
    # Construct endpoint costates from the constrained terminal Lagrangian.
    λvᶜ, valuationmultiplier, investmentmultiplier = 0.3, 0.2, 0.5
    gradient = ∂g + valuationmultiplier * ∂f - SA.SVector(0, 0, investmentmultiplier)
    endpoint = SA.SVector(inputs[1], inputs[3], inputs[2], inputs[1] * inputs[3], gradient[1] - inputs[3] * λvᶜ, gradient[3] - inputs[1] * λvᶜ, gradient[2], λvᶜ)
    a, issuancemultiplier, recoveredinvestment = committedterminal(endpoint, parameters)
    @test issuancemultiplier ≈ 0 atol=1e-10
    @test recoveredinvestment ≈ investmentmultiplier atol=1e-10
    @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
end

@testset "Welfare-maximising policy bounds" begin
    model = GeneralEquilibriumModel(Calibration(; αᵉ=0.5, ρᵉ=1.0, κτ=0.0))
    for (xᶜ, vᶜ) in ((0.4, 3.0), (0.05, 10.0)), (λq, λvᵈ, λvᶜ) in ((0.0, 0.0, 0.0), (-0.1, -0.2, -0.3), (0.1, 0.2, 0.3), (0.1, -2.0, 0.0))
        selected = first(committedpolicy(model, xᶜ, 0.6, vᶜ, 4.5, λq, λvᵈ, λvᶜ))
        value = selected.welfare - (λq + xᶜ * λvᶜ) * selected.p - λvᵈ * selected.profit
        for issuance in (0.0, model.dirty.η * model.dirty.kᵈ)
            boundary = committedallocation(model, xᶜ, 0.6, vᶜ, 4.5, issuance)
            candidate = boundary.welfare - (λq + xᶜ * λvᶜ) * boundary.p - λvᵈ * boundary.profit
            @test value >= candidate - 1e-8
        end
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
    for issuance in (0.0, 0.2, 0.8, 1.0, 1.2)
        allocation = committedallocation(model, 0.8, 0.6, 3.0, 4.5, issuance)
        @test allocation.a == issuance
        @test allocation.x ≈ allocation.xᶜ + allocation.xᵈ
        @test allocation.e <= issuance + 1e-10
        @test allocation.τ * (issuance - allocation.e) ≈ 0 atol=1e-10
        @test allocation.τ ≈ permitprice(issuance, allocation.p, model.dirty)
    end
    untaxed = committedtaxallocation(model, 0.8, 0.6, 3.0, 4.5, 0.0)
    excess = committedallocation(model, 0.8, 0.6, 3.0, 4.5, 1.2)
    @test excess.τ == 0
    @test excess.p ≈ untaxed.p
    @test excess.welfare ≈ untaxed.welfare
end

@testset "Issuance tail multiplier scaling" begin
    for ζ in (0.5, 2.0)
        model = GeneralEquilibriumModel(Calibration(; ζ, αᵉ=0.5, ρᵉ=1.0, κτ=0.0))
        reference = committedstationary(model, 0.0)
        tail, ∂f, ∂g, ∂τ = committedtail(model, reference.xᶜ, reference.vᵈ, reference.q)
        λvᶜ, valuationmultiplier, issuancemultiplier, investmentmultiplier = 0.3, 0.2, 0.4, 0.5
        gradient = ∂g + valuationmultiplier * ∂f - SA.SVector(0, 0, investmentmultiplier) + issuancemultiplier * ∂τ / ζ
        endpoint = SA.SVector(reference.xᶜ, reference.q, reference.vᵈ, reference.q * reference.xᶜ, gradient[1] - reference.q * λvᶜ, gradient[3] - reference.xᶜ * λvᶜ, gradient[2], λvᶜ)
        parameters = CommittedParameters(model, reference.xᶜ, reference.z, ComplementarityBoundary())
        allocation, recoveredissuance, recoveredinvestment = committedterminal(endpoint, parameters)
        @test recoveredissuance ≈ issuancemultiplier atol=1e-9
        @test recoveredinvestment ≈ investmentmultiplier atol=1e-9
        @test allocation.a ≈ model.dirty.η * allocation.xᵈ atol=1e-10
        @test maximum(abs, terminalboundary(endpoint, parameters)) < 1e-8
    end
end
