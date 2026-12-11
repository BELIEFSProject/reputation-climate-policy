using Test
import Roots
import FastGaussQuadrature
import Optim
import StaticArrays as SA
import SparseArrays
import LinearAlgebra as LA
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

@testset "Expected permit prices and hidden-action filtering" begin
    model = GeneralEquilibriumModel(Calibration(; ρᵉ=1.0, κτ=0.0))
    @test model.government isa CostlessGovernment
    @test model.government isa AbstractGovernment
    @test CostlessGovernment(Calibration()).κτ == 0
    xᶜ, vᵈ, vᶜ, q, aᶜ = 0.4, 0.6, 3.0, 4.5, 0.1
    untaxed = committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, 0.0)
    committed = committedallocation(model, xᶜ, vᵈ, vᶜ, q, aᶜ)
    for φ in (0., 0.25, 0.5, 0.75, 1.)
        a = noncommittedallocation(model, φ, xᶜ, vᵈ, vᶜ, q, aᶜ, model.dirty.η * model.dirty.kᵈ)
        @test a.τⁿᶜ == 0
        @test a.allocation.τ ≈ φ * a.τᶜ
        @test a.allocation.x ≈ xᶜ + a.allocation.xᵈ
        @test a.bφ <= 0
        committeddrift = beliefdrift(a.τᶜ, a.allocation.τ, a.σφ, model.signal)
        @test φ * committeddrift + (1 - φ) * a.bφ ≈ 0 atol=1e-14
        if φ == 0 || φ == 1
            @test a.σφ == a.bφ == 0
            @test a.allocation.p ≈ (φ == 0 ? untaxed.p : committed.p)
        end
    end
    mixed = noncommittedallocation(model, 0.5, xᶜ, vᵈ, vᶜ, q, aᶜ, model.dirty.η * model.dirty.kᵈ)
    averaged = committedallocation(model, xᶜ, vᵈ, vᶜ, q, (aᶜ + model.dirty.η * model.dirty.kᵈ) / 2)
    @test abs(mixed.allocation.p - averaged.p) > 1e-6
end

@testset "General policy evaluation and frozen hidden deviations" begin
    model = GeneralEquilibriumModel(Calibration(; ρᵉ=1.0, κτ=0.0))
    grid = NonCommittedGrid(range(0., 1., 9), range(0.05, 3., 17))
    aᶜ = 0.10532116120556942
    policy = fill(aᶜ + 0.1 * (model.dirty.η * model.dirty.kᵈ - aᶜ), length(grid.φ), length(grid.xᶜ))
    original = copy(policy)
    evaluation = evaluatenoncommitted(model, aᶜ, policy, grid; verbose=false)
    @test policy == original
    @test maximum(evaluation.residuals) <= 1e-8
    @test any(a -> 0 < a.τⁿᶜ < a.τᶜ, evaluation.allocations)
    nc = noncommittedgenerator(Val(:noncommitted), model, grid, evaluation.allocations)
    departure = noncommittedgenerator(Val(:departure), model, grid, evaluation.allocations)
    pooling = noncommittedgenerator(Val(:deviation), model, grid, evaluation.allocations)
    public = noncommittedgenerator(model, grid, evaluation.allocations)
    for sign in (-1, 1)
        u = sign .* repeat(grid.φ, 1, length(grid.xᶜ))
        gains = hiddenpolicygains(model, grid, evaluation.allocations, u)
        @test vec(gains[1]) ≈ (departure - nc) * vec(u) atol=1e-12
        @test vec(gains[2]) ≈ (pooling - nc) * vec(u) atol=1e-12
        @test vec(gains[3]) ≈ (public - nc) * vec(u) atol=1e-12
        expected = map(a -> -sign * model.signal.ϵ / model.signal.σ * a.σφ * a.τⁿᶜ, evaluation.allocations)
        @test gains[1] ≈ expected atol=1e-12
    end
end

@testset "Endogenous policy, pooling indifference and multiple starts" begin
    model = GeneralEquilibriumModel(Calibration(; ρᵉ=1.0, κτ=0.0))
    grid = NonCommittedGrid(range(0., 1., 9), range(0.05, 3., 17))
    aᶜ = 0.10532116120556942
    results = map(start -> solvenoncommitted(model, aᶜ, grid, start; verbose=false), (:departure, :pooling, 0.5))
    for result in results
        @test maximum(result.evaluation.residuals) <= 1e-8
        @test maximum(result.evaluation.gain) <= 1e-7
        @test maximum(abs, result.complementarity) <= 1e-7
        @test all(a -> aᶜ <= a <= model.dirty.η * model.dirty.kᵈ, result.aⁿᶜ)
        @test all(==(model.dirty.η * model.dirty.kᵈ), result.aⁿᶜ[1, :])
        @test all(==(aᶜ), result.aⁿᶜ[end, :])
        @test all(==(:absorbing), result.regions[1, :])
        @test all(==(:absorbing), result.regions[end, :])
        @test all(a -> a.allocation.L <= a.allocation.L̄ + 1e-12, result.evaluation.allocations)
    end
    @test results[2].iterations == 1
    @test results[1].aⁿᶜ == results[2].aⁿᶜ == results[3].aⁿᶜ
    @test all(==(:pooling), results[1].regions[2:end-1, :])
    @test all(a -> iszero(a.σφ), results[1].evaluation.allocations)
    # Weak pooling is accepted without imposing a sign restriction on the reputation derivative.
    @test maximum(abs, results[2].evaluation.∂u) > 1e-3
    restart = solvenoncommitted(model, aᶜ, grid, results[1]; verbose=false)
    @test restart.iterations == 1
    @test restart.aⁿᶜ == results[1].aⁿᶜ
    unregulated = solvenoncommitted(model, model.dirty.η * model.dirty.kᵈ, grid, :departure; verbose=false)
    @test maximum(unregulated.evaluation.gain) == 0
    @test all(==(:uninformative), unregulated.regions[2:end-1, :])
end

@testset "Stationary full-departure policy evaluation" begin
    model = GeneralEquilibriumModel(Calibration(; ρᵉ=1.0, κτ=0.0))
    grid = NonCommittedGrid(range(0., 1., 11), range(0.05, 3., 21))
    candidate = solvefulldeparture(model, 0.10532116120556942, grid; tolerance=1e-8, verbose=false)
    @test maximum(candidate.residuals) <= 1e-8
    @test minimum(candidate.q) > 0
    @test minimum(candidate.vᵈ) >= 0
    @test minimum(candidate.vᶜ) >= 0
    @test maximum(a -> a.allocation.investment, candidate.allocations[:, end]) == 0
    @test maximum(candidate.gain) > 1e-3
    @test candidate.gain[1, :] == candidate.gain[end, :] == zeros(length(grid.xᶜ))
    @test all(a -> a.allocation.L <= a.allocation.L̄ + 1e-12, candidate.allocations)
    public = noncommittedgenerator(model, grid, candidate.allocations)
    nc = noncommittedgenerator(Val(:noncommitted), model, grid, candidate.allocations)
    φ = repeat(grid.φ; outer=length(grid.xᶜ))
    xᶜ = repeat(grid.xᶜ; inner=length(grid.φ))
    @test maximum(abs, public * ones(length(φ))) < 1e-12
    @test maximum(abs, nc * ones(length(φ))) < 1e-12
    @test maximum(abs, public * φ) < 1e-12
    @test nc * φ ≈ map(a -> a.bφ, vec(candidate.allocations)) atol=1e-12
    @test minimum(LA.diag(public)) <= 0
    offdiagonal = public - SparseArrays.spdiagm(0 => LA.diag(public))
    @test minimum(SparseArrays.nonzeros(offdiagonal)) >= 0
    investment = map(a -> a.allocation.investment, vec(candidate.allocations))
    @test public * xᶜ ≈ investment atol=1e-12
    u = vec(candidate.u)
    gain = zeros(length(u))
    for fraction in range(0., 1.; length=11)
        values = similar(u)
        for (k, a) in enumerate(candidate.allocations)
            i, j = Tuple(CartesianIndices(candidate.allocations)[k])
            drift = beliefdrift(fraction * a.τᶜ, a.allocation.τ, a.σφ, model.signal)
            derivative = drift >= 0 ? (candidate.u[min(i + 1, length(grid.φ)), j] - candidate.u[i, j]) / (grid.φ[2] - grid.φ[1]) : (candidate.u[i, j] - candidate.u[max(i - 1, 1), j]) / (grid.φ[2] - grid.φ[1])
            basedrift = a.bφ * (candidate.u[i, j] - candidate.u[max(i - 1, 1), j]) / (grid.φ[2] - grid.φ[1])
            values[k] = drift * derivative - basedrift
        end
        gain .= max.(gain, values)
    end
    @test all(gain .<= vec(candidate.gain) .+ 1e-12)
    # Zero committed levies remove learning and reputation incentives everywhere.
    unregulated = solvefulldeparture(model, model.dirty.η * model.dirty.kᵈ, grid; verbose=false)
    @test maximum(unregulated.gain) == 0
    @test unregulated.u ≈ repeat(unregulated.u[1:1, :]; outer=(length(grid.φ), 1)) atol=1e-10
end
