using Test
import Roots
import FastGaussQuadrature
import Optim
import StaticArrays as SA
import LinearAlgebra as LA
import SparseArrays
import FiniteDiff
import ForwardDiff
import ADTypes
import SciMLBase
import NonlinearSolve
import BoundaryValueDiffEq as BVD
import OrdinaryDiffEq as ODE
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
include("../src/solve/noncommitted/types.jl")
include("../src/solve/noncommitted/equilibrium.jl")
include("../src/solve/noncommitted/operator.jl")
include("../src/solve/noncommitted/solve.jl")
include("../src/solve/noncommitted/policy.jl")
include("../src/solve/noncommitted/stationary.jl")
include("../src/solve/nopolicy/solve.jl")

@testset "CES bundle, prices and government implementation cost" begin
    model = GeneralEquilibriumModel(Calibration())
    @test model.government isa Government
    @test model.government isa AbstractGovernment
    @test model.energy isa CESEnergy
    @test EnergyAggregate(Calibration(; αᵉ=0.5, ρᵉ=1.0)) isa AdditiveEnergy
    for ρ in (-0.5, 0.0, 0.5, 0.9)
        energy = CESEnergy(0.5, ρ)
        inputs = [0.6, 0.8]
        g = energyaggregate(inputs..., energy)
        gradient = energymarginals(inputs..., energy)
        @test LA.dot(gradient, inputs) ≈ g
        @test energymarginals(inputs..., energy) ≈ ForwardDiff.gradient(x -> energyaggregate(x..., energy), inputs)
        @test energyhessian(inputs..., energy) ≈ ForwardDiff.hessian(x -> energyaggregate(x..., energy), inputs)
        @test energyaggregate(0.7, 0.7, energy) ≈ 1.4
    end
    for issuance in (0., 0.1, 0.5, 1.)
        a = committedallocation(model, 0.4, 0.6, 3.0, 4.5, issuance)
        @test a.x ≈ energyaggregate(a.xᵈ, a.xᶜ, model.energy)
        @test a.p * a.x ≈ a.pᵈ * a.xᵈ + a.pᶜ * a.xᶜ
        @test a.xᵈ ≈ dirtyoutput(a.pᵈ, a.τ, model.dirty)
        @test a.τ ≈ permitprice(issuance, a.pᵈ, model.dirty)
        @test a.payoff ≈ a.welfare - model.government.κτ * a.τ^2 / 2
        @test a.L <= a.L̄ + 1e-10
    end
    reference = committedstationary(model, 0.03)
    @test reference.x ≈ energyaggregate(reference.xᵈ, reference.xᶜ, model.energy)
    @test reference.pᶜ ≈ model.household.r * model.clean.c
    @test reference.vᵈ ≈ reference.profit / model.household.r
    @test reference.vᶜ ≈ reference.q * reference.xᶜ
end

@testset "Costly hidden implementation and regular policy" begin
    model = GeneralEquilibriumModel(Calibration())
    for φ in (0.1, 0.5, 0.9), derivative in (0.2, 1.0, 3.0)
        τᶜ = 0.2
        τ = noncommittedlevy(φ, τᶜ, derivative, model.government, model.signal)
        σφ = beliefdiffusion(φ, τᶜ, τ, model.signal)
        @test 0 < τ < τᶜ
        @test model.government.κτ * τ ≈ model.signal.ϵ / model.signal.σ * σφ * derivative
        hamiltonian = hidden -> -policycost(hidden, model.government) + model.signal.ϵ / model.signal.σ * σφ * hidden * derivative
        @test all(hamiltonian(τ) >= hamiltonian(hidden) - 1e-12 for hidden in range(0., τᶜ; length=21))
    end
    @test noncommittedlevy(0., 0.2, 1., model.government, model.signal) == 0
    @test noncommittedlevy(1., 0.2, 1., model.government, model.signal) == 0
    @test noncommittedlevy(0.5, 0.2, -1., model.government, model.signal) == 0
    grid = NonCommittedGrid(range(0., 1., 5), range(0.05, 3., 9) .* baldwinpower)
    aᶜ = 0.1 * baldwinemissions
    pooling = evaluatenoncommitted(model, aᶜ, fill(aᶜ, size(grid)), grid; verbose=false)
    @test maximum(pooling.residuals) <= 1e-8
    @test maximum(pooling.gain) > 1e-5
    @test pooling.gain[1, :] ≈ map(a -> policycost(a.τⁿᶜ, model.government), pooling.allocations[1, :])
    @test maximum(a -> abs(a.allocation.pᵈ - a.allocation.pᶜ), pooling.allocations) > 0.01 / baldwinpower
end

@testset "CES implicit derivatives and stationary tail" begin
    model = GeneralEquilibriumModel(Calibration())
    inputs = [0.4, 0.6, 3.0, 0.1]
    a = committedallocation(model, inputs[1], inputs[2], inputs[3], 4.5, inputs[4])
    ∂w, ∂p, ∂π = committedderivatives(model, a)
    for j in 1:4
        left, right = copy(inputs), copy(inputs)
        left[j] -= 1e-5
        right[j] += 1e-5
        al = committedallocation(model, left[1], left[2], left[3], 4.5, left[4])
        ar = committedallocation(model, right[1], right[2], right[3], 4.5, right[4])
        @test ∂w[j] ≈ (ar.payoff - al.payoff) / 2e-5 rtol=2e-4 atol=1e-7
        @test ∂p[j] ≈ (ar.pᶜ - al.pᶜ) / 2e-5 rtol=2e-4 atol=1e-7
        @test ∂π[j] ≈ (ar.profit - al.profit) / 2e-5 rtol=2e-4 atol=1e-7
    end
    reference = committedstationary(model, 0.03 / baldwinemissions)
    inputs = [reference.xᶜ, reference.vᵈ, reference.q]
    tail, ∂f, ∂g, ∂τ = committedtail(model, inputs...)
    @test tail.pᶜ ≈ model.household.r * inputs[3]
    for j in 1:3
        left, right = copy(inputs), copy(inputs)
        left[j] -= 1e-5
        right[j] += 1e-5
        al, ar = first(committedtail(model, left...)), first(committedtail(model, right...))
        @test ∂g[j] ≈ (ar.payoff - al.payoff) / (2e-5 * model.household.r) rtol=3e-4 atol=1e-6
        @test ∂τ[j] ≈ (ar.τ - al.τ) / 2e-5 rtol=3e-4 atol=1e-6
        numerical = (right[2] - ar.profit / model.household.r - left[2] + al.profit / model.household.r) / 2e-5
        @test ∂f[j] ≈ numerical rtol=3e-4 atol=1e-6
    end
end

@testset "Hamiltonian maximisation with a carbon costate" begin
    model = GeneralEquilibriumModel(Calibration())
    allocation, ∂w, ∂p, ∂π = committedpolicy(model, 0.4, 0.6, 3., 4.5, 0., 0., 0.)
    @test allocation.τ == allocation.h == 0.
    @test allocation.a >= allocation.e
    @test 0 < allocation.xᵈ < model.dirty.kᵈ
    @test abs(∂w[4]) < 1e-7
    left = committedallocation(model, 0.4, 0.6, 3., 4.5, allocation.a - 1e-5)
    right = committedallocation(model, 0.4, 0.6, 3., 4.5, allocation.a + 1e-5)
    @test allocation.payoff >= left.payoff
    @test allocation.payoff >= right.payoff
    # These are the two Newton trials that previously had no bracketed policy FOC.
    trials = (
        SA.SVector(0.08835144763640235, 3.8467631268679883, 1.531522168419275, 0.4822148802209367, 10.875518573535855, -0.1389999674927709, -0.9056609125848878, -1.7829785008587138),
        SA.SVector(0.06635745947517466, 4.061656042881987, 1.5031751722904083, 0.40742096259374033, 12.4421174578485, -0.032427890118706816, -1.1211961021033763, -2.0584272379619937)
    )
    for u in trials
        selected, ∂w, ∂p, ∂π = committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8])
        @test selected.τ == 0.
        @test selected.a >= selected.e - 1e-8
        value = committedhamiltonian(selected, u[6], u[7], u[8])
        for issuance in range(0., selected.e, 17)
            alternative = committedallocation(model, u[1], u[3], u[4], u[2], issuance)
            @test value >= committedhamiltonian(alternative, u[6], u[7], u[8]) - 1e-10
        end
        for j in (1, 3, 4)
            direction = SA.SVector{8}(ntuple(k -> k == j ? 1e-5 : 0., 8))
            left, right = u - direction, u + direction
            al = first(committedpolicy(model, left[1], left[3], left[4], left[2], left[6], left[7], left[8]))
            ar = first(committedpolicy(model, right[1], right[3], right[4], right[2], right[6], right[7], right[8]))
            numerical = (committedhamiltonian(ar, u[6], u[7], u[8]) - committedhamiltonian(al, u[6], u[7], u[8])) / 2e-5
            k = j == 1 ? 1 : j - 1
            analytical = ∂w[k] - (u[6] + u[1] * u[8]) * ∂p[k] - u[7] * ∂π[k] - (j == 1 ? u[8] * selected.pᶜ : 0.)
            @test analytical ≈ numerical rtol=2e-4 atol=1e-7
        end
    end
    abated = first(committedpolicy(model, 0.4, 0.6, 3., 4.5, 0., 0., 0., model.climate.m₀, -1.))
    @test abated.a == 0.
    @test abs(abated.e) < 1e-10
end

@testset "Common monotone government stencil under hidden deviations" begin
    model = GeneralEquilibriumModel(Calibration())
    grid = NonCommittedGrid(range(0., 1., 5), range(0.05, 3., 9))
    nodes = length(grid.φ) * length(grid.xᶜ)
    values = hcat(fill(4.5, nodes), fill(0.6, nodes), model.clean.c .* repeat(grid.xᶜ; inner=length(grid.φ)))
    allocations = noncommittedallocations(fixedstocktaxallocation, model, grid, values, 0.1, fill(0.4, size(grid)))
    operators = map(measure -> noncommittedgenerator(Val(measure), model, grid, allocations), (:noncommitted, :departure, :deviation))
    for operator in operators
        @test maximum(abs, operator * ones(nodes)) <= 1e-12
        offdiagonal = operator - LA.Diagonal(LA.diag(operator))
        @test minimum(offdiagonal) >= -1e-12
    end
    u = [φ^2 + xᶜ for φ in grid.φ, xᶜ in grid.xᶜ]
    gains = hiddenpolicygains(model, grid, allocations, u)
    savedcost = map(a -> policycost(a.τⁿᶜ, model.government), allocations)
    departuregain = reshape((operators[2] - operators[1]) * vec(u), size(u)) + savedcost
    poolinggain = reshape((operators[3] - operators[1]) * vec(u), size(u)) + savedcost - map(a -> policycost(a.τᶜ, model.government), allocations)
    @test gains[1] ≈ departuregain atol=1e-12
    @test gains[2][2:end-1, :] ≈ poolinggain[2:end-1, :] atol=1e-12

    # Test the entire hidden-action interval against independently assembled generators.
    for fraction in range(0., 1., 9)
        alternative = map(allocations) do a
            drift = beliefdrift(fraction * a.τᶜ, a.allocation.τ, a.σφ, model.signal)
            NonCommittedAllocation(a.allocation, a.τᶜ, a.τⁿᶜ, a.σφ, drift)
        end
        operator = noncommittedgenerator(Val(:noncommitted), model, grid, alternative)
        @test minimum(operator - LA.Diagonal(LA.diag(operator))) >= -1e-12
        gain = reshape((operator - operators[1]) * vec(u), size(u)) + savedcost - map(a -> policycost(fraction * a.τᶜ, model.government), allocations)
        @test all(gain[2:end-1, :] .<= gains[3][2:end-1, :] .+ 1e-12)
    end

    # Compare the direct stencil against the independently assembled sparse valuation equations.
    physical = hcat(values, vec(u), fill(0.4, nodes))
    scale = SA.SVector(5., 2., 12., 4., 1.)
    parameters = NonCommittedStationaryParameters(model, grid, 0.1, falses(size(grid)), scale)
    state = vec(physical ./ transpose(scale))
    physical = stationaryvalues(state, parameters)
    allocations = stationaryallocations(physical, parameters)
    public = noncommittedgenerator(model, grid, allocations)
    government = noncommittedgenerator(Val(:noncommitted), model, grid, allocations)
    represented = copy(physical[:, 1:3])
    represented[:, 3] .-= repeat(grid.xᶜ; inner=length(grid.φ)) .* physical[:, 1]
    flows = hcat(map(a -> a.allocation.pᶜ, vec(allocations)), map(a -> a.allocation.profit, vec(allocations)), map(a -> model.clean.ξ * a.allocation.investment^2 / 2, vec(allocations)))
    expected = (flows + public * represented - model.household.r * represented) ./ transpose(model.household.r .* scale[1:3])
    expectedgovernment = (map(a -> governmentpayoff(a.allocation.welfare, a.τⁿᶜ, model.government), vec(allocations)) + government * physical[:, 4] - model.household.r * physical[:, 4]) / (model.household.r * scale[4])
    residual = similar(state)
    stationaryresidual!(residual, state, parameters)
    equations = reshape(residual, nodes, 5)
    @test equations[:, 1:3] ≈ expected atol=1e-12 rtol=1e-11
    @test equations[:, 4] ≈ expectedgovernment atol=1e-12 rtol=1e-11

    # Reusing a matrix must clear belief transitions when policy becomes uninformative.
    pooling = noncommittedallocations(fixedstocktaxallocation, model, grid, values, 0.1, ones(size(grid)))
    noncommittedgenerator!(government, Val(:noncommitted), model, grid, pooling)
    @test government ≈ noncommittedgenerator(model, grid, pooling)
end

@testset "CES stationary policy and zero-reputation boundary" begin
    model = GeneralEquilibriumModel(Calibration())
    φ = range(0., 1., 13)
    xᶜ = range(0.05, 3., 25) .* baldwinpower
    grid = NonCommittedGrid(φ, xᶜ)
    @test size(grid) == (13, 25)
    @test grid.φ === φ
    @test grid.xᶜ === xᶜ
    candidate = solvestationarynoncommitted(model, 0.1 * baldwinemissions, grid, 0.5; verbose=false)
    @test candidate.converged
    @test SciMLBase.successful_retcode(candidate.solution)
    @test maximum(candidate.residuals) <= 1e-7
    @test maximum(candidate.evaluation.gain) <= 1e-7
    @test maximum(abs, candidate.ratio[1, :]) <= 1e-7
    @test maximum(abs, candidate.ratio[end, :]) <= 1e-7
    @test maximum(a -> a.τⁿᶜ, candidate.evaluation.allocations[1, :]) <= 1e-7
    @test maximum(a -> a.τⁿᶜ, candidate.evaluation.allocations[end, :]) <= 1e-7
    @test maximum(a -> a.allocation.investment, candidate.evaluation.allocations[:, end]) <= 1e-7
    @test maximum(candidate.evaluation.q .* transpose(grid.xᶜ) - candidate.evaluation.vᶜ) <= 1e-7

    # At φ=0 the private PDEs reduce to the autonomous zero-policy stable path.
    trace, origin, steady = solvenopolicy(model, first(grid.xᶜ))
    @test SciMLBase.successful_retcode(trace)
    @test last(trace.u)[1] ≈ first(grid.xᶜ) atol=1e-9
    investing = findall(<(steady[1]), grid.xᶜ)
    privatevalues = map(investing) do j
        t = j == 1 ? origin : Roots.find_zero(t -> trace(t)[1] - grid.xᶜ[j], (origin, zero(origin)), Roots.Bisection())
        SA.SVector{3}(trace(t)[2:4])
    end
    errors = map(eachindex(investing)) do k
        j = investing[k]
        (SA.SVector(candidate.evaluation.q[1, j], candidate.evaluation.vᵈ[1, j], candidate.evaluation.vᶜ[1, j]) - privatevalues[k]) ./ max.(abs.(privatevalues[k]), one(eltype(steady)))
    end
    boundaryerror = maximum(x -> maximum(abs, x), errors)
    boundaryerrors = map((2, 4)) do refinement
        refinedgrid = NonCommittedGrid(range(0., 1., 3), range(first(grid.xᶜ), last(grid.xᶜ), refinement * (length(grid.xᶜ) - 1) + 1))
        upper = model.dirty.η * model.dirty.kᵈ
        autonomous = evaluatenoncommitted(model, upper, fill(upper, size(refinedgrid)), refinedgrid; verbose=false)
        refinederrors = map(eachindex(investing)) do k
            j = refinement * (investing[k] - 1) + 1
            (SA.SVector(autonomous.q[1, j], autonomous.vᵈ[1, j], autonomous.vᶜ[1, j]) - privatevalues[k]) ./ max.(abs.(privatevalues[k]), one(eltype(steady)))
        end
        maximum(x -> maximum(abs, x), refinederrors)
    end
    @info "CES stationary validation" residual=maximum(candidate.residuals) hiddengain=maximum(candidate.evaluation.gain) boundaryerrors=(boundaryerror, boundaryerrors...)
    @test boundaryerrors[1] < boundaryerror
    @test boundaryerrors[2] < boundaryerrors[1]
    @test boundaryerrors[2] < 0.1
end
