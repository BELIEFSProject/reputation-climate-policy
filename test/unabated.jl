using Test
import Roots
import FastGaussQuadrature
import Optim
import QuadGK
import StaticArrays as SA
import LinearAlgebra as LA
import ADTypes
import SciMLBase
import NonlinearSolve
import BoundaryValueDiffEq as BVD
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
include("../src/solve/noncommitted/types.jl")
include("../src/solve/noncommitted/equilibrium.jl")

@testset "No direct abatement is the finite-price ζ→∞ limit" begin
    dirty = DirtyEnergy(Calibration(; ζ=Inf))
    costly = DirtyEnergy(Calibration(; ζ=1e8))
    @test dirty isa UnabatedDirtyEnergy
    for p in (0.1, 0.3, 0.8), τ in (0., 0.05, 0.5)
        xᵈ = dirtyoutput(p, τ, dirty)
        @test dirtyabatement(τ, xᵈ, dirty) == 0
        @test dirtyemissions(τ, xᵈ, dirty) == dirty.η * xᵈ
        @test dirtyoutput(p, τ, costly) ≈ xᵈ atol=1e-8
        @test dirtyprofit(p, τ, xᵈ, costly) ≈ dirtyprofit(p, τ, xᵈ, dirty) atol=1e-8
        for a in (0.1, 0.5, 1.)
            @test permitprice(a, p, costly) ≈ permitprice(a, p, dirty) atol=1e-8
        end
    end
    @test dirtyprofit(Inf, Inf, 0., dirty) == 0
end

@testset "Quota clearing, welfare derivatives and policy without direct abatement" begin
    model = GeneralEquilibriumModel(Calibration(; ζ=Inf))
    inputs = SA.SVector(0.4, 0.6, 3., 0.3)
    a = committedallocation(model, inputs[1], inputs[2], inputs[3], 4.5, inputs[4])
    @test a.h == 0
    @test a.e ≈ a.a atol=1e-12
    @test a.e == model.dirty.η * a.xᵈ
    @test a.τ ≈ permitprice(a.a, a.pᵈ, model.dirty)
    ∂w, ∂p, ∂π = committedderivatives(model, a)
    for j in 1:4
        perturbation = SA.SVector(ntuple(k -> k == j ? 1e-5 : 0., 4))
        left, right = inputs - perturbation, inputs + perturbation
        al = committedallocation(model, left[1], left[2], left[3], 4.5, left[4])
        ar = committedallocation(model, right[1], right[2], right[3], 4.5, right[4])
        @test ∂w[j] ≈ (ar.payoff - al.payoff) / 2e-5 rtol=3e-4 atol=1e-7
        @test ∂p[j] ≈ (ar.pᶜ - al.pᶜ) / 2e-5 rtol=3e-4 atol=1e-7
        @test ∂π[j] ≈ (ar.profit - al.profit) / 2e-5 rtol=3e-4 atol=1e-7
    end
    shutdown = committedallocation(model, 0.4, 0.6, 3., 4.5, 0.)
    @test (shutdown.xᵈ, shutdown.h, shutdown.e, shutdown.profit) == (0., 0., 0., 0.)
    @test isfinite(shutdown.welfare)
    @test shutdown.payoff == -Inf
    selected, ∂w, ∂p, ∂π = committedpolicy(model, 0.4, 0.6, 3., 4.5, 0., 0., 0.)
    @test selected.h == 0
    @test abs(∂w[4]) < 1e-7
    for φ in (0., 0.5, 1.), ratio in (0., 0.5, 1.)
        public = fixedstocktaxallocation(model, φ, 0.4, 0.6, 3., 4.5, 0.3, ratio)
        @test public.allocation.h == 0
        @test public.allocation.e == model.dirty.η * public.allocation.xᵈ
        @test isfinite(public.allocation.payoff)
    end
end

@testset "Unabated stationary derivatives and explicit reference" begin
    model = GeneralEquilibriumModel(Calibration(; ζ=Inf))
    reference = committedstationary(model, 0.03)
    inputs = SA.SVector(reference.xᶜ, reference.vᵈ, reference.q)
    tail, ∂f, ∂g, ∂τ, ∂a = committedtail(model, inputs...)
    @test tail.h == 0
    @test tail.a == model.dirty.η * tail.xᵈ
    for j in 1:3
        perturbation = SA.SVector(ntuple(k -> k == j ? 1e-5 : 0., 3))
        left, right = first(committedtail(model, (inputs - perturbation)...)), first(committedtail(model, (inputs + perturbation)...))
        @test ∂g[j] ≈ (right.payoff - left.payoff) / (2e-5 * model.household.r) rtol=3e-4 atol=1e-6
        @test ∂a[j] ≈ (right.a - left.a) / 2e-5 rtol=3e-4 atol=1e-6
    end
    seed = committedguess(model, reference.xᶜ / 2, reference, 150.)
    @test seed(1.)[1] >= seed(0.)[1]
    @test seed(1.)[2] <= model.clean.c
end
