using Test
import Roots
import QuadGK
import StaticArrays as SA
import ForwardDiff
import LinearAlgebra as LA
import SciMLBase
import OrdinaryDiffEq as ODE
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
include("../src/solve/noclimate/dynamics.jl")
include("../src/solve/noclimate/observables.jl")

@testset "No-climate stable branch and stationary continuation" begin
    for calibration in (Calibration(:baldwin), Calibration(:illustrative), Calibration(:illustrative; ϕ=2.), Calibration(:illustrative; kᵈ=0.2))
        model = GeneralEquilibriumModel(calibration, AdditiveEnergy(), CumulativeClimate(0., calibration.β, calibration.m₀))
        xᶜ₀ = calibration.kᵈ * 0.46 / 3.61
        path, origin, steady = solvenoclimate(model, xᶜ₀)
        @test SciMLBase.successful_retcode(path)
        @test path(origin)[1] ≈ xᶜ₀ atol=1e-9
        @test path(origin)[2] > model.clean.c
        @test steady[1] > xᶜ₀
        @test maximum(abs, dynamics(steady, model, 0.)) < 1e-10
        fine, fineorigin, finesteady = solvenoclimate(model, xᶜ₀; displacement=1e-7, tolerance=1e-10)
        @test path(origin)[2] ≈ fine(fineorigin)[2] rtol=1e-7
        @test finesteady == steady
        value, error = QuadGK.quadgk(t -> exp(-model.household.r * t) * noclimateprice(path(origin + t)[1], model), 0., -origin; atol=1e-8, rtol=1e-8)
        value += exp(model.household.r * origin) * steady[2]
        @test value ≈ path(origin)[2] rtol=1e-7
        fixed, fixedorigin, excess = solvenoclimate(model, 1.2steady[1])
        @test fixedorigin == 0.
        @test fixed(0.) == fixed(100.) == excess
        @test excess[2] <= model.clean.c
        @test maximum(abs, dynamics(excess, model, 0.)) < 1e-10
        @test_throws ErrorException solvenoclimate(model, xᶜ₀; horizon=0.01)
    end
end
