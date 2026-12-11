using Test
import Roots
import FastGaussQuadrature
import Optim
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
include("../src/utils.jl")
include("../src/solve/committed/equilibrium.jl")
include("../src/solve/committed/ces.jl")
include("../src/solve/committed/dynamics.jl")
include("../src/solve/committed/solve.jl")
include("../src/solve/committed/diagnostics.jl")
include("../src/utils/saving.jl")

@testset "Stationary continuation derivatives at zero and full abatement" begin
    for calibration in (Calibration(), Calibration(; αᵉ=0.5, ρᵉ=1.))
        model = GeneralEquilibriumModel(calibration)
        for tax in (0., model.dirty.ζ * model.dirty.η * model.dirty.kᵈ)
            reference = committedstationary(model, tax)
            inputs = SA.SVector(reference.xᶜ, reference.vᵈ, reference.q)
            allocation, ∂f, ∂g, ∂τ, ∂a = committedtail(model, inputs...)
            for j in 1:3
                perturbation = SA.SVector(ntuple(k -> k == j ? 1e-5 : 0., 3))
                left = first(committedtail(model, (inputs - perturbation)...))
                right = first(committedtail(model, (inputs + perturbation)...))
                @test ∂a[j] ≈ (right.a - left.a) / 2e-5 atol=1e-6 rtol=3e-4
                @test ∂g[j] ≈ (terminalvalue(right, model) - terminalvalue(left, model)) / 2e-5 atol=1e-6 rtol=3e-4
            end
        end
    end
end
