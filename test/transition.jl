using Test
import SHA
import Dates
import JLD2
import Roots
import FastGaussQuadrature
import Optim
import StaticArrays as SA
import SparseArrays
import LinearAlgebra as LA
import ADTypes
import SciMLBase
import NonlinearSolve
import FiniteDiff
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
include("../src/solve/noncommitted/transition.jl")
include("../src/utils/saving.jl")

model = GeneralEquilibriumModel(Calibration())
grid = NonCommittedGrid(range(0., 1., 7), range(0.05, 3., 13))
terminal = solvestationarynoncommitted(model, 0.1, grid, 0.5; verbose=false)

@testset "Calendar-time derivative and coloured transition Jacobian" begin
    stationary = terminal.parameters
    state = copy(terminal.solution.u)
    next = state .* 1.01
    parameters = NonCommittedTimeParameters(stationary, next, 2.)
    residual, baseline = similar(state), similar(state)
    noncommittedresidual!(residual, state, parameters)
    stationaryresidual!(baseline, state, stationary)
    nodes = prod(size(grid))
    timepart = reshape(residual - baseline, nodes, 5)
    difference = reshape(next - state, nodes, 5) / (model.household.r * parameters.Δt)
    @test timepart[:, [1, 2, 4]] ≈ difference[:, [1, 2, 4]]
    @test timepart[:, 3] ≈ difference[:, 3] - repeat(grid.xᶜ; inner=length(grid.φ)) .* difference[:, 1] .* (stationary.scale[1] / stationary.scale[3])
    @test iszero(timepart[:, 5])
    @info "Backward residual heap allocation" bytes=@allocated(noncommittedresidual!(residual, state, parameters))
    jacobian = stationaryjacobianprototype(stationary)
    noncommittedjacobian!(jacobian, state, parameters)
    dense = FiniteDiff.finite_difference_jacobian(y -> (r = similar(y); noncommittedresidual!(r, y, parameters); r), state)
    @test Matrix(jacobian) ≈ dense rtol=1e-4 atol=1e-6
end

@testset "A constant announcement recovers the stationary equilibrium" begin
    t = range(0., 10., 3)
    solution = solvenoncommitted(model, t -> 0.1, grid, t, terminal; verbose=false)
    @test solution.t === t
    @test all(SciMLBase.successful_retcode, solution.retcodes)
    @test maximum(solution.residuals) <= 1e-7
    @test maximum(solution.gain) <= 1e-7
    reference = solution.values[:, :, end]
    @test maximum(abs, (solution.values .- reference) ./ transpose(terminal.parameters.scale)) <= 1e-5
end

@testset "Anticipated policy changes and backward time refinement" begin
    horizon = 20.
    aᶜ = t -> 0.1 + 0.15sinpi(t / horizon)^2
    solutions = map((5, 9, 17)) do dates
        solvenoncommitted(model, aᶜ, grid, range(0., horizon, dates), terminal; verbose=false)
    end
    for solution in solutions
        @test all(SciMLBase.successful_retcode, solution.retcodes)
        @test maximum(solution.residuals) <= 1e-7
        @test maximum(solution.gain) <= 1e-7
        @test maximum(solution.upperinvestment) <= 1e-7
        ratio = view(solution.values, :, 5, :)
        @test minimum(ratio) >= -1e-10
        @test maximum(ratio) <= 1 + 1e-10
        @test maximum(abs, ratio[1:length(grid.φ):end, :]) <= 1e-7
        @test maximum(abs, ratio[length(grid.φ):length(grid.φ):end, :]) <= 1e-7
        # The known non-committed boundary is autonomous for every announcement.
        @test maximum(abs, solution.values[1:length(grid.φ):end, 1:4, :] .- solution.values[1:length(grid.φ):end, 1:4, end]) <= 1e-5
    end
    coarse, middle, fine = solutions
    coarseerror = maximum(abs, (coarse.values[:, 1:4, 1] - middle.values[:, 1:4, 1]) ./ transpose(terminal.parameters.scale[1:4]))
    fineerror = maximum(abs, (middle.values[:, 1:4, 1] - fine.values[:, 1:4, 1]) ./ transpose(terminal.parameters.scale[1:4]))
    @info "Non-committed time refinement" coarseerror fineerror residual=maximum(fine.residuals) hiddengain=maximum(fine.gain)
    @test fineerror < coarseerror
    @test aᶜ(first(fine.t)) == terminal.parameters.aᶜ
    @test maximum(abs, fine.values[:, 1:4, 1] - fine.values[:, 1:4, end]) > 1e-4
    evaluation = noncommittedevaluation(fine, 1)
    @test maximum(a -> abs(a.allocation.x - energyaggregate(a.allocation.xᵈ, a.allocation.xᶜ, model.energy)), evaluation.allocations) <= 1e-9
    @test maximum(evaluation.q .* transpose(grid.xᶜ) - evaluation.vᶜ) <= 1e-7
    @test maximum(evaluation.gain) <= 1e-7
    mktempdir(pwd()) do directory
        filename = joinpath(directory, "noncommitted.jld2")
        @test savenoncommitted(filename, fine) == filename
        JLD2.jldopen(filename, "r") do file
            @test file["solution/values"] == fine.values
            @test file["solution/time"] == fine.t
            @test file["diagnostics/hiddengain"] == fine.gain
        end
        @test_throws ErrorException savenoncommitted(filename, fine)
    end
    @test_throws ErrorException solvenoncommitted(model, aᶜ, grid, range(0., horizon, 5), terminal; maxiters=0, verbose=false)
end
