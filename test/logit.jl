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
import ForwardDiff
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

@testset "Logit coordinates and Itô generators" begin
    model = GeneralEquilibriumModel(Calibration())
    ℓ, xᶜ = range(-4., 4., 17), range(0.05, 3., 5)
    grid = LogitGrid(ℓ, xᶜ)
    @test grid.ℓ === ℓ
    @test grid.xᶜ === xᶜ
    @test size(grid) == (17, 5)
    @test logistic(-1000.) == 0
    @test logistic(1000.) == 1
    @test logistic(0f0) isa Float32
    @test ForwardDiff.derivative(logistic, 0.) ≈ 0.25
    @test all(i -> 0 < belief(grid, i) < 1, eachindex(ℓ))
    @test allocationbelief(grid, 1) == 0
    @test allocationbelief(grid, length(ℓ)) == 1
    sourceφ = range(0., 1., 5)
    sourcevalues = repeat(reshape([posterior + capacity for posterior in sourceφ, capacity in xᶜ], :, 1), 1, 5)
    projected = noncommittedguess(grid, sourceφ, sourcevalues)
    @test reshape(projected[:, 1], size(grid)) ≈ [allocationbelief(grid, i) + capacity for i in eachindex(ℓ), capacity in xᶜ]
    target = NonCommittedGrid(range(0., 1., 9), xᶜ)
    @test reshape(noncommittedguess(target, sourceφ, sourcevalues)[:, 1], size(target)) ≈ [posterior + capacity for posterior in target.φ, capacity in xᶜ]
    nodes = prod(size(grid))
    slope = 0.03
    ratio = fill(slope / (model.government.κτ * model.signal.σ^2 + slope), size(grid))
    ratio[1, :] .= 0
    ratio[end, :] .= 0
    values = hcat(fill(4.5, nodes), fill(0.6, nodes), 4.5 .* repeat(xᶜ; inner=length(ℓ)))
    allocations = noncommittedallocations(fixedstocktaxallocation, model, grid, values, 0.1, ratio)
    operators = map(measure -> noncommittedgenerator(Val(measure), model, grid, allocations), (:public, :noncommitted, :departure, :deviation))
    for operator in operators
        @test maximum(abs, operator * ones(nodes)) <= 1e-12
        @test minimum(operator - LA.Diagonal(LA.diag(operator))) >= -1e-12
    end
    identity = repeat(collect(ℓ); outer=length(xᶜ))
    publicdrift = reshape(operators[1] * identity, size(grid))
    governmentdrift = reshape(operators[2] * identity, size(grid))
    σℓ² = map(a -> (model.signal.ϵ / model.signal.σ * (a.τᶜ - a.τⁿᶜ))^2, allocations)
    φ = [belief(grid, i) for i in eachindex(ℓ)]
    @test publicdrift[2:end-1, :] ≈ ((φ .- 0.5) .* σℓ²)[2:end-1, :] atol=1e-12
    @test governmentdrift[2:end-1, :] ≈ -σℓ²[2:end-1, :] / 2 atol=1e-12
    u = [20 + slope * coordinate + capacity for coordinate in ℓ, capacity in xᶜ]
    gains = hiddenpolicygains(model, grid, allocations, u)
    @test maximum(gains[3][2:end-1, :]) <= 1e-12
    departure = reshape((operators[3] - operators[2]) * vec(u), size(grid)) + map(a -> policycost(a.τⁿᶜ, model.government), allocations)
    @test gains[1] ≈ departure atol=1e-12

    physical = hcat(values, vec(u), vec(ratio))
    parameters = NonCommittedStationaryParameters(model, grid, 0.1, falses(size(grid)), SA.SVector(5., 2., 15., 25., 1.))
    state = vec(physical ./ transpose(parameters.scale))
    residual = similar(state)
    stationaryresidual!(residual, state, parameters)
    represented = copy(values)
    represented[:, 3] .-= repeat(xᶜ; inner=length(ℓ)) .* values[:, 1]
    flows = hcat(map(a -> a.allocation.pᶜ, vec(allocations)), map(a -> a.allocation.profit, vec(allocations)), map(a -> model.clean.ξ * a.allocation.investment^2 / 2, vec(allocations)))
    expected = (flows + operators[1] * represented - model.household.r * represented) ./ transpose(model.household.r .* parameters.scale[1:3])
    @test reshape(residual, nodes, 5)[:, 1:3] ≈ expected atol=1e-11
    jacobian = stationaryjacobianprototype(parameters)
    stationaryjacobian!(jacobian, state, parameters)
    dense = FiniteDiff.finite_difference_jacobian(y -> (r = similar(y); stationaryresidual!(r, y, parameters); r), state)
    @test Matrix(jacobian) ≈ dense rtol=1e-4 atol=1e-6
    @info "Logit residual heap allocation" bytes=@allocated(stationaryresidual!(residual, state, parameters))
end

@testset "Stationary logit continuation and backward calendar time" begin
    model = GeneralEquilibriumModel(Calibration())
    grid = LogitGrid(range(-4., 4., 17), range(0.05, 3., 13))
    terminal = solvestationarynoncommitted(model, 0.1, grid, 0.5; verbose=false)
    @test terminal.converged
    @test maximum(terminal.residuals) <= 1e-7
    @test maximum(terminal.evaluation.gain) <= 1e-7
    @test maximum(abs, terminal.ratio[[1, end], :]) <= 1e-7
    constant = solvenoncommitted(model, t -> 0.1, grid, range(0., 10., 3), terminal; verbose=false)
    @test maximum(abs, constant.values .- constant.values[:, :, end]) <= 1e-5
    aᶜ = t -> 0.1 + 0.15sinpi(t / 20)^2
    solution = solvenoncommitted(model, aᶜ, grid, range(0., 20., 9), terminal; verbose=false)
    @test all(SciMLBase.successful_retcode, solution.retcodes)
    @test maximum(solution.residuals) <= 1e-7
    @test maximum(solution.gain) <= 1e-7
    @test maximum(abs, solution.values[1:size(grid)[1]:end, 1:4, :] .- solution.values[1:size(grid)[1]:end, 1:4, end]) <= 1e-5
    evaluation = noncommittedevaluation(solution, 1)
    @test maximum(evaluation.q .* transpose(grid.xᶜ) - evaluation.vᶜ) <= 1e-7
    mktempdir(pwd()) do directory
        filename = joinpath(directory, "logit.jld2")
        savenoncommitted(filename, solution)
        JLD2.jldopen(filename, "r") do file
            @test file["problem/beliefcoordinate"] == "ℓ"
            @test file["solution/coordinate"] == grid.ℓ
            @test file["solution/φ"] ≈ logistic.(grid.ℓ)
            @test file["solution/values"] == solution.values
        end
    end
end
