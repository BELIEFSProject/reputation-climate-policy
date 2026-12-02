include("types.jl")
include("equilibrium.jl")
include("operator.jl")

evaluatenoncommitted(model::AbstractModel, aᶜ, policy, grid::NonCommittedGrid; kwargs...) = evaluatenoncommitted(noncommittedallocation, model, aᶜ, policy, grid; kwargs...)
evaluatenoncommitted(model::AbstractModel, aᶜ, policy, grid::NonCommittedGrid, guess::NonCommittedEvaluation; kwargs...) = evaluatenoncommitted(noncommittedallocation, model, aᶜ, policy, grid, guess; kwargs...)

function evaluatenoncommitted(allocation::F, model::AbstractModel, aᶜ, aⁿᶜ, grid::NonCommittedGrid; kwargs...) where F
    T = promote_type(eltype(grid.φ), typeof(model.household.r), typeof(aᶜ))
    r = model.household.r
    beliefs, capacities = size(grid)
    values = zeros(T, beliefs * capacities, 3)
    values[:, 1] .= model.clean.c
    values[:, 2] .= model.dirty.γᵈ * model.dirty.kᵈ^2 / (2r)
    values[:, 3] .= repeat(model.clean.c .* grid.xᶜ; inner=beliefs)
    evaluatenoncommitted(allocation, model, aᶜ, aⁿᶜ, grid, values; kwargs...)
end

function evaluatenoncommitted(allocation::F, model::AbstractModel, aᶜ, aⁿᶜ, grid::NonCommittedGrid, guess::NonCommittedEvaluation; kwargs...) where F
    values = hcat(vec(guess.q), vec(guess.vᵈ), vec(guess.vᶜ))
    evaluatenoncommitted(allocation, model, aᶜ, aⁿᶜ, grid, values; kwargs...)
end

"Evaluate a stationary issuance conjecture, without changing the government's policy."
function evaluatenoncommitted(allocation::F, model::AbstractModel, aᶜ, aⁿᶜ, grid::NonCommittedGrid, values::AbstractMatrix; tolerance=1e-8, maxiters=1000, relaxation=0.25, verbose=true) where F
    T, r = eltype(values), model.household.r
    beliefs, capacities = size(grid)
    capacity = repeat(grid.xᶜ; inner=beliefs)
    residuals = SA.SVector{3, T}(Inf, Inf, Inf)
    for iteration in 1:maxiters
        if minimum(values) < 0 || !all(isfinite, values)
            error("Private policy evaluation left the admissible value range; reduce relaxation.")
        end
        allocations = noncommittedallocations(allocation, model, grid, values, aᶜ, aⁿᶜ)
        generator = noncommittedgenerator(model, grid, allocations)
        # Value the non-negative installation option vᶜ-qxᶜ, preserving the continuous-time product rule on the grid.
        flows = hcat(map(a -> a.allocation.pᶜ, vec(allocations)), map(a -> a.allocation.profit, vec(allocations)), map(a -> model.clean.ξ * a.allocation.investment^2 / 2, vec(allocations)))
        represented = copy(values)
        represented[:, 3] .-= capacity .* values[:, 1]
        residual = flows + generator * represented - r * represented
        residuals = SA.SVector{3, T}(map(j -> maximum(abs, view(residual, :, j)), 1:3))
        if verbose && (iteration == 1 || iteration % 25 == 0 || maximum(residuals) <= tolerance)
            @info "Non-committed private valuations" iteration residual=maximum(residuals)
        end
        if maximum(residuals) <= tolerance
            upperinvestment = maximum(a -> a.allocation.investment, view(allocations, :, capacities))
            if upperinvestment > tolerance
                error("Investment remains positive at the upper capacity boundary; enlarge the capacity domain.")
            end
            ncgenerator = noncommittedgenerator(Val(:noncommitted), model, grid, allocations)
            welfare = map(a -> governmentpayoff(a.allocation.welfare, a.τⁿᶜ, model.government), vec(allocations))
            u = (r * LA.I - ncgenerator) \ welfare
            governmentresidual = maximum(abs, welfare + ncgenerator * u - r * u)
            if !all(isfinite, u) || governmentresidual > tolerance
                error("Government policy evaluation failed; residual=$(governmentresidual).")
            end
            # Only the hidden-action drift changes: allocations and filtering remain frozen.
            # With positive implementation costs, numerical belief diffusion is also frozen across hidden actions.
            government = reshape(u, beliefs, capacities)
            gains = hiddenpolicygains(model, grid, allocations, government)
            gain = max.(gains[1], gains[2], gains[3], zero(T))
            return NonCommittedEvaluation(grid, T(aᶜ), reshape(copy(values[:, 1]), beliefs, capacities), reshape(copy(values[:, 2]), beliefs, capacities), reshape(copy(values[:, 3]), beliefs, capacities), government, allocations, beliefderivative(government, grid), gain, SA.SVector(residuals[1], residuals[2], residuals[3], governmentresidual), iteration)
        end
        proposal = (r * LA.I - generator) \ flows
        proposal[:, 3] .+= capacity .* proposal[:, 1]
        values .+= relaxation .* (proposal .- values)
    end
    error("Non-committed policy evaluation did not converge after $(maxiters) iterations; private residuals=$(residuals).")
end

"Evaluate the stationary full-departure benchmark using the shared policy evaluator."
function solvefulldeparture(model::AbstractModel, aᶜ, grid::NonCommittedGrid; kwargs...)
    policy = fill(model.dirty.η * model.dirty.kᵈ, size(grid))
    evaluatenoncommitted(model, aᶜ, policy, grid; kwargs...)
end

function solvefulldeparture(model::AbstractModel, aᶜ, grid::NonCommittedGrid, guess::NonCommittedEvaluation; kwargs...)
    policy = fill(model.dirty.η * model.dirty.kᵈ, size(grid))
    evaluatenoncommitted(model, aᶜ, policy, grid, guess; kwargs...)
end

include("policy.jl")
include("stationary.jl")
