evaluatenoncommitted(model::AbstractModel, aᶜ, policy, grid::AbstractNonCommittedGrid; kwargs...) = evaluatenoncommitted(noncommittedallocation, model, aᶜ, policy, grid; kwargs...)
evaluatenoncommitted(model::AbstractModel, aᶜ, policy, grid::AbstractNonCommittedGrid, guess::NonCommittedEvaluation; kwargs...) = evaluatenoncommitted(noncommittedallocation, model, aᶜ, policy, grid, guess; kwargs...)

function evaluatenoncommitted(allocation::F, model::AbstractModel, aᶜ, aⁿᶜ, grid::AbstractNonCommittedGrid; kwargs...) where F
    T = promote_type(eltype(beliefnodes(grid)), typeof(model.household.r), typeof(aᶜ))
    r = model.household.r
    beliefs, capacities = size(grid)
    values = zeros(T, beliefs * capacities, 3)
    values[:, 1] .= model.clean.c
    values[:, 2] .= model.dirty.γᵈ * model.dirty.kᵈ^2 / (2r)
    values[:, 3] .= repeat(model.clean.c .* grid.xᶜ; inner=beliefs)
    evaluatenoncommitted(allocation, model, aᶜ, aⁿᶜ, grid, values; kwargs...)
end

function evaluatenoncommitted(allocation::F, model::AbstractModel, aᶜ, aⁿᶜ, grid::AbstractNonCommittedGrid, guess::NonCommittedEvaluation; kwargs...) where F
    values = hcat(vec(guess.q), vec(guess.vᵈ), vec(guess.vᶜ))
    evaluatenoncommitted(allocation, model, aᶜ, aⁿᶜ, grid, values; kwargs...)
end

"Evaluate a stationary issuance conjecture, without changing the government's policy."
function evaluatenoncommitted(allocation::F, model::AbstractModel, aᶜ, aⁿᶜ, grid::AbstractNonCommittedGrid, values::AbstractMatrix; tolerance=1e-8, maxiters=1000, relaxation=0.25, verbose=true) where F
    T, r = eltype(values), model.household.r
    beliefs, capacities = size(grid)
    allocations = noncommittedallocations(allocation, model, grid, values, aᶜ, aⁿᶜ)
    generator = noncommittedgenerator(model, grid, allocations)
    system = copy(generator)
    discountedgenerator!(system, generator, r)
    factorization = LA.lu(system)
    flows, represented, residual = similar(values), similar(values), similar(values)
    residuals = SA.SVector{3, T}(Inf, Inf, Inf)
    for iteration in 1:maxiters
        if minimum(values) < 0 || !all(isfinite, values)
            error("Private policy evaluation left the admissible value range; reduce relaxation.")
        end
        noncommittedgenerator!(generator, Val(:public), model, grid, allocations)
        # Value the non-negative installation option vᶜ-qxᶜ, preserving the continuous-time product rule on the grid.
        @inbounds for k in eachindex(allocations)
            a = allocations[k].allocation
            flows[k, 1] = a.pᶜ
            flows[k, 2] = a.profit
            flows[k, 3] = model.clean.ξ * a.investment^2 / 2
            represented[k, 1] = values[k, 1]
            represented[k, 2] = values[k, 2]
            represented[k, 3] = values[k, 3] - a.xᶜ * values[k, 1]
        end
        LA.mul!(residual, generator, represented)
        residual .+= flows .- r .* represented
        residuals = SA.SVector{3, T}(ntuple(j -> maximum(abs, view(residual, :, j)), 3))
        if verbose && (iteration == 1 || iteration % 25 == 0 || maximum(residuals) <= tolerance)
            @info "Non-committed private valuations" iteration residual=maximum(residuals)
        end
        if maximum(residuals) <= tolerance
            upperinvestment = maximum(a -> a.allocation.investment, view(allocations, :, capacities))
            if upperinvestment > tolerance
                error("Investment remains positive at the upper capacity boundary; enlarge the capacity domain.")
            end
            noncommittedgenerator!(generator, Val(:noncommitted), model, grid, allocations)
            discountedgenerator!(system, generator, r)
            welfare = map(a -> governmentpayoff(a.allocation.welfare, a.τⁿᶜ, model.government), vec(allocations))
            u = LA.lu!(factorization, system) \ welfare
            LA.mul!(view(residual, :, 1), generator, u)
            view(residual, :, 1) .+= welfare .- r .* u
            governmentresidual = maximum(abs, view(residual, :, 1))
            if !all(isfinite, u) || governmentresidual > tolerance
                error("Government policy evaluation failed; residual=$(governmentresidual).")
            end
            # Allocations and physical filtering remain frozen; a costly government's hidden levy changes upward transition rates.
            government = reshape(u, beliefs, capacities)
            gains = hiddenpolicygains(model, grid, allocations, government)
            gain = max.(gains[1], gains[2], gains[3], zero(T))
            return NonCommittedEvaluation(grid, T(aᶜ), reshape(values[:, 1], beliefs, capacities), reshape(values[:, 2], beliefs, capacities), reshape(values[:, 3], beliefs, capacities), government, allocations, beliefderivative(model.government, government, grid), gain, SA.SVector(residuals[1], residuals[2], residuals[3], governmentresidual), iteration)
        end
        discountedgenerator!(system, generator, r)
        proposal = LA.lu!(factorization, system) \ flows
        @inbounds for k in eachindex(allocations)
            proposal[k, 3] += allocations[k].allocation.xᶜ * proposal[k, 1]
        end
        values .+= relaxation .* (proposal .- values)
        noncommittedallocations!(allocations, allocation, model, grid, values, aᶜ, aⁿᶜ)
    end
    error("Non-committed policy evaluation did not converge after $(maxiters) iterations; private residuals=$(residuals).")
end

"Evaluate the stationary full-departure benchmark using the shared policy evaluator."
function solvefulldeparture(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid; kwargs...)
    policy = fill(model.dirty.η * model.dirty.kᵈ, size(grid))
    evaluatenoncommitted(model, aᶜ, policy, grid; kwargs...)
end

function solvefulldeparture(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, guess::NonCommittedEvaluation; kwargs...)
    policy = fill(model.dirty.η * model.dirty.kᵈ, size(grid))
    evaluatenoncommitted(model, aᶜ, policy, grid, guess; kwargs...)
end
