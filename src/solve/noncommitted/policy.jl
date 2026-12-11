"Scaled Fischer--Burmeister residual; the NC drift uses a backward belief derivative."
function policycomplementarity(evaluation)
    residual = zero(evaluation.u)
    beliefs, capacities = size(residual)
    Δφ = evaluation.grid.φ[2] - evaluation.grid.φ[1]
    scale = max(maximum(abs, evaluation.u), one(eltype(residual)))
    for j in 1:capacities, i in 2:beliefs-1
        a = evaluation.allocations[i, j]
        if a.τᶜ > 0
            ratio = a.τⁿᶜ / a.τᶜ
            derivative = (evaluation.u[i, j] - evaluation.u[i - 1, j]) / Δφ
            slack = -(1 - ratio) * derivative / scale
            residual[i, j] = hypot(ratio, slack) - ratio - slack
        end
    end
    residual
end

function policyregions(evaluation; tolerance=1e-6)
    regions = fill(:boundary, size(evaluation.u))
    for j in axes(regions, 2), i in 2:size(regions, 1)-1
        a = evaluation.allocations[i, j]
        ratio = iszero(a.τᶜ) ? zero(a.τᶜ) : a.τⁿᶜ / a.τᶜ
        regions[i, j] = iszero(a.τᶜ) ? :uninformative : ratio ≤ tolerance ? :departure : 1 - ratio ≤ tolerance ? :pooling : :interior
    end
    regions
end

solvenoncommitted(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initial; kwargs...) = solvenoncommitted(model.government, model, aᶜ, grid, initial; kwargs...)
solvenoncommitted(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initial, guess::NonCommittedEvaluation; kwargs...) = solvenoncommitted(model.government, model, aᶜ, grid, initial, guess; kwargs...)
solvenoncommitted(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, guess::NonCommittedSolution; kwargs...) = solvenoncommitted(model.government, model, aᶜ, grid, guess; kwargs...)
solvenoncommitted(government::CostlessGovernment, model::AbstractModel, aᶜ, grid::NonCommittedGrid, guess::NonCommittedSolution; kwargs...) = solvenoncommitted(government, model, aᶜ, grid, guess.aⁿᶜ, guess.evaluation; kwargs...)

function solvenoncommitted(government::Government, model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, guess::NonCommittedSolution; kwargs...)
    ratio = map(a -> iszero(a.τᶜ) ? zero(a.τᶜ) : a.τⁿᶜ / a.τᶜ, guess.evaluation.allocations)
    solvenoncommitted(government, model, aᶜ, grid, ratio, guess.evaluation; kwargs...)
end

noncommittedpolicy(initial::Real, model, aᶜ, grid) = fill(initial, size(grid))
noncommittedpolicy(initial::AbstractMatrix, model, aᶜ, grid) = copy(initial)
noncommittedpolicy(initial::Symbol, model, aᶜ, grid) = noncommittedpolicy(Val(initial), model, aᶜ, grid)
noncommittedpolicy(::Val{:departure}, model, aᶜ, grid) = fill(model.dirty.η * model.dirty.kᵈ, size(grid))
noncommittedpolicy(::Val{:pooling}, model, aᶜ, grid) = fill(aᶜ, size(grid))

noncommittedratio(initial::Union{Real, AbstractMatrix}, aᶜ) = initial
noncommittedratio(initial::Symbol, aᶜ) = noncommittedratio(Val(initial), aᶜ)
noncommittedratio(::Val{:departure}, aᶜ) = zero(aᶜ)
noncommittedratio(::Val{:pooling}, aᶜ) = one(aᶜ)

"Regular policy equilibrium; initial specifies the conjectured levy ratio."
function solvenoncommitted(government::Government, model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initial; kwargs...)
    candidate = solvestationarynoncommitted(government, model, aᶜ, grid, noncommittedratio(initial, aᶜ); kwargs...)
    noncommittedsolution(candidate, model, aᶜ, grid)
end

function solvenoncommitted(government::Government, model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initial, guess::NonCommittedEvaluation; kwargs...)
    candidate = solvestationarynoncommitted(government, model, aᶜ, grid, noncommittedratio(initial, aᶜ), guess; kwargs...)
    noncommittedsolution(candidate, model, aᶜ, grid)
end

function noncommittedsolution(candidate, model, aᶜ, grid)
    evaluation = candidate.evaluation
    policy = map(CartesianIndices(candidate.ratio)) do index
        i, j = Tuple(index)
        φ = allocationbelief(grid, i)
        isone(φ) ? model.dirty.η * model.dirty.kᵈ : clamp((evaluation.allocations[i, j].allocation.a - φ * aᶜ) / (1 - φ), aᶜ, model.dirty.η * model.dirty.kᵈ)
    end
    NonCommittedSolution(policy, evaluation, candidate.closure, candidate.regions, candidate.solution.stats.nsteps)
end

"Corner active-set candidate; retain indifference, including supplied interior policies."
function solvenoncommitted(government::CostlessGovernment, model::AbstractModel, aᶜ, grid::NonCommittedGrid, initial; valuationtolerance=1e-8, maxvaluationiters=1000, relaxation=0.25, kwargs...)
    policy = noncommittedpolicy(initial, model, aᶜ, grid)
    policy[1, :] .= model.dirty.η * model.dirty.kᵈ
    policy[end, :] .= aᶜ
    guess = evaluatenoncommitted(model, aᶜ, policy, grid; tolerance=valuationtolerance, maxiters=maxvaluationiters, relaxation, verbose=0)
    solvenoncommitted(government, model, aᶜ, grid, policy, guess; valuationtolerance, maxvaluationiters, relaxation, kwargs...)
end

function solvenoncommitted(government::CostlessGovernment, model::AbstractModel, aᶜ, grid::NonCommittedGrid, initial, guess::NonCommittedEvaluation; tolerance=1e-7, valuationtolerance=1e-8, maxiters=100, maxvaluationiters=1000, relaxation=0.25, policyrelaxation=1.0, verbose::Integer=1)
    upper = model.dirty.η * model.dirty.kᵈ
    policy = noncommittedpolicy(initial, model, aᶜ, grid)
    T = promote_type(eltype(grid.φ), typeof(aᶜ), typeof(model.household.r))
    policy = Matrix{T}(policy)
    # Boundary selections: no policy at φ=0; the unidentified action at φ=1 is set to aᶜ.
    policy[1, :] .= upper
    policy[end, :] .= aᶜ
    gap, residual = T(Inf), T(Inf)
    for iteration in 1:maxiters
        evaluation = evaluatenoncommitted(model, aᶜ, policy, grid, guess; tolerance=valuationtolerance, maxiters=maxvaluationiters, relaxation, verbose=0)
        complementarity = policycomplementarity(evaluation)
        gap, residual = maximum(evaluation.gain), maximum(abs, complementarity)
        if verbose >= 1
            @info "Non-committed policy consistency" iteration valuations=maximum(evaluation.residuals) gain=gap complementarity=residual
        end
        if gap ≤ tolerance && residual ≤ tolerance
            return NonCommittedSolution(policy, evaluation, complementarity, policyregions(evaluation), iteration)
        end
        departure, pooling, neutral = hiddenpolicygains(model, grid, evaluation.allocations, evaluation.u)
        previous = copy(policy)
        for j in axes(policy, 2), i in 2:size(policy, 1)-1
            if evaluation.gain[i, j] ≤ tolerance && abs(complementarity[i, j]) ≤ tolerance
                continue
            end
            # A zero-drift optimum is consistent with pooling, unless the value is flat.
            target = departure[i, j] > max(pooling[i, j], neutral[i, j]) ? upper : aᶜ
            if evaluation.gain[i, j] ≤ tolerance
                target = evaluation.u[i, j] > evaluation.u[i - 1, j] ? aᶜ : upper
            end
            policy[i, j] = policyrelaxation == 1 ? target : clamp(policy[i, j] + policyrelaxation * (target - policy[i, j]), aᶜ, upper)
        end
        if policy == previous
            error("The active set stalled with gain=$(gap), complementarity=$(residual); an interior-policy branch may be required.")
        end
        guess = evaluation
    end
    error("Non-committed policy consistency did not converge after $(maxiters) iterations; gain=$(gap), complementarity=$(residual).")
end
