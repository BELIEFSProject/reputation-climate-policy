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
    regions = fill(:absorbing, size(evaluation.u))
    for j in axes(regions, 2), i in 2:size(regions, 1)-1
        a = evaluation.allocations[i, j]
        ratio = iszero(a.τᶜ) ? zero(a.τᶜ) : a.τⁿᶜ / a.τᶜ
        regions[i, j] = iszero(a.τᶜ) ? :uninformative : ratio <= tolerance ? :departure : 1 - ratio <= tolerance ? :pooling : :interior
    end
    regions
end

"Corner active-set candidate; retain indifference, including supplied interior policies."
function solvenoncommitted(model::AbstractModel, aᶜ; grid=NonCommittedGrid(), initial=:departure, tolerance=1e-7, valuationtolerance=1e-8, maxiters=100, maxvaluationiters=1000, relaxation=0.25, policyrelaxation=1.0, verbose=true, guess=nothing)
    if !(0 < policyrelaxation <= 1 && tolerance > 0 && maxiters >= 1)
        throw(ArgumentError("Require positive incentive tolerance and 0<policyrelaxation≤1."))
    end
    if model.government.κτ > 0
        initialratio = initial === :departure ? zero(aᶜ) : initial === :pooling ? one(aᶜ) : oftype(aᶜ, 0.5)
        valueguess = initial isa NonCommittedSolution ? initial.evaluation : guess
        candidate = solvestationarynoncommitted(model, aᶜ; grid, initial=initialratio, guess=valueguess, tolerance, maxiters, verbose)
        evaluation = candidate.evaluation
        policy = map(CartesianIndices(candidate.ratio)) do index
            i, j = Tuple(index)
            φ = grid.φ[i]
            isone(φ) ? model.dirty.η * model.dirty.kᵈ : clamp((evaluation.allocations[i, j].allocation.a - φ * aᶜ) / (1 - φ), aᶜ, model.dirty.η * model.dirty.kᵈ)
        end
        return NonCommittedSolution(policy, evaluation, candidate.closure, candidate.regions, candidate.solution.stats.nsteps)
    end
    upper = model.dirty.η * model.dirty.kᵈ
    dimensions = (length(grid.φ), length(grid.xᶜ))
    policy = if initial isa NonCommittedSolution
        guess = initial.evaluation
        copy(initial.aⁿᶜ)
    elseif initial isa AbstractMatrix
        copy(initial)
    elseif initial === :departure || initial === :pooling || initial isa Real
        fill(initial === :departure ? upper : initial === :pooling ? aᶜ : initial, dimensions)
    else
        throw(ArgumentError("Initial policy must be :departure, :pooling, issuance, a matrix or a previous solution."))
    end
    if size(policy) != dimensions
        throw(ArgumentError("The initial policy must match the grid."))
    end
    T = promote_type(eltype(grid.φ), typeof(aᶜ), typeof(model.household.r))
    policy = Matrix{T}(policy)
    # Boundary selections: no policy at φ=0; the unidentified action at φ=1 is set to aᶜ.
    policy[1, :] .= upper
    policy[end, :] .= aᶜ
    gap, residual = T(Inf), T(Inf)
    for iteration in 1:maxiters
        evaluation = evaluatenoncommitted(model, aᶜ, policy; grid, tolerance=valuationtolerance, maxiters=maxvaluationiters, relaxation, verbose=false, guess)
        complementarity = policycomplementarity(evaluation)
        gap, residual = maximum(evaluation.gain), maximum(abs, complementarity)
        if verbose
            @info "Non-committed policy consistency" iteration valuations=maximum(evaluation.residuals) gain=gap complementarity=residual
        end
        if gap <= tolerance && residual <= tolerance
            return NonCommittedSolution(policy, evaluation, complementarity, policyregions(evaluation), iteration)
        end
        departure, pooling, neutral = hiddenpolicygains(model, grid, evaluation.allocations, evaluation.u)
        previous = copy(policy)
        for j in axes(policy, 2), i in 2:size(policy, 1)-1
            if evaluation.gain[i, j] <= tolerance && abs(complementarity[i, j]) <= tolerance
                continue
            end
            # A zero-drift optimum is consistent with pooling, unless the value is flat.
            target = departure[i, j] > max(pooling[i, j], neutral[i, j]) ? upper : aᶜ
            if evaluation.gain[i, j] <= tolerance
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
