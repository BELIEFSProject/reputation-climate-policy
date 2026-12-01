"Monotone state generator for valuation measures and frozen hidden deviations."
function noncommittedgenerator(model, grid, allocations; measure=:public)
    if !(measure in (:public, :noncommitted, :deviation, :departure))
        throw(ArgumentError("Unknown valuation measure: $(measure)."))
    end
    beliefs, capacities = size(allocations)
    Δφ, Δx = grid.φ[2] - grid.φ[1], grid.xᶜ[2] - grid.xᶜ[1]
    rows, columns = Int[], Int[]
    rates = promote_type(eltype(grid.φ), typeof(first(allocations).σφ), typeof(first(allocations).allocation.investment))[]
    sizehint!(rows, 4length(allocations))
    sizehint!(columns, 4length(allocations))
    sizehint!(rates, 4length(allocations))
    for j in 1:capacities, i in 1:beliefs
        k = i + (j - 1) * beliefs
        a = allocations[i, j]
        bφ = measure === :public ? zero(a.bφ) : measure === :noncommitted ? a.bφ : beliefdrift(measure === :departure ? zero(a.τᶜ) : a.τᶜ, a.allocation.τ, a.σφ, model.signal)
        diffusion = a.σφ^2 / (2Δφ^2)
        if model.government.κτ > 0 && measure !== :public
            # Freeze this O(Δφ) artificial diffusion across hidden actions, retaining a common central derivative and a concave Hamiltonian.
            driftbound = model.signal.ϵ / model.signal.σ * a.σφ * max(a.allocation.τ, a.τᶜ - a.allocation.τ)
            diffusion += driftbound / (2Δφ)
            left = i > 1 ? diffusion - bφ / (2Δφ) : zero(diffusion)
            right = i < beliefs ? diffusion + bφ / (2Δφ) : zero(diffusion)
        else
            left = i > 1 ? diffusion + max(-bφ, zero(bφ)) / Δφ : zero(diffusion)
            right = i < beliefs ? diffusion + max(bφ, zero(bφ)) / Δφ : zero(diffusion)
        end
        # The upper capacity boundary is a no-investment region, checked after convergence.
        investment = j < capacities ? a.allocation.investment / Δx : zero(diffusion)
        for (column, rate) in ((k - 1, left), (k + 1, right), (k + beliefs, investment))
            if !iszero(rate)
                push!(rows, k)
                push!(columns, column)
                push!(rates, rate)
            end
        end
        push!(rows, k)
        push!(columns, k)
        push!(rates, -left - right - investment)
    end
    SparseArrays.sparse(rows, columns, rates, length(allocations), length(allocations))
end

"Frozen-filter gains from zero, committed and interior levies (zero drift when κτ=0)."
function hiddenpolicygains(model, grid, allocations, u)
    departure, pooling, neutral = zero(u), zero(u), zero(u)
    beliefs, capacities = size(u)
    Δφ = grid.φ[2] - grid.φ[1]
    for j in 1:capacities, i in 2:beliefs-1
        a = allocations[i, j]
        backward = (u[i, j] - u[i - 1, j]) / Δφ
        forward = (u[i + 1, j] - u[i, j]) / Δφ
        baseline = a.bφ * backward
        bzero = beliefdrift(zero(a.τᶜ), a.allocation.τ, a.σφ, model.signal)
        bcommitted = beliefdrift(a.τᶜ, a.allocation.τ, a.σφ, model.signal)
        departure[i, j] = bzero * backward - baseline
        pooling[i, j] = bcommitted * forward - baseline
        neutral[i, j] = -baseline
        κτ = model.government.κτ
        if κτ > 0
            derivative = (backward + forward) / 2
            baseline = a.bφ * derivative
            gain = @closure τ -> begin
                drift = beliefdrift(τ, a.allocation.τ, a.σφ, model.signal)
                drift * derivative - baseline + policycost(a.τⁿᶜ, model.government) - policycost(τ, model.government)
            end
            departure[i, j] = gain(zero(a.τᶜ))
            pooling[i, j] = gain(a.τᶜ)
            coefficient = model.signal.ϵ / model.signal.σ * a.σφ / κτ
            vertex = clamp(coefficient * derivative, zero(a.τᶜ), a.τᶜ)
            neutral[i, j] = gain(vertex)
        end
    end
    if model.government.κτ > 0
        # At absorbing beliefs the filter cannot move; zero levy saves the entire private cost.
        departure[1, :] .= map(a -> policycost(a.τⁿᶜ, model.government), view(allocations, 1, :))
        departure[end, :] .= map(a -> policycost(a.τⁿᶜ, model.government), view(allocations, beliefs, :))
    end
    departure, pooling, neutral
end

"Belief derivative for the incentive sign map; endpoint beliefs remain absorbing in the generator."
function beliefderivative(values, grid)
    derivative = similar(values)
    Δφ = grid.φ[2] - grid.φ[1]
    derivative[1, :] .= (values[2, :] .- values[1, :]) ./ Δφ
    derivative[end, :] .= (values[end, :] .- values[end - 1, :]) ./ Δφ
    derivative[2:end-1, :] .= (values[3:end, :] .- values[1:end-2, :]) ./ (2Δφ)
    derivative
end
