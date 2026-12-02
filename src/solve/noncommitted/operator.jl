beliefdrift(a, ::Val{:noncommitted}, signal) = a.bφ
beliefdrift(a, ::Val{:departure}, signal) = beliefdrift(zero(a.τᶜ), a.allocation.τ, a.σφ, signal)
beliefdrift(a, ::Val{:deviation}, signal) = beliefdrift(a.τᶜ, a.allocation.τ, a.σφ, signal)

function beliefstencil(government::AbstractGovernment, ::Val{:public}, a, Δφ, signal)
    diffusion = a.σφ^2 / (2Δφ^2)
    diffusion, diffusion
end

function beliefstencil(government::CostlessGovernment, measure::Union{Val{:noncommitted}, Val{:departure}, Val{:deviation}}, a, Δφ, signal)
    bφ = beliefdrift(a, measure, signal)
    diffusion = a.σφ^2 / (2Δφ^2)
    diffusion + max(-bφ, zero(bφ)) / Δφ, diffusion + max(bφ, zero(bφ)) / Δφ
end

function beliefstencil(government::Government, measure::Union{Val{:noncommitted}, Val{:departure}, Val{:deviation}}, a, Δφ, signal)
    bφ = beliefdrift(a, measure, signal)
    # Freeze this O(Δφ) artificial diffusion across hidden actions, retaining a common central derivative and a concave Hamiltonian.
    driftbound = signal.ϵ / signal.σ * a.σφ * max(a.allocation.τ, a.τᶜ - a.allocation.τ)
    diffusion = a.σφ^2 / (2Δφ^2) + driftbound / (2Δφ)
    diffusion - bφ / (2Δφ), diffusion + bφ / (2Δφ)
end

noncommittedgenerator(model, grid, allocations) = noncommittedgenerator(Val(:public), model, grid, allocations)

"Monotone state generator for valuation measures and frozen hidden deviations."
function noncommittedgenerator(measure::Val, model, grid, allocations)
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
        left, right = beliefstencil(model.government, measure, a, Δφ, model.signal)
        left = i > 1 ? left : zero(left)
        right = i < beliefs ? right : zero(right)
        # The upper capacity boundary is a no-investment region, checked after convergence.
        investment = j < capacities ? a.allocation.investment / Δx : zero(left)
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

hiddenpolicygains(model, grid, allocations, u) = hiddenpolicygains(model.government, model, grid, allocations, u)

"Frozen-filter gains from zero levy, committed levy and zero belief drift."
function hiddenpolicygains(government::CostlessGovernment, model, grid, allocations, u)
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
    end
    departure, pooling, neutral
end

"Frozen-filter gains from zero, committed and optimal interior levies."
function hiddenpolicygains(government::Government, model, grid, allocations, u)
    departure, pooling, interior = zero(u), zero(u), zero(u)
    beliefs, capacities = size(u)
    Δφ = grid.φ[2] - grid.φ[1]
    for j in 1:capacities, i in 2:beliefs-1
        a = allocations[i, j]
        derivative = (u[i + 1, j] - u[i - 1, j]) / (2Δφ)
        baseline = a.bφ * derivative
        gain = @closure τ -> begin
            drift = beliefdrift(τ, a.allocation.τ, a.σφ, model.signal)
            drift * derivative - baseline + policycost(a.τⁿᶜ, government) - policycost(τ, government)
        end
        departure[i, j] = gain(zero(a.τᶜ))
        pooling[i, j] = gain(a.τᶜ)
        coefficient = model.signal.ϵ / model.signal.σ * a.σφ / government.κτ
        vertex = clamp(coefficient * derivative, zero(a.τᶜ), a.τᶜ)
        interior[i, j] = gain(vertex)
    end
    # At absorbing beliefs zero levy saves the entire private cost.
    departure[1, :] .= map(a -> policycost(a.τⁿᶜ, government), view(allocations, 1, :))
    departure[end, :] .= map(a -> policycost(a.τⁿᶜ, government), view(allocations, beliefs, :))
    departure, pooling, interior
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
