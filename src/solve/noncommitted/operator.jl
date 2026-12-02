beliefdrift(a, ::Val{:noncommitted}, ::Signal) = a.bφ
beliefdrift(a, ::Val{:departure}, signal) = beliefdrift(zero(a.τᶜ), a.allocation.τ, a.σφ, signal)
beliefdrift(a, ::Val{:deviation}, signal) = beliefdrift(a.τᶜ, a.allocation.τ, a.σφ, signal)

function beliefstencil(::AbstractGovernment, ::Val{:public}, a, Δφ, ::Signal)
    diffusion = a.σφ^2 / (2Δφ^2)
    return diffusion, diffusion
end

function beliefstencil(::CostlessGovernment, measure::Union{Val{:noncommitted}, Val{:departure}, Val{:deviation}}, a, Δφ, signal)
    bφ = beliefdrift(a, measure, signal)
    diffusion = a.σφ^2 / (2Δφ^2)
    left = diffusion + max(-bφ, 0) / Δφ
    right = diffusion + max(bφ, 0) / Δφ

    return left, right
end

function beliefstencil(::Government, measure::Union{Val{:noncommitted}, Val{:departure}, Val{:deviation}}, a, Δφ, signal)
    bφ = beliefdrift(a, measure, signal)
    downward = signal.ϵ / signal.σ * a.σφ * a.allocation.τ
    diffusion = a.σφ^2 / (2Δφ^2)
    left = diffusion + downward / Δφ
    right = diffusion + (downward + bφ) / Δφ

    return left, right
end

noncommittedgenerator(model, grid, allocations) = noncommittedgenerator(Val(:public), model, grid, allocations)

"Monotone state generator for valuation measures and frozen hidden deviations."
function noncommittedgenerator(measure::Val, model, grid, allocations)
    T = promote_type(eltype(grid.φ), typeof(first(allocations).σφ), typeof(first(allocations).allocation.investment))
    generator = noncommittedgeneratorprototype(grid, T)
    noncommittedgenerator!(generator, measure, model, grid, allocations)
end

"Fixed sparsity includes zero transition rates, so policy evaluation can overwrite entries in place."
function noncommittedgeneratorprototype(grid::NonCommittedGrid, ::Type{T}) where T
    beliefs, capacities = size(grid)
    nodes = beliefs * capacities
    rows, columns = Int[], Int[]
    sizehint!(rows, 4nodes)
    sizehint!(columns, 4nodes)
    for j in 1:capacities, i in 1:beliefs
        k = i + (j - 1) * beliefs
        push!(rows, k)
        push!(columns, k)
        if i > 1
            push!(rows, k)
            push!(columns, k - 1)
        end
        if i < beliefs
            push!(rows, k)
            push!(columns, k + 1)
        end
        if j < capacities
            push!(rows, k)
            push!(columns, k + beliefs)
        end
    end
    SparseArrays.sparse(rows, columns, zeros(T, length(rows)), nodes, nodes)
end

function noncommittedgenerator!(generator, measure::Val, model, grid, allocations)
    beliefs, capacities = size(grid)
    Δφ, Δx = grid.φ[2] - grid.φ[1], grid.xᶜ[2] - grid.xᶜ[1]
    @inbounds for j in 1:capacities, i in 1:beliefs
        k = i + (j - 1) * beliefs
        a = allocations[i, j]
        left, right = beliefstencil(model.government, measure, a, Δφ, model.signal)
        left = i > 1 ? left : zero(left)
        right = i < beliefs ? right : zero(right)
        # The upper capacity boundary is a no-investment region, checked after convergence.
        investment = j < capacities ? a.allocation.investment / Δx : zero(left)
        generator[k, k] = -left - right - investment
        if i > 1
            generator[k, k - 1] = left
        end
        if i < beliefs
            generator[k, k + 1] = right
        end
        if j < capacities
            generator[k, k + beliefs] = investment
        end
    end
    generator
end

function discountedgenerator!(system, generator, r)
    SparseArrays.nonzeros(system) .= .-SparseArrays.nonzeros(generator)
    @inbounds for k in axes(system, 1)
        system[k, k] += r
    end
    system
end

hiddenpolicygains(model, grid, allocations, u) = hiddenpolicygains(model.government, model, grid, allocations, u)

"Frozen-filter gains from zero levy, committed levy and zero belief drift."
function hiddenpolicygains(::CostlessGovernment, model, grid, allocations, u)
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
        derivative = (u[i + 1, j] - u[i, j]) / Δφ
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

"Forward derivative for the upward controlled transition; endpoint beliefs remain absorbing."
function beliefderivative(::Government, values, grid)
    derivative = similar(values)
    Δφ = grid.φ[2] - grid.φ[1]
    derivative[1:end-1, :] .= (view(values, 2:size(values, 1), :) .- view(values, 1:size(values, 1)-1, :)) ./ Δφ
    derivative[end, :] .= (values[end, :] .- values[end - 1, :]) ./ Δφ
    derivative
end

"Backward derivative used by the costless government's equilibrium drift."
function beliefderivative(::CostlessGovernment, values, grid)
    derivative = similar(values)
    Δφ = grid.φ[2] - grid.φ[1]
    derivative[1, :] .= (values[2, :] .- values[1, :]) ./ Δφ
    derivative[2:end, :] .= (view(values, 2:size(values, 1), :) .- view(values, 1:size(values, 1)-1, :)) ./ Δφ
    derivative
end
