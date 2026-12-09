"The upper carbon node moves at the maximum physical emissions rate."
function carboncoordinates(model, grid::CarbonGrid, t)
    velocity = carbonspeed(model, grid) .* (grid.sᶜ .- first(grid.sᶜ))
    grid.sᶜ .+ t .* velocity, velocity
end

function noncommittedgeneratorprototype(grid::CarbonGrid, ::Type{T}) where T
    nm, nx, ns = size(grid)
    rows, columns = Int[], Int[]
    for (node, index) in enumerate(CartesianIndices((nm, nx, ns)))
        i, j, k = Tuple(index)
        neighbours = (node, i > 1 ? node - 1 : node, i < nm ? node + 1 : node, j < nx ? node + nm : node, k > 1 ? node - nm * nx : node, k < ns ? node + nm * nx : node)
        append!(rows, fill(node, length(neighbours)))
        append!(columns, neighbours)
    end
    nodes = nm * nx * ns
    SparseArrays.sparse(rows, columns, zeros(T, length(rows)), nodes, nodes)
end

function carbongenerators!(publicgenerator, governmentgenerator, model, grid, sᶜ, velocity, allocations)
    nm, nx, ns = size(grid)
    Δm = grid.m[2] - grid.m[1]
    @inbounds for (node, index) in enumerate(CartesianIndices(allocations))
        i, j, k = Tuple(index)
        a = allocations[node]
        investment = j < nx ? a.allocation.investment / (grid.xᶜ[j + 1] - grid.xᶜ[j]) : zero(a.τᶜ)
        carbon = a.allocation.e - velocity[k]
        lower = k > 1 ? max(-carbon, zero(carbon)) / (sᶜ[k] - sᶜ[k - 1]) : zero(carbon)
        upper = k < ns ? max(carbon, zero(carbon)) / (sᶜ[k + 1] - sᶜ[k]) : zero(carbon)
        for (generator, measure) in ((publicgenerator, Val(:public)), (governmentgenerator, Val(:noncommitted)))
            left, right = beliefstencil(grid, model.government, measure, a, Δm, model.signal, i)
            generator[node, node] = -(left + right + investment + lower + upper)
            if i > 1
                generator[node, node - 1] = left
            end
            if i < nm
                generator[node, node + 1] = right
            end
            if j < nx
                generator[node, node + nm] = investment
            end
            if k > 1
                generator[node, node - nm * nx] = lower
            end
            if k < ns
                generator[node, node + nm * nx] = upper
            end
        end
    end
end

@inline function carbonbeliefslope(u, grid, i, node)
    (i == 1 || i == length(grid.m)) && return zero(eltype(u))
    (u[node + 1] - u[node]) / (grid.m[i + 1] - grid.m[i])
end

function carbonallocations!(allocations, ratios, model, grid, values, sᶜ, aᶜ)
    u = view(values, :, 3)
    indices = CartesianIndices(allocations)
    Threads.@threads for node in eachindex(allocations)
        i, j, k = Tuple(indices[node])
        ∂ₘu = carbonbeliefslope(u, grid, i, node)
        ratio = noncommittedratio(∂ₘu, model.government, model.signal)
        a = noncommittedtaxallocation(model, allocationbelief(grid, i), grid.xᶜ[j], values[node, 1], values[node, 2], sᶜ[k], aᶜ, ratio)
        allocations[node] = a
        ratios[node] = iszero(a.τᶜ) ? zero(ratio) : ratio
    end
end

"Gain from the best hidden levy when production, emissions and the filter are frozen."
function carbonhiddengain(model, grid, allocations, u)
    gain = zero(eltype(u))
    for (node, index) in enumerate(CartesianIndices(allocations))
        a = allocations[node]
        ∂ₘu = carbonbeliefslope(u, grid, index[1], node)
        slope = levyloading(grid, a, model.signal) * ∂ₘu
        upper = permitprice(0., a.allocation.pᵈ, model.dirty)
        τ = clamp(slope / model.government.κτ, zero(upper), upper)
        gain = max(gain, slope * (τ - a.τⁿᶜ) + policycost(a.τⁿᶜ, model.government) - policycost(τ, model.government))
    end
    gain
end

"From the common zero-issuance date onwards, the private path and payoff are independent of beliefs."
function noncommittedterminal!(terminal, model, grid, tail, sᶜ)
    indices = LinearIndices(size(grid))
    Threads.@threads for j in eachindex(grid.xᶜ)
        for k in eachindex(sᶜ)
            (q, b, u), _, _ = netzeroterminal(model, tail, grid.xᶜ[j], sᶜ[k])
            for i in eachindex(grid.m)
                node = indices[i, j, k]
                terminal[node, 1] = q
                terminal[node, 2] = b
                terminal[node, 3] = u
                terminal[node, 4] = one(q)
            end
        end
    end
end

function solvenoncommitted(model::CumulativeModel, announcement, grid::CarbonGrid, t, tail::NetZeroContinuation; kwargs...)
    solvenoncommitted(model.government, model, announcement, grid, t, tail; kwargs...)
end

function solvenoncommitted(::CostlessGovernment, model::CumulativeModel, announcement, grid::CarbonGrid, t, tail::NetZeroContinuation; kwargs...)
    error("The cumulative-carbon solver requires positive implementation costs for the regular hidden-action policy. A costless government needs an equilibrium selection.")
end

"Backward implicit Euler. Freeze the market allocation and policy, value cash flows, then update both to consistency."
function solvenoncommitted(government::Government, model::CumulativeModel, announcement, grid::CarbonGrid, t, tail::NetZeroContinuation; tolerance=1e-7, maxiters=100, relaxation=0.7, verbose=true)
    r = model.household.r
    nodes, dates = prod(size(grid)), length(t)
    T = promote_type(typeof(r), eltype(grid.m), eltype(grid.xᶜ), eltype(grid.sᶜ))
    values = Array{T}(undef, nodes, 4, dates)
    aᶜ = Vector{T}(undef, dates)
    aᶜ[1:end-1] .= announcement.(view(t, 1:dates-1))
    aᶜ[end] = zero(T)
    sᶜ, _ = carboncoordinates(model, grid, last(t))
    terminal = view(values, :, :, dates)
    noncommittedterminal!(terminal, model, grid, tail, sᶜ)
    scale = SA.SVector(model.clean.c, max(maximum(abs, view(terminal, :, 2)), sqrt(eps(T))), maximum(abs, view(terminal, :, 3)))
    residuals = zeros(T, 3, dates)
    gain, upperinvestment = zeros(T, dates), zeros(T, dates)
    iterations = zeros(Int, dates)
    upperinvestment[end] = cleaninvestment(maximum(view(reshape(view(terminal, :, 1), size(grid)), :, length(grid.xᶜ), :)), model.clean)

    sample = noncommittedtaxallocation(model, zero(T), first(grid.xᶜ), terminal[1, 1], terminal[1, 2], first(grid.sᶜ), first(aᶜ), zero(T))
    allocations = Array{typeof(sample)}(undef, size(grid))
    publicgenerator = noncommittedgeneratorprototype(grid, T)
    governmentgenerator, privatesystem, governmentsystem = copy(publicgenerator), copy(publicgenerator), copy(publicgenerator)
    privatefactor = LA.lu(discountedgenerator!(privatesystem, publicgenerator, one(T)))
    governmentfactor = LA.lu(discountedgenerator!(governmentsystem, governmentgenerator, one(T)))
    rhs, residual = Matrix{T}(undef, nodes, 3), Matrix{T}(undef, nodes, 3)
    nx = length(grid.xᶜ)
    for k in (dates - 1):-1:1
        Δt = t[k + 1] - t[k]
        discount = r + inv(Δt)
        sᶜ, velocity = carboncoordinates(model, grid, t[k])
        next = view(values, :, 1:3, k + 1)
        current = view(values, :, 1:3, k)
        ratio = view(values, :, 4, k)
        copyto!(current, next)
        for iteration in 1:maxiters
            carbonallocations!(allocations, ratio, model, grid, current, sᶜ, aᶜ[k])
            carbongenerators!(publicgenerator, governmentgenerator, model, grid, sᶜ, velocity, allocations)
            discountedgenerator!(privatesystem, publicgenerator, discount)
            discountedgenerator!(governmentsystem, governmentgenerator, discount)
            @inbounds for node in eachindex(allocations)
                a = allocations[node]
                rhs[node, 1] = a.allocation.pᶜ + next[node, 1] / Δt
                rhs[node, 2] = collateralprofit(model, a.allocation) + next[node, 2] / Δt
                rhs[node, 3] = governmentpayoff(a.allocation.welfare, a.τⁿᶜ, government) + next[node, 3] / Δt
            end
            LA.mul!(view(residual, :, 1:2), privatesystem, view(current, :, 1:2))
            LA.mul!(view(residual, :, 3), governmentsystem, view(current, :, 3))
            residual .= rhs .- residual
            for j in 1:3
                residuals[j, k] = maximum(abs, view(residual, :, j)) / (r * scale[j])
            end
            iterations[k] = iteration
            maximum(view(residuals, :, k)) <= tolerance && break
            privatechange = LA.lu!(privatefactor, privatesystem) \ view(residual, :, 1:2)
            governmentchange = LA.lu!(governmentfactor, governmentsystem) \ view(residual, :, 3)
            view(current, :, 1:2) .+= relaxation .* privatechange
            view(current, :, 3) .+= relaxation .* governmentchange
        end
        gap = maximum(view(residuals, :, k))
        gap <= tolerance || error("Non-committed implicit step failed at t=$(t[k]); scaled residual=$(gap) after $(maxiters) iterations.")
        gain[k] = carbonhiddengain(model, grid, allocations, view(current, :, 3))
        upperinvestment[k] = maximum(a -> a.allocation.investment, view(allocations, :, nx, :))
        if verbose && (k == dates - 1 || k == 1 || k % 10 == 0)
            @info "Non-committed backward equilibrium" t=t[k] iterations=iterations[k] residual=gap hidden=gain[k]
        end
    end
    maximum(upperinvestment) <= tolerance || error("Investment reaches the upper capacity boundary; increase the capacity domain. Maximum investment=$(maximum(upperinvestment)).")
    maximum(gain) <= tolerance || error("The hidden-levy gain exceeds tolerance: $(maximum(gain)).")
    CarbonNonCommittedTransition(model, grid, t, aᶜ, values, scale, residuals, gain, upperinvestment, iterations)
end
