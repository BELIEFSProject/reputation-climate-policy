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
        ratios[node] = ratio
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

"Solve (r + rate - generator) values = flows + rate * next. The stationary tail has rate = 0."
function carbonsolver(model, grid, scale, initial; tolerance=1e-7, maxiters=120, relaxation=0.7)
    r, government = model.household.r, model.government
    T = eltype(initial)
    sample = noncommittedtaxallocation(model, 0., first(grid.xᶜ), initial[1, 1], initial[1, 2], first(grid.sᶜ), 0., 0.)
    allocations = Array{typeof(sample)}(undef, size(grid))
    publicgenerator = noncommittedgeneratorprototype(grid, T)
    governmentgenerator, privatesystem, governmentsystem = copy(publicgenerator), copy(publicgenerator), copy(publicgenerator)
    privatefactor = LA.lu(discountedgenerator!(privatesystem, publicgenerator, one(T)))
    governmentfactor = LA.lu(discountedgenerator!(governmentsystem, governmentgenerator, one(T)))
    rhs, residual = similar(initial, prod(size(grid)), 3), similar(initial, prod(size(grid)), 3)
    nx = length(grid.xᶜ)
    function solve!(current, ratio, next, rate, aᶜ, sᶜ, velocity)
        discount = r + rate
        for iteration in 1:maxiters
            carbonallocations!(allocations, ratio, model, grid, current, sᶜ, aᶜ)
            carbongenerators!(publicgenerator, governmentgenerator, model, grid, sᶜ, velocity, allocations)
            discountedgenerator!(privatesystem, publicgenerator, discount)
            discountedgenerator!(governmentsystem, governmentgenerator, discount)
            @inbounds for node in eachindex(allocations)
                a = allocations[node]
                rhs[node, 1] = a.allocation.pᶜ + rate * next[node, 1]
                rhs[node, 2] = collateralprofit(model, a.allocation) + rate * next[node, 2]
                rhs[node, 3] = governmentpayoff(a.allocation.welfare, a.τⁿᶜ, government) + rate * next[node, 3]
            end
            LA.mul!(view(residual, :, 1:2), privatesystem, view(current, :, 1:2))
            LA.mul!(view(residual, :, 3), governmentsystem, view(current, :, 3))
            residual .= rhs .- residual
            gap = SA.SVector(ntuple(j -> maximum(abs, view(residual, :, j)) / (r * scale[j]), 3))
            if maximum(gap) <= tolerance
                gain = carbonhiddengain(model, grid, allocations, view(current, :, 3))
                investment = maximum(a -> a.allocation.investment, view(allocations, :, nx, :))
                gain <= tolerance || error("The hidden-levy gain exceeds tolerance: $(gain).")
                investment <= tolerance || error("Investment reaches the upper capacity boundary: $(investment). Increase the capacity domain.")
                return gap, gain, investment, iteration
            end
            privatechange = LA.lu!(privatefactor, privatesystem) \ view(residual, :, 1:2)
            governmentchange = LA.lu!(governmentfactor, governmentsystem) \ view(residual, :, 3)
            view(current, :, 1:2) .+= relaxation .* privatechange
            view(current, :, 3) .+= relaxation .* governmentchange
        end
        gap = maximum(j -> maximum(abs, view(residual, :, j)) / (r * scale[j]), 1:3)
        error("Non-committed valuation failed at issuance $(aᶜ) and implicit rate $(rate). Scaled residual $(gap) after $(maxiters) iterations.")
    end
end

function carboninitial(model, grid, a, nodes, weights)
    tail = issuancecontinuation(model, a, first(grid.xᶜ))
    values = zeros(eltype(grid.sᶜ), prod(size(grid)), 4)
    indices = LinearIndices(size(grid))
    Threads.@threads for j in eachindex(grid.xᶜ)
        for k in eachindex(grid.sᶜ)
            private = first(issuancevalue(model, tail, grid.xᶜ[j], grid.sᶜ[k], nodes, weights))
            for i in eachindex(grid.m)
                values[indices[i, j, k], 1:3] .= private
            end
        end
    end
    values
end

function carbonpolicies(grid::CarbonGrid, values, fields)
    map(fields) do j
        FI.linear_interp((grid.m, grid.xᶜ, grid.sᶜ), reshape(view(values, :, j), size(grid)); extrap=FI.ClampExtrap())
    end
end

function carbonterminal(tail::CarbonNonCommittedTail, grid)
    policies = carbonpolicies(tail.grid, tail.values, (1, 2, 3, 4))
    points = collect(Iterators.product(grid.m, grid.xᶜ, grid.sᶜ))
    values = threadedmap(p -> SA.SVector(map(itp -> itp(p), policies)), vec(points))
    Matrix(transpose(reduce(hcat, values)))
end

function solvecarbontail(model, grid::CarbonGrid, a, nodes, weights; kwargs...)
    initial = carboninitial(model, grid, a, nodes, weights)
    scale = SA.SVector(model.clean.c, maximum(abs, view(initial, :, 2)), maximum(abs, view(initial, :, 3)))
    solve! = carbonsolver(model, grid, scale, initial; kwargs...)
    solve!(view(initial, :, 1:3), view(initial, :, 4), initial, 0., a, grid.sᶜ, zero.(grid.sᶜ))
    CarbonNonCommittedTail(grid, initial), scale
end

function solvenoncommitted(model::CumulativeModel, announcement::IssuanceAnnouncement, grid::CarbonGrid, t, nodes, weights; kwargs...)
    solvenoncommitted(model.government, model, announcement, grid, t, nodes, weights; kwargs...)
end

function solvenoncommitted(::CostlessGovernment, model::CumulativeModel, announcement, grid, t, nodes, weights; kwargs...)
    error("The hidden-action solver requires positive implementation costs. A costless government needs an equilibrium selection.")
end

function solvenoncommitted(::Government, model, announcement, grid, t, nodes, weights; tailtolerance=5e-5, verbose=true, kwargs...)
    H, r = last(t), model.household.r
    sᶜ, _ = carboncoordinates(model, grid, H)
    match = CarbonGrid(grid.m, grid.xᶜ, sᶜ)
    Δs = sᶜ[2] - sᶜ[1]
    drift = model.dirty.η * model.dirty.kᵈ
    a = announcement(H)
    tailgrid = n -> CarbonGrid(grid.m, grid.xᶜ, range(first(sᶜ); step=Δs, length=length(sᶜ) + ceil(Int, n * drift / (r * Δs))))
    coarse, _ = solvecarbontail(model, tailgrid(8), a, nodes, weights; kwargs...)
    tail, scale = solvecarbontail(model, tailgrid(10), a, nodes, weights; kwargs...)
    terminal = carbonterminal(tail, match)
    previous = carbonterminal(coarse, match)
    tailerror = maximum(abs, (terminal[:, 1:3] .- previous[:, 1:3]) ./ transpose(scale))
    tailerror <= tailtolerance || error("The non-committed continuation is sensitive to the upper carbon boundary: $(tailerror).")
    verbose && @info "Non-committed continuation" issuance=a carbonboundary=last(tail.grid.sᶜ) tailerror

    T = eltype(terminal)
    dates = length(t)
    values = Array{T}(undef, size(terminal)..., dates)
    values[:, :, end] .= terminal
    aᶜ = announcement.(t)
    residuals, gain, upperinvestment = zeros(T, 3, dates), zeros(T, dates), zeros(T, dates)
    iterations = zeros(Int, dates)
    solve! = carbonsolver(model, grid, scale, terminal; kwargs...)
    for k in (dates - 1):-1:1
        sᶜ, velocity = carboncoordinates(model, grid, t[k])
        next, current = view(values, :, 1:3, k + 1), view(values, :, 1:3, k)
        copyto!(current, next)
        rate = inv(t[k + 1] - t[k])
        gap, gain[k], upperinvestment[k], iterations[k] = solve!(current, view(values, :, 4, k), next, rate, aᶜ[k], sᶜ, velocity)
        residuals[:, k] .= gap
        if verbose && (k == dates - 1 || k == 1 || k % 10 == 0)
            @info "Non-committed backward equilibrium" t=t[k] iterations=iterations[k] residual=maximum(gap) hidden=gain[k]
        end
    end
    CarbonNonCommittedTransition(model, grid, t, aᶜ, values, scale, residuals, gain, upperinvestment, iterations, tail, tailerror)
end
