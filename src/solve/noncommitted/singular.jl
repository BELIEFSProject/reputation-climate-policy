"Change the government's implementation cost for a fixed announcement."
function implementationcost(model::CumulativeModel, κτ)
    government = model.government
    regular = Government(government.κᵇ, government.τ̄, government.υ, κτ)
    GeneralEquilibriumModel(model.household, model.firm, model.energy, model.dirty, model.clean, model.climate, model.bank, model.signal, regular)
end

function costlessconverged(solution, tolerance)
    maximum(solution.gain) <= tolerance && maximum(solution.policygap) <= tolerance
end

function carbonpolicychange(previous, current)
    difference = (a, b) -> abs(a - b)
    transition = mapreduce(difference, max, view(previous.values, :, 4, :), view(current.values, :, 4, :))
    tail = mapreduce(difference, max, view(previous.tail.values, :, 4), view(current.tail.values, :, 4))
    max(transition, tail)
end

initialimplementationcost(signal) = 0.1 * signal.ϵ^2
levyratioequation(κτ, signal) = κτ >= initialimplementationcost(signal) / 64

# For positive cost, extend the auxiliary ratio through a slack cap. The actual levy is zero there.
activecarbonpolicy(::Government, allocation) = true
activecarbonpolicy(::CostlessGovernment, allocation) = carbontaxed(allocation)

function carbonpolicyresidual(government::Government, ratio, slope, scale, signal)
    if levyratioequation(government.κτ, signal)
        # Scale the early continuation equations in levy ratios.
        return ratio - noncommittedratio(slope, government, signal)
    end
    # Close to zero cost the normalised best reply becomes steep in the value slope.
    cost = government.κτ / ((signal.ϵ / signal.σ)^2 * scale)
    ratio - clamp(ratio + (1 - ratio) * (slope / scale) - cost * ratio, 0., 1.)
end

fischerburmeister(x, y) = hypot(x, y) - x - y

function carbonpolicyresidual(::CostlessGovernment, ratio, slope, scale, signal)
    incentive = (signal.ϵ / signal.σ)^2 * (slope / scale)
    # The inner complementarity is at the pooling bound and the outer one is at departure.
    fischerburmeister(ratio, fischerburmeister(1 - ratio, incentive))
end

function carboncoupledconverged(::Government, retcode, residual, diagnostics, tolerance)
    SciMLBase.successful_retcode(retcode) && maximum(abs, residual) <= tolerance && diagnostics.gain <= tolerance
end

function carboncoupledconverged(::CostlessGovernment, retcode, residual, diagnostics, tolerance)
    # The Fischer–Burmeister equation uses signal scaling. Certify the underlying inequalities separately.
    finished = SciMLBase.successful_retcode(retcode) || retcode in (SciMLBase.ReturnCode.Stalled, SciMLBase.ReturnCode.ShrinkThresholdExceeded)
    finished && maximum(diagnostics.residual) <= tolerance && diagnostics.policygap <= tolerance && diagnostics.gain <= tolerance
end

struct CarbonCoupledEquations{O,S,V}
    operator::O
    scale::S
    physical::V
end

"Evaluate the private valuation equations, government HJB and levy condition at a time slice."
function (equations!::CarbonCoupledEquations)(out, scaled, parameters)
    @unpack operator, scale, physical = equations!
    @unpack model, grid, allocations = operator
    next, rate, aᶜ, m, velocity, reuse... = parameters
    r = model.household.r
    nodes = size(physical, 1)
    state = reshape(scaled, nodes, 4)
    residual = reshape(out, nodes, 4)
    u, ratio = view(physical, :, 3), view(physical, :, 4)
    values = view(residual, :, 1:3)

    view(physical, :, 1:3) .= view(state, :, 1:3) .* transpose(scale)
    # Trial allocations use feasible levies. The policy equation acts on the raw ratio.
    ratio .= clamp.(view(state, :, 4), 0., 1.)
    private = view(physical, :, 1:2)
    private .= max.(private, 0.)
    operator(values, view(physical, :, 1:3), ratio, next, rate, aᶜ, m, velocity, reuse...)
    @inbounds for field in 1:2, node in 1:nodes
        values[node, field] -= (r + rate) * min(state[node, field], 0.) * scale[field]
    end
    values ./= transpose(r .* scale)

    beliefs = length(grid.ℓ)
    indices = CartesianIndices(size(grid))
    @inbounds for node in 1:nodes
        i = indices[node][1]
        R = state[node, 4]
        if i == 1 || i == beliefs || !activecarbonpolicy(model.government, allocations[node])
            residual[node, 4] = R
        else
            slope = carbonbeliefslope(u, grid, i, node)
            residual[node, 4] = carbonpolicyresidual(model.government, R, slope, scale[3], model.signal)
        end
    end
    nothing
end

struct CarbonJacobian{J,S,V}
    differentiate!::J
    snapshot::S
    residual::V
end

"Clear markets once at the base point and reuse allocations at unperturbed nodes."
function (jacobian!::CarbonJacobian)(matrix, state, parameters)
    @unpack differentiate!, snapshot, residual = jacobian!
    equations! = differentiate!.equations!
    equations!(residual, state, parameters)
    copyto!(snapshot.values, equations!.physical)
    copyto!(snapshot.allocations, equations!.operator.allocations)
    differentiate!(matrix, state, (parameters..., snapshot), residual)
end

struct CarbonCoupledSolver{E,F,A,V,T}
    equations!::E
    nonlinear::F
    algorithm::A
    state::V
    residual::V
    tolerance::T
    maxiters::Int
    verbose::Int
end

function carboncoupledprototype(grid, ::Type{T}) where T
    stencil = noncommittedgeneratorprototype(grid, T)
    fill!(SparseArrays.nonzeros(stencil), one(T))
    nodes = size(stencil, 1)
    blocks = SparseArrays.sparse(1:3, 1:3, ones(T, 3), 4, 4)
    localcoupling = kron(SparseArrays.sparse(ones(T, 4, 4)), SparseArrays.spdiagm(0 => ones(T, nodes)))
    # Each value uses its own neighbours. The levy condition also uses the next belief's government value.
    slopes = [node for (node, index) in enumerate(CartesianIndices(size(grid))) if 1 < index[1] < length(grid.ℓ)]
    beliefcoupling = SparseArrays.sparse(3nodes .+ slopes, 2nodes .+ slopes .+ 1, ones(T, length(slopes)), 4nodes, 4nodes)
    kron(blocks, stencil) + localcoupling + beliefcoupling
end

function carboncoupledsolver(model, grid, scale, initial, policy; tolerance=1e-7, maxiters=120, verbose::Integer=1)
    T = eltype(initial)
    nodes = size(initial, 1)
    controls = (3nodes + 1):4nodes
    equations! = CarbonCoupledEquations(carbonoperator(model, grid, initial, policy), scale, similar(initial, nodes, 4))
    state = similar(initial, 4nodes)

    prototype = carboncoupledprototype(grid, T)
    # Each coordinate direction in the valuation stencil has a different residue modulo seven.
    indices = vec(CartesianIndices(size(grid)))
    colours = vec([field + 4mod(index[1] + 2index[2] + 3index[3], 7) for index in indices, field in 1:4])
    differentiate! = BoundedColouredJacobian(equations!, state, colours, controls, prototype)
    snapshot = CarbonAllocationSnapshot(similar(equations!.physical), similar(equations!.operator.allocations))
    jacobian! = CarbonJacobian(differentiate!, snapshot, similar(state))

    nonlinear = SciMLBase.NonlinearFunction{true}(equations!; jac=jacobian!, jac_prototype=prototype)
    algorithm = NonlinearSolve.TrustRegion(; autodiff=ADTypes.AutoFiniteDiff(), concrete_jac=true)
    CarbonCoupledSolver(equations!, nonlinear, algorithm, state, similar(state), tolerance, maxiters, Int(verbose))
end

struct CarbonCoupledFailure <: Exception
    message::String
end

Base.showerror(io::IO, failure::CarbonCoupledFailure) = print(io, failure.message)

"Solve the three valuation equations and the levy complementarity together."
function (solver::CarbonCoupledSolver)(current, ratio, next, rate, aᶜ, m, velocity)
    @unpack equations!, nonlinear, algorithm, state, residual, tolerance, maxiters = solver
    @unpack operator, scale, physical = equations!
    @unpack model, grid, allocations = operator

    nodes = length(ratio)
    guess = reshape(state, nodes, 4)
    view(guess, :, 1:3) .= current ./ transpose(scale)
    copyto!(view(guess, :, 4), ratio)
    if model.government isa Government && levyratioequation(model.government.κτ, model.signal)
        carbonratios!(view(guess, :, 4), grid, view(current, :, 3), model.government, model.signal)
    end
    view(guess, :, 4) .= clamp.(view(guess, :, 4), 0., 1.)
    parameters = (next, rate, aᶜ, m, velocity)
    problem = SciMLBase.NonlinearProblem(nonlinear, state, parameters)
    solution = NonlinearSolve.solve(problem, algorithm; abstol=tolerance, reltol=0., maxiters, show_trace=Val(solver.verbose >= 4))

    equations!(residual, solution.u, parameters)
    equations = reshape(residual, nodes, 4)
    # Certify the valuation residual at the feasible allocations.
    r = model.household.r
    raw = reshape(solution.u, nodes, 4)
    @inbounds for field in 1:2, node in 1:nodes
        equations[node, field] += (1 + rate / r) * min(raw[node, field], 0.)
    end
    copyto!(current, view(physical, :, 1:3))
    copyto!(ratio, view(physical, :, 4))
    gap = SA.SVector(ntuple(j -> maximum(abs, view(equations, :, j)), 3))
    diagnostics = carbondiagnostics(model, grid, allocations, current, ratio, scale, gap, solution.stats.nsteps, tolerance, next)
    if !carboncoupledconverged(model.government, solution.retcode, residual, diagnostics, tolerance)
        policygap = maximum(abs, view(equations, :, 4))
        throw(CarbonCoupledFailure("Coupled carbon equilibrium failed at κτ=$(model.government.κτ), rate=$(rate), valuation residual=$(maximum(gap)), policy residual=$(policygap), gain=$(diagnostics.gain), retcode=$(solution.retcode)."))
    end
    diagnostics
end

"In the stationary tail, investment and emissions only carry values towards higher grid nodes."
function solvecarbontail(::typeof(carboncoupledsolver), model, grid::CarbonGrid, policy::IssuanceMix, nodes, weights, previous...; tolerance=1e-7, kwargs...)
    initial = carbontailguess(model, grid, policy, nodes, weights, previous...)
    scale = SA.SVector(model.clean.c, maximum(abs, view(initial, :, 2)), maximum(abs, view(initial, :, 3)))
    nℓ, nx, nm = size(grid)
    values = reshape(initial, nℓ, nx, nm, 4)
    xᶜ, m = [last(grid.xᶜ)], [last(grid.m)]
    block = CarbonGrid(grid.ℓ, xᶜ, m)
    rate = zero(eltype(initial))
    velocity = zero.(m)
    solve! = carboncoupledsolver(model, block, scale, view(values, :, nx, nm, :), policy; tolerance, kwargs...)

    iterations = 0
    for k in nm:-1:1, j in nx:-1:1
        m[1], xᶜ[1] = grid.m[k], grid.xᶜ[j]
        jnext, knext = min(j + 1, nx), min(k + 1, nm)
        inversecapacity = j < nx ? inv(grid.xᶜ[jnext] - xᶜ[1]) : zero(rate)
        inversecarbon = k < nm ? inv(grid.m[knext] - m[1]) : zero(rate)
        next = CarbonTailNeighbours(view(values, :, jnext, k, 1:3), view(values, :, j, knext, 1:3), inversecapacity, inversecarbon)
        current, ratio = view(values, :, j, k, 1:3), view(values, :, j, k, 4)
        slice = solve!(current, ratio, next, rate, policy, m, velocity)
        iterations = max(iterations, slice.iterations)
    end

    operator = carbonoperator(model, grid, initial, policy)
    current, ratio = view(initial, :, 1:3), view(initial, :, 4)
    residual = similar(current)
    operator(residual, current, ratio, current, rate, policy, grid.m, zero.(grid.m))
    r = model.household.r
    gap = SA.SVector(ntuple(j -> maximum(abs, view(residual, :, j)) / (r * scale[j]), 3))
    diagnostics = carbondiagnostics(model, grid, operator.allocations, current, ratio, scale, gap, iterations, tolerance)
    if !(maximum(gap) <= tolerance && diagnostics.policygap <= tolerance && diagnostics.gain <= tolerance)
        throw(CarbonCoupledFailure("Stationary carbon blocks failed the full-grid checks at κτ=$(model.government.κτ). Valuation residual=$(maximum(gap)), policy residual=$(diagnostics.policygap), gain=$(diagnostics.gain)."))
    end
    CarbonNonCommittedTail(grid, initial, diagnostics), scale
end

"Retry a failed positive-cost step midway in log cost, using the last verified path."
function carboncoststep(model, announcement, grid, t, nodes, weights, previous, costs, κτ; tolerance, relaxation, verbose, kwargs...)
    signal = model.signal
    C = (signal.ϵ / signal.σ)^2
    for attempt in 0:5
        regular = implementationcost(model, κτ)
        trialcosts = vcat(costs, κτ)
        accuracy = levyratioequation(κτ, signal) ? tolerance : clamp(κτ * sqrt(tolerance) / (C * previous.scale[3]), 64eps(one(κτ)), tolerance)
        try
            return solvecarbonpath(carboncoupledsolver, regular, announcement, grid, t, nodes, weights, trialcosts, previous; tolerance=accuracy, verbose, kwargs...)
        catch failure
            if !(failure isa CarbonCoupledFailure)
                rethrow()
            end
            if isempty(costs)
                return solvecarbonpath(carbonsolver, regular, announcement, grid, t, nodes, weights, trialcosts, previous; tolerance, relaxation, verbose, kwargs...)
            end
            if attempt == 5
                rethrow()
            end
            κτ = sqrt(last(costs) * κτ)
            if verbose >= 2
                @info "Retrying with a smaller implementation-cost step" κτ previous=last(costs)
            end
        end
    end
end

"Select a costless equilibrium by continuation in the quadratic implementation cost."
function solvenoncommitted(government::CostlessGovernment, model, announcement, grid, t, nodes, weights; tolerance=1e-7, relaxation=0.7, verbose::Integer=1, kwargs...)
    previous = solvecarbonpath(carbonsolver, model, announcement, grid, t, nodes, weights, [government.κτ]; tolerance, relaxation, verbose, kwargs...)
    if costlessconverged(previous, tolerance)
        if verbose >= 1
            @info "Full departure passes the costless policy checks" gain=maximum(previous.gain) policygap=maximum(previous.policygap)
        end
        return previous
    end

    κ₀ = initialimplementationcost(model.signal)
    κmin = κ₀ / 4^9
    κτ = κ₀
    costs = typeof(κ₀)[]
    pathverbose = verbose >= 2 ? verbose : 0
    while true
        regular = carboncoststep(model, announcement, grid, t, nodes, weights, previous, costs, κτ; tolerance, relaxation, verbose=pathverbose, kwargs...)
        change = carbonpolicychange(previous, regular)
        previous = regular
        κτ = last(regular.costs)
        push!(costs, κτ)
        if verbose >= 2
            @info "Implementation-cost continuation" κτ change interior=sum(regular.interior)
        end
        if κτ <= κmin || (length(costs) > 1 && change <= sqrt(tolerance))
            break
        end
        κτ = max(κmin, κτ / 4)
    end

    candidate = solvecarbonpath(carboncoupledsolver, model, announcement, grid, t, nodes, weights, vcat(costs, government.κτ), previous; tolerance, verbose=pathverbose, kwargs...)
    if !costlessconverged(candidate, tolerance)
        error("The zero-cost endpoint failed the policy checks. Gain $(maximum(candidate.gain)), complementarity $(maximum(candidate.policygap)).")
    end
    if verbose >= 1
        @info "Selected costless equilibrium" gain=maximum(candidate.gain) policygap=maximum(candidate.policygap) singular=sum(candidate.interior) change=carbonpolicychange(previous, candidate)
    end
    candidate
end
