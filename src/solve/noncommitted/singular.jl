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

function carbonpolicyresidual(government::Government, ratio, slope, scale, signal)
    cost = government.κτ / ((signal.ϵ / signal.σ)^2 * scale)
    ratio - clamp(ratio + (1 - ratio) * slope - cost * ratio, 0., 1.)
end

fischerburmeister(x, y) = hypot(x, y) - x - y

function carbonpolicyresidual(::CostlessGovernment, ratio, slope, scale, signal)
    incentive = (signal.ϵ / signal.σ)^2 * slope
    # The inner complementarity is at the pooling bound and the outer one is at departure.
    fischerburmeister(ratio, fischerburmeister(1 - ratio, incentive))
end

function carboncoupledconverged(::Government, retcode, residual, diagnostics, tolerance)
    SciMLBase.successful_retcode(retcode) && maximum(abs, residual) <= tolerance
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
    copyto!(ratio, view(state, :, 4))
    operator(values, view(physical, :, 1:3), ratio, next, rate, aᶜ, m, velocity, reuse...)
    values ./= transpose(r .* scale)

    beliefs = length(grid.ℓ)
    indices = CartesianIndices(size(grid))
    @inbounds for node in 1:nodes
        i = indices[node][1]
        if i == 1 || i == beliefs || !carbontaxed(allocations[node])
            residual[node, 4] = ratio[node]
        else
            slope = carbonbeliefslope(u, grid, i, node) / scale[3]
            residual[node, 4] = carbonpolicyresidual(model.government, ratio[node], slope, scale[3], model.signal)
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
    lower::V
    upper::V
    tolerance::T
    maxiters::Int
    verbose::Int
end

function carboncoupledsolver(model, grid, scale, initial, policy; tolerance=1e-7, maxiters=120, verbose::Integer=1)
    T = eltype(initial)
    nodes = size(initial, 1)
    controls = (3nodes + 1):4nodes
    equations! = CarbonCoupledEquations(carbonoperator(model, grid, initial, policy), scale, similar(initial, nodes, 4))
    state = similar(initial, 4nodes)

    stencil = noncommittedgeneratorprototype(grid, T)
    fill!(SparseArrays.nonzeros(stencil), one(T))
    prototype = kron(SparseArrays.sparse(ones(T, 4, 4)), stencil)
    # Each coordinate direction in the valuation stencil has a different residue modulo seven.
    indices = vec(CartesianIndices(size(grid)))
    colours = vec([field + 4mod(index[1] + 2index[2] + 3index[3], 7) for index in indices, field in 1:4])
    differentiate! = BoundedColouredJacobian(equations!, state, colours, controls, prototype)
    snapshot = CarbonAllocationSnapshot(similar(equations!.physical), similar(equations!.operator.allocations))
    jacobian! = CarbonJacobian(differentiate!, snapshot, similar(state))

    lower, upper = fill(T(-Inf), 4nodes), fill(T(Inf), 4nodes)
    lower[1:2nodes] .= 0.
    lower[controls] .= 0.
    upper[controls] .= 1.

    nonlinear = SciMLBase.NonlinearFunction{true}(equations!; jac=jacobian!, jac_prototype=prototype)
    algorithm = NonlinearSolve.BoundedTrustRegion(; autodiff=ADTypes.AutoFiniteDiff(), concrete_jac=true)
    CarbonCoupledSolver(equations!, nonlinear, algorithm, state, similar(state), lower, upper, tolerance, maxiters, Int(verbose))
end

"Solve the three valuation equations and the levy complementarity together."
function (solver::CarbonCoupledSolver)(current, ratio, next, rate, aᶜ, m, velocity)
    @unpack equations!, nonlinear, algorithm, state, residual, lower, upper, tolerance, maxiters = solver
    @unpack operator, scale, physical = equations!
    @unpack model, grid, allocations = operator

    nodes = length(ratio)
    guess = reshape(state, nodes, 4)
    view(guess, :, 1:3) .= current ./ transpose(scale)
    copyto!(view(guess, :, 4), ratio)
    parameters = (next, rate, aᶜ, m, velocity)
    problem = SciMLBase.NonlinearProblem(nonlinear, state, parameters; lb=lower, ub=upper)
    solution = NonlinearSolve.solve(problem, algorithm; abstol=tolerance, reltol=0., maxiters, show_trace=Val(solver.verbose >= 4))

    equations!(residual, solution.u, parameters)
    copyto!(current, view(physical, :, 1:3))
    copyto!(ratio, view(physical, :, 4))
    equations = reshape(residual, nodes, 4)
    gap = SA.SVector(ntuple(j -> maximum(abs, view(equations, :, j)), 3))
    diagnostics = carbondiagnostics(model, grid, allocations, current, ratio, scale, gap, solution.stats.nsteps, tolerance)
    if !carboncoupledconverged(model.government, solution.retcode, residual, diagnostics, tolerance)
        error("Coupled carbon equilibrium failed at κτ=$(model.government.κτ), rate=$(rate), valuation residual=$(maximum(gap)), policy residual=$(diagnostics.policygap), gain=$(diagnostics.gain), retcode=$(solution.retcode).")
    end
    diagnostics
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

    κ₀ = 0.1 * model.signal.ϵ^2
    C = (model.signal.ϵ / model.signal.σ)^2
    costs = typeof(κ₀)[]
    pathverbose = verbose >= 2 ? verbose : 0
    for k in 0:9
        κτ = κ₀ / 4^k
        push!(costs, κτ)
        # A small value error is amplified when the regular levy depends on uℓ/κτ.
        accuracy = clamp(κτ * sqrt(tolerance) / (C * previous.scale[3]), 64eps(one(κτ)), tolerance)
        regular = solvecarbonpath(carboncoupledsolver, implementationcost(model, κτ), announcement, grid, t, nodes, weights, costs, previous; tolerance=accuracy, verbose=pathverbose, kwargs...)
        change = carbonpolicychange(previous, regular)
        previous = regular
        if verbose >= 2
            @info "Implementation-cost continuation" κτ change interior=sum(regular.interior)
        end
        if k > 0 && change <= sqrt(tolerance)
            break
        end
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
