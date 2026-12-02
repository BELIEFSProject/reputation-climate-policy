"Physical columns are q, vᵈ, vᶜ, uⁿᶜ and the conjectured levy ratio τⁿᶜ/τᶜ."
function stationaryvalues(state, parameters::NonCommittedStationaryParameters)
    reshape(state, :, 5) .* transpose(parameters.scale)
end

function stationaryallocations(values, parameters::NonCommittedStationaryParameters)
    model, grid = parameters.model, parameters.grid
    map(CartesianIndices(parameters.singular)) do index
        i, j = Tuple(index)
        k = i + (j - 1) * size(grid)[1]
        noncommittedtaxallocation(model, allocationbelief(grid, i), grid.xᶜ[j], values[k, 2], values[k, 3], values[k, 1], parameters.aᶜ, values[k, 5])
    end
end

@inline function stationaryvalue(state, k, xᶜ, scale, nodes)
    q = state[k] * scale[1]
    SA.SVector(q, state[k + nodes] * scale[2], state[k + 2nodes] * scale[3] - q * xᶜ, state[k + 3nodes] * scale[4])
end

"Apply the local valuation stencil directly, without assembling generators or intermediate grids."
function stationaryresidual!(residual, state, parameters::NonCommittedStationaryParameters)
    model, grid, scale = parameters.model, parameters.grid, parameters.scale
    beliefs, capacities = size(grid)
    nodes = beliefs * capacities
    r = model.household.r
    coordinates = beliefnodes(grid)
    step, Δx = coordinates[2] - coordinates[1], grid.xᶜ[2] - grid.xᶜ[1]
    @inbounds for j in 1:capacities, i in 1:beliefs
        k = i + (j - 1) * beliefs
        current = stationaryvalue(state, k, grid.xᶜ[j], scale, nodes)
        left = i > 1 ? stationaryvalue(state, k - 1, grid.xᶜ[j], scale, nodes) : current
        right = i < beliefs ? stationaryvalue(state, k + 1, grid.xᶜ[j], scale, nodes) : current
        higher = j < capacities ? stationaryvalue(state, k + beliefs, grid.xᶜ[j + 1], scale, nodes) : current
        a = noncommittedtaxallocation(model, allocationbelief(grid, i), grid.xᶜ[j], current[2], state[k + 2nodes] * scale[3], current[1], parameters.aᶜ, state[k + 4nodes] * scale[5])
        investment = j < capacities ? a.allocation.investment / Δx : zero(a.allocation.investment)
        leftweight, rightweight = beliefstencil(grid, model.government, Val(:public), a, step, model.signal, i)
        transport = leftweight * (left - current) + rightweight * (right - current) + investment * (higher - current)
        flows = SA.SVector(a.allocation.pᶜ, a.allocation.profit, model.clean.ξ * a.allocation.investment^2 / 2)
        for field in 1:3
            residual[k + (field - 1) * nodes] = (flows[field] + transport[field] - r * current[field]) / (r * scale[field])
        end
        leftweight, rightweight = beliefstencil(grid, model.government, Val(:noncommitted), a, step, model.signal, i)
        government = leftweight * (left[4] - current[4]) + rightweight * (right[4] - current[4]) + investment * (higher[4] - current[4])
        residual[k + 3nodes] = (governmentpayoff(a.allocation.welfare, a.τⁿᶜ, model.government) + government - r * current[4]) / (r * scale[4])
        residual[k + 4nodes] = stationarypolicy(model.government, state, a, parameters, i, j)
    end
    nothing
end

@inline function stationarypolicy(government::Government, state, a, parameters, i, j)
    model, grid, scale = parameters.model, parameters.grid, parameters.scale
    beliefs, capacities = size(grid)
    nodes = beliefs * capacities
    k = i + (j - 1) * beliefs
    ratio = state[k + 4nodes] * scale[5]
    if i == 1 || i == beliefs || iszero(a.τᶜ)
        return ratio
    end
    coordinates = beliefnodes(grid)
    derivative = (state[k + 1 + 3nodes] * scale[4] - state[k + 3nodes] * scale[4]) / (coordinates[2] - coordinates[1])
    ratio - noncommittedlevy(grid, i, a.τᶜ, derivative, government, model.signal) / a.τᶜ
end

@inline function stationarypolicy(::CostlessGovernment, state, a, parameters, i, j)
    grid, scale = parameters.grid, parameters.scale
    beliefs, capacities = size(grid)
    nodes = beliefs * capacities
    k = i + (j - 1) * beliefs
    ratio = state[k + 4nodes] * scale[5]
    if i == 1
        return ratio - state[k + 1 + 4nodes] * scale[5]
    elseif i == beliefs
        return ratio - one(ratio)
    elseif parameters.singular[i, j]
        return (state[k + 3nodes] * scale[4] - state[k - 1 + 3nodes] * scale[4]) / ((grid.φ[2] - grid.φ[1]) * scale[4])
    end
    ratio - one(ratio)
end

"The valuation stencil couples each node to belief neighbours and the next clean-capacity node."
function stationaryjacobianprototype(parameters::NonCommittedStationaryParameters)
    beliefs, capacities = size(parameters.singular)
    nodes = beliefs * capacities
    rows, columns = Int[], Int[]
    for j in 1:capacities, i in 1:beliefs
        k = i + (j - 1) * beliefs
        neighbours = (k, i > 1 ? k - 1 : k, i < beliefs ? k + 1 : k, j < capacities ? k + beliefs : k)
        for equation in 1:5, variable in 1:5, neighbour in neighbours
            push!(rows, k + (equation - 1) * nodes)
            push!(columns, neighbour + (variable - 1) * nodes)
        end
    end
    SparseArrays.sparse(rows, columns, ones(eltype(parameters.scale), length(rows)), 5nodes, 5nodes)
end

"Coloured finite differences with perturbations directed into the policy bounds."
function stationaryjacobian!(jacobian, state, parameters::NonCommittedStationaryParameters)
    noncommittedjacobian!(stationaryresidual!, jacobian, state, parameters, parameters)
end

function noncommittedjacobian!(equations!::F, jacobian, state, parameters, stationary::NonCommittedStationaryParameters) where F
    beliefs, capacities = size(stationary.grid)
    nodes = beliefs * capacities
    # The four nodes in any stencil have distinct (i+2j) mod 4; five fields require 20 colours.
    colours = vec([variable + 5mod(i + 2j, 4) for i in 1:beliefs, j in 1:capacities, variable in 1:5])
    direction = ones(eltype(state), length(state))
    direction[4nodes+1:5nodes] .= ifelse.(view(state, 4nodes+1:5nodes) .> one(eltype(state)) / 2, -one(eltype(state)), one(eltype(state)))
    trial = similar(state)
    shifted! = (residual, offset) -> begin
        trial .= state .+ direction .* offset
        equations!(residual, trial, parameters)
    end
    FiniteDiff.finite_difference_jacobian!(jacobian, shifted!, zero(state); colorvec=colours, sparsity=jacobian)
    for column in axes(jacobian, 2), index in SparseArrays.nzrange(jacobian, column)
        SparseArrays.nonzeros(jacobian)[index] *= direction[column]
    end
    nothing
end

stationaryratio(initialtaxratio::Real, grid) = fill(float(initialtaxratio), size(grid))
stationaryratio(initialtaxratio::AbstractMatrix, _) = copy(initialtaxratio)

"Implicit valuation step; next is fixed and the caller specifies calendar time or artificial time."
function noncommittedresidual!(residual, state, parameters::NonCommittedTimeParameters)
    stationary = parameters.parameters
    stationaryresidual!(residual, state, stationary)
    model, grid, scale = stationary.model, stationary.grid, stationary.scale
    beliefs, capacities = size(grid)
    nodes = beliefs * capacities
    weight = inv(model.household.r * parameters.Δt)
    @inbounds for k in 1:nodes
        for field in (1, 2, 4)
            index = k + (field - 1) * nodes
            residual[index] += weight * (parameters.next[index] - state[index])
        end
        j = (k - 1) ÷ beliefs + 1
        # The time derivative uses the same installation-option representation vᶜ-qxᶜ as the spatial generator.
        residual[k + 2nodes] += weight * (parameters.next[k + 2nodes] - state[k + 2nodes] - grid.xᶜ[j] * scale[1] / scale[3] * (parameters.next[k] - state[k]))
    end
    nothing
end

noncommittedjacobian!(jacobian, state, parameters::NonCommittedTimeParameters) = noncommittedjacobian!(noncommittedresidual!, jacobian, state, parameters, parameters.parameters)

function solvestationarynoncommitted(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initialtaxratio; kwargs...)
    solvestationarynoncommitted(model.government, model, aᶜ, grid, initialtaxratio; kwargs...)
end
function solvestationarynoncommitted(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initialtaxratio, guess::NonCommittedEvaluation; kwargs...)
    solvestationarynoncommitted(model.government, model, aᶜ, grid, initialtaxratio, guess; kwargs...)
end
function solvestationarynoncommitted(model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, guess::NonCommittedStationarySolution; kwargs...)
    solvestationarynoncommitted(model, aᶜ, grid, guess.ratio, guess.evaluation; kwargs...)
end

function solvestationarynoncommitted(government::CostlessGovernment, model::AbstractModel, aᶜ, grid::NonCommittedGrid, initialtaxratio; tolerance=1e-7, kwargs...)
    guess = evaluatenoncommitted(model, aᶜ, fill(aᶜ, size(grid)), grid; tolerance=min(tolerance, 1e-8), verbose=false)
    solvestationarynoncommitted(government, model, aᶜ, grid, initialtaxratio, guess; tolerance, kwargs...)
end

function solvestationarynoncommitted(government::Government, model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initialtaxratio; tolerance=1e-7, kwargs...)
    guess = solvefulldeparture(model, aᶜ, grid; tolerance=min(tolerance, 1e-8), verbose=false)
    solvestationarynoncommitted(government, model, aᶜ, grid, initialtaxratio, guess; tolerance, kwargs...)
end

"Stationary pooling/singular equations for a government without implementation costs."
function solvestationarynoncommitted(::CostlessGovernment, model::AbstractModel, aᶜ, grid::NonCommittedGrid, initialtaxratio, guess::NonCommittedEvaluation; singular=falses(size(grid)), kwargs...)
    ratio = stationaryratio(initialtaxratio, grid)
    ratio[.!singular] .= one(eltype(ratio))
    ratio[1, :] .= ratio[2, :]
    solvestationarynoncommitted(model, aᶜ, grid, singular, ratio, guess; kwargs...)
end

"Stationary regular policy FOC with a damped policy-evaluation warm start."
function solvestationarynoncommitted(government::Government, model::AbstractModel, aᶜ, grid::AbstractNonCommittedGrid, initialtaxratio, guess::NonCommittedEvaluation; tolerance=1e-7, verbose=true, warmstartiters=200, policyrelaxation=0.1, kwargs...)
    ratio = stationaryratio(initialtaxratio, grid)
    ratio[1, :] .= zero(eltype(ratio))
    ratio[end, :] .= zero(eltype(ratio))
    coordinates = beliefnodes(grid)
    step = coordinates[2] - coordinates[1]
    for iteration in 1:warmstartiters
        guess = evaluatenoncommitted(noncommittedtaxallocation, model, aᶜ, ratio, grid, guess; tolerance=min(tolerance, 1e-8), verbose=false)
        proposal = zero(ratio)
        for j in axes(ratio, 2), i in 2:size(ratio, 1)-1
            a = guess.allocations[i, j]
            derivative = (guess.u[i + 1, j] - guess.u[i, j]) / step
            proposal[i, j] = iszero(a.τᶜ) ? zero(a.τᶜ) : noncommittedlevy(grid, i, a.τᶜ, derivative, government, model.signal) / a.τᶜ
        end
        gap = maximum(abs, proposal - ratio)
        ratio .+= policyrelaxation .* (proposal .- ratio)
        if verbose && (iteration == 1 || iteration % 10 == 0)
            @info "Regular-policy warm start" iteration gap
        end
        gap <= tolerance && break
    end
    solvestationarynoncommitted(model, aᶜ, grid, falses(size(grid)), ratio, guess; tolerance, verbose, kwargs...)
end

stationaryadmissible(::Government, _) = true
stationaryadmissible(::CostlessGovernment, allocations) = all(a -> iszero(a.τᶜ) || a.τⁿᶜ > 0, view(allocations, 2:size(allocations, 1)-1, :))
stationaryregions(::Government, evaluation; tolerance) = policyregions(evaluation; tolerance)
stationaryregions(::CostlessGovernment, evaluation; tolerance) = replace(policyregions(evaluation; tolerance), :interior => :singular)

"Warm the coupled logit equations in artificial time before imposing exact stationarity."
function solvestationarynoncommitted(government::Government, model::AbstractModel, aᶜ, grid::LogitGrid, initialtaxratio, guess::NonCommittedEvaluation; tolerance=1e-7, verbose=true, warmstartiters=100, warmstartstep=5., maxiters=100, kwargs...)
    ratio = stationaryratio(initialtaxratio, grid)
    ratio[1, :] .= zero(eltype(ratio))
    ratio[end, :] .= zero(eltype(ratio))
    guess = evaluatenoncommitted(noncommittedtaxallocation, model, aᶜ, ratio, grid, guess; tolerance=min(tolerance, 1e-8), verbose=false)
    values = hcat(vec(guess.q), vec(guess.vᵈ), vec(guess.vᶜ), vec(guess.u), vec(ratio))
    scale = SA.SVector(ntuple(j -> max(maximum(abs, view(values, :, j)), one(eltype(values))), 5))
    stationary = NonCommittedStationaryParameters(model, grid, aᶜ, falses(size(grid)), scale)
    state = vec(values ./ transpose(scale))
    next, residual = similar(state), similar(state)
    nodes = prod(size(grid))
    lower, upper = fill(-oftype(first(state), Inf), length(state)), fill(oftype(first(state), Inf), length(state))
    lower[1:3nodes] .= zero(eltype(state))
    lower[4nodes+1:5nodes] .= zero(eltype(state))
    upper[4nodes+1:5nodes] .= inv(scale[5])
    equations = SciMLBase.NonlinearFunction{true}(noncommittedresidual!; jac=noncommittedjacobian!, jac_prototype=stationaryjacobianprototype(stationary))
    algorithm = NonlinearSolve.BoundedTrustRegion(; autodiff=ADTypes.AutoFiniteDiff(), concrete_jac=true)
    step = warmstartstep / 32
    for iteration in 1:warmstartiters
        copyto!(next, state)
        # Reject failed implicit steps in artificial time, preserving the previous valuations.
        parameters = NonCommittedTimeParameters(stationary, next, step)
        problem = SciMLBase.NonlinearProblem(equations, state, parameters; lb=lower, ub=upper)
        solution = NonlinearSolve.solve(problem, algorithm; abstol=tolerance, reltol=zero(tolerance), maxiters)
        for attempt in 1:8
            SciMLBase.successful_retcode(solution) && break
            step /= 2
            copyto!(state, next)
            parameters = NonCommittedTimeParameters(stationary, next, step)
            problem = SciMLBase.NonlinearProblem(equations, state, parameters; lb=lower, ub=upper)
            solution = NonlinearSolve.solve(problem, algorithm; abstol=tolerance, reltol=zero(tolerance), maxiters)
        end
        if !SciMLBase.successful_retcode(solution)
            error("Logit stationary warm start failed at artificial-time step $(iteration): retcode=$(solution.retcode), residual=$(maximum(abs, solution.resid)).")
        end
        copyto!(state, solution.u)
        stationaryresidual!(residual, state, stationary)
        gap = maximum(abs, residual)
        if verbose && (iteration == 1 || iteration % 10 == 0)
            @info "Coupled logit warm start" iteration step residual=gap
        end
        gap <= sqrt(tolerance) && break
        step = min(2step, warmstartstep)
    end
    solvestationarynoncommitted(model, aᶜ, grid, stationary.singular, stationaryvalues(state, stationary); tolerance, maxiters, verbose, kwargs...)
end

"Shared scaled nonlinear solve after government-specific initialisation."
function solvestationarynoncommitted(model::AbstractModel, aᶜ, grid, singular, ratio, guess; tolerance=1e-7, maxiters=100, verbose=true, check=true)
    values = hcat(vec(guess.q), vec(guess.vᵈ), vec(guess.vᶜ), vec(guess.u), vec(ratio))
    solvestationarynoncommitted(model, aᶜ, grid, singular, values; tolerance, maxiters, verbose, check)
end

function solvestationarynoncommitted(model::AbstractModel, aᶜ, grid, singular, values::AbstractMatrix; tolerance=1e-7, maxiters=100, verbose=true, check=true)
    dimensions = size(grid)
    scale = SA.SVector(ntuple(j -> max(maximum(abs, view(values, :, j)), one(eltype(values))), 5))
    parameters = NonCommittedStationaryParameters(model, grid, aᶜ, BitMatrix(singular), scale)
    initialstate = vec(values ./ transpose(scale))
    lower = fill(-oftype(first(scale), Inf), size(values))
    upper = fill(oftype(first(scale), Inf), size(values))
    lower[:, 1:3] .= zero(eltype(lower))
    lower[:, 5] .= zero(eltype(lower))
    upper[:, 5] .= one(eltype(upper))
    equations = SciMLBase.NonlinearFunction{true}(stationaryresidual!; jac=stationaryjacobian!, jac_prototype=stationaryjacobianprototype(parameters))
    problem = SciMLBase.NonlinearProblem(equations, initialstate, parameters; lb=vec(lower), ub=vec(upper))
    # Native bounds retain exact pooling and never require clipping an invalid trial policy.
    algorithm = NonlinearSolve.BoundedTrustRegion(; autodiff=ADTypes.AutoFiniteDiff(), concrete_jac=true)
    solution = NonlinearSolve.solve(problem, algorithm; abstol=tolerance, reltol=zero(tolerance), maxiters, show_trace=Val(verbose))
    residual = similar(solution.u)
    stationaryresidual!(residual, solution.u, parameters)
    blocks = reshape(residual, :, 5)
    residuals = SA.SVector(ntuple(j -> maximum(abs, view(blocks, :, j)), 5))
    values = stationaryvalues(solution.u, parameters)
    allocations = stationaryallocations(values, parameters)
    q, vᵈ, vᶜ, u, ratio = map(j -> reshape(values[:, j], dimensions), 1:5)
    gains = hiddenpolicygains(model, grid, allocations, u)
    gain = max.(gains[1], gains[2], gains[3], zero(eltype(u)))
    physicalresiduals = SA.SVector(ntuple(j -> residuals[j] * model.household.r * scale[j], 4))
    evaluation = NonCommittedEvaluation(grid, oftype(first(u), aᶜ), q, vᵈ, vᶜ, u, allocations, beliefderivative(model.government, u, grid), gain, physicalresiduals, solution.stats.nsteps)
    closure = reshape(copy(blocks[:, 5]), dimensions)
    upperinvestment = maximum(a -> a.allocation.investment, view(allocations, :, dimensions[2]))
    admissiblepolicy = stationaryadmissible(model.government, allocations)
    valid = SciMLBase.successful_retcode(solution) && maximum(residuals) <= tolerance && maximum(gain) <= tolerance && upperinvestment <= tolerance && admissiblepolicy
    regions = stationaryregions(model.government, evaluation; tolerance=sqrt(tolerance))
    result = NonCommittedStationarySolution(parameters, evaluation, ratio, closure, residuals, regions, solution, valid)
    if verbose
        @info "Stationary government equilibrium" retcode=solution.retcode residuals gain=maximum(gain) upperinvestment admissiblepolicy
    end
    if check && !valid
        error("Stationary candidate failed: retcode=$(solution.retcode), scaled residuals=$(residuals), hidden gain=$(maximum(gain)), upper investment=$(upperinvestment), admissible policy=$(admissiblepolicy).")
    end
    result
end
