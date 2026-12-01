"Physical columns are q, vᵈ, vᶜ, uⁿᶜ and the conjectured levy ratio τⁿᶜ/τᶜ."
function stationaryvalues(state, parameters::NonCommittedStationaryParameters)
    reshape(state, :, 5) .* transpose(parameters.scale)
end

function stationaryallocations(values, parameters::NonCommittedStationaryParameters)
    model, grid = parameters.model, parameters.grid
    map(CartesianIndices(parameters.singular)) do index
        i, j = Tuple(index)
        k = i + (j - 1) * length(grid.φ)
        noncommittedtaxallocation(model, grid.φ[i], grid.xᶜ[j], values[k, 2], values[k, 3], values[k, 1], parameters.aᶜ, values[k, 5])
    end
end

"Four scaled valuation equations and one regular policy equation per node; κτ=0 retains pooling/singular closure."
function stationaryresidual!(residual, state, parameters::NonCommittedStationaryParameters)
    model, grid, scale = parameters.model, parameters.grid, parameters.scale
    r = model.household.r
    beliefs, capacities = size(parameters.singular)
    values = stationaryvalues(state, parameters)
    allocations = stationaryallocations(values, parameters)
    public = noncommittedgenerator(model, grid, allocations)
    government = noncommittedgenerator(model, grid, allocations; measure=:noncommitted)
    equations = reshape(residual, :, 5)
    flows = hcat(map(a -> a.allocation.pᶜ, vec(allocations)), map(a -> a.allocation.profit, vec(allocations)), map(a -> model.clean.ξ * a.allocation.investment^2 / 2, vec(allocations)))
    represented = values[:, 1:3]
    represented[:, 3] .-= repeat(grid.xᶜ; inner=beliefs) .* values[:, 1]
    equations[:, 1:3] .= (flows + public * represented - r * represented) ./ transpose(r .* scale[1:3])
    equations[:, 4] .= (map(a -> governmentpayoff(a.allocation.welfare, a.τⁿᶜ, model.government), vec(allocations)) + government * values[:, 4] - r * values[:, 4]) ./ (r * scale[4])
    Δφ = grid.φ[2] - grid.φ[1]
    for j in 1:capacities, i in 1:beliefs
        k = i + (j - 1) * beliefs
        equations[k, 5] = if model.government.κτ > 0
            if i == 1 || i == beliefs || iszero(allocations[i, j].τᶜ)
                values[k, 5]
            else
                derivative = (values[k + 1, 4] - values[k - 1, 4]) / (2Δφ)
                target = noncommittedlevy(grid.φ[i], allocations[i, j].τᶜ, derivative, model.government, model.signal)
                values[k, 5] - target / allocations[i, j].τᶜ
            end
        elseif i == 1
            # Continuous policy trace from the first interior cell, replacing the old zero-policy selection.
            values[k, 5] - values[k + 1, 5]
        elseif i == beliefs
            # The NC action is unidentified at φ=1; this convention leaves allocations unchanged.
            values[k, 5] - one(eltype(values))
        elseif parameters.singular[i, j]
            (values[k, 4] - values[k - 1, 4]) / (Δφ * scale[4])
        else
            values[k, 5] - one(eltype(values))
        end
    end
    nothing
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
    beliefs, capacities = size(parameters.singular)
    nodes = beliefs * capacities
    # The four nodes in any stencil have distinct (i+2j) mod 4; five fields require 20 colours.
    colours = vec([variable + 5mod(i + 2j, 4) for i in 1:beliefs, j in 1:capacities, variable in 1:5])
    direction = ones(eltype(state), length(state))
    direction[4nodes+1:5nodes] .= ifelse.(view(state, 4nodes+1:5nodes) .> one(eltype(state)) / 2, -one(eltype(state)), one(eltype(state)))
    trial = similar(state)
    shifted! = (residual, offset) -> begin
        trial .= state .+ direction .* offset
        stationaryresidual!(residual, trial, parameters)
    end
    FiniteDiff.finite_difference_jacobian!(jacobian, shifted!, zero(state); colorvec=colours, sparsity=jacobian)
    for column in axes(jacobian, 2), index in SparseArrays.nzrange(jacobian, column)
        SparseArrays.nonzeros(jacobian)[index] *= direction[column]
    end
    nothing
end

"Solve the stationary regular policy FOC; a supplied singular mask applies only when κτ=0."
function solvestationarynoncommitted(model::AbstractModel, aᶜ; grid=NonCommittedGrid(), singular=falses(length(grid.φ), length(grid.xᶜ)), initial=0.95, guess=nothing, tolerance=1e-7, maxiters=100, verbose=true, check=true, warmstartiters=200, policyrelaxation=0.1)
    dimensions = (length(grid.φ), length(grid.xᶜ))
    if !(0 <= aᶜ <= model.dirty.η * model.dirty.kᵈ && tolerance > 0 && maxiters > 0 && warmstartiters >= 0 && 0 < policyrelaxation <= 1)
        throw(ArgumentError("Require admissible committed issuance, positive tolerance and positive iterations."))
    end
    if size(singular) != dimensions || any(singular[1, :]) || any(singular[end, :])
        throw(ArgumentError("The candidate singular mask must match the grid and exclude absorbing belief endpoints."))
    end
    ratio = initial isa Real ? fill(float(initial), dimensions) : copy(initial)
    if size(ratio) != dimensions || !all(x -> 0 <= x <= 1, ratio)
        throw(ArgumentError("Initial levy ratios must match the grid and lie in [0,1]."))
    end
    if iszero(model.government.κτ)
        ratio[.!singular] .= one(eltype(ratio))
        ratio[1, :] .= ratio[2, :]
    else
        ratio[1, :] .= zero(eltype(ratio))
        ratio[end, :] .= zero(eltype(ratio))
    end
    if isnothing(guess)
        issuance = iszero(model.government.κτ) ? aᶜ : model.dirty.η * model.dirty.kᵈ
        guess = evaluatenoncommitted(model, aᶜ, fill(issuance, dimensions); grid, tolerance=min(tolerance, 1e-8), verbose=false)
    end
    if size(guess.q) != dimensions
        throw(ArgumentError("The valuation guess must match the current grid."))
    end
    if model.government.κτ > 0
        Δφ = grid.φ[2] - grid.φ[1]
        for iteration in 1:warmstartiters
            guess = evaluatenoncommitted(model, aᶜ, ratio; grid, tolerance=min(tolerance, 1e-8), verbose=false, guess, levyratio=true)
            proposal = zero(ratio)
            for j in 1:dimensions[2], i in 2:dimensions[1]-1
                a = guess.allocations[i, j]
                derivative = (guess.u[i + 1, j] - guess.u[i - 1, j]) / (2Δφ)
                proposal[i, j] = iszero(a.τᶜ) ? zero(a.τᶜ) : noncommittedlevy(grid.φ[i], a.τᶜ, derivative, model.government, model.signal) / a.τᶜ
            end
            gap = maximum(abs, proposal - ratio)
            ratio .+= policyrelaxation .* (proposal .- ratio)
            if verbose && (iteration == 1 || iteration % 10 == 0)
                @info "Regular-policy warm start" iteration gap
            end
            gap <= tolerance && break
        end
    end
    values = hcat(vec(guess.q), vec(guess.vᵈ), vec(guess.vᶜ), vec(guess.u), vec(ratio))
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
    q, vᵈ, vᶜ, u, ratio = map(j -> reshape(copy(values[:, j]), dimensions), 1:5)
    gains = hiddenpolicygains(model, grid, allocations, u)
    gain = max.(gains[1], gains[2], gains[3], zero(eltype(u)))
    physicalresiduals = SA.SVector(ntuple(j -> residuals[j] * model.household.r * scale[j], 4))
    evaluation = NonCommittedEvaluation(grid, oftype(first(u), aᶜ), q, vᵈ, vᶜ, u, allocations, beliefderivative(u, grid), gain, physicalresiduals, solution.stats.nsteps)
    closure = reshape(copy(blocks[:, 5]), dimensions)
    upperinvestment = maximum(a -> a.allocation.investment, view(allocations, :, dimensions[2]))
    positivetaxes = all(a -> iszero(a.τᶜ) || a.τⁿᶜ > 0, view(allocations, 2:dimensions[1]-1, :))
    valid = SciMLBase.successful_retcode(solution) && maximum(residuals) <= tolerance && maximum(gain) <= tolerance && upperinvestment <= tolerance && (model.government.κτ > 0 || positivetaxes)
    regions = iszero(model.government.κτ) ? replace(policyregions(evaluation; tolerance=sqrt(tolerance)), :interior => :singular) : policyregions(evaluation; tolerance=sqrt(tolerance))
    result = NonCommittedStationarySolution(parameters, evaluation, ratio, closure, residuals, regions, solution, valid)
    if verbose
        @info "Stationary government equilibrium" retcode=solution.retcode residuals gain=maximum(gain) upperinvestment admissiblepolicy=(model.government.κτ > 0 || positivetaxes)
    end
    if check && !valid
        error("Stationary candidate failed: retcode=$(solution.retcode), scaled residuals=$(residuals), hidden gain=$(maximum(gain)), upper investment=$(upperinvestment), positive levies=$(positivetaxes).")
    end
    result
end
