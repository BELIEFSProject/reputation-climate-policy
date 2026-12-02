"Implicit Euler in time to go: the calendar-time derivative is (next-current)/Δt."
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
        # The private generator values the installation option vᶜ-qxᶜ, so its time derivative must use the same representation.
        residual[k + 2nodes] += weight * (parameters.next[k + 2nodes] - state[k + 2nodes] - grid.xᶜ[j] * scale[1] / scale[3] * (parameters.next[k] - state[k]))
    end
    nothing
end

noncommittedjacobian!(jacobian, state, parameters::NonCommittedTimeParameters) = noncommittedjacobian!(noncommittedresidual!, jacobian, state, parameters, parameters.parameters)

"Solve the non-committed equilibrium for aᶜ(t), with the stationary continuation imposed at last(t)."
function solvenoncommitted(model::AbstractModel, aᶜ::F, grid::NonCommittedGrid, t::AbstractVector, terminal::NonCommittedStationarySolution; kwargs...) where F
    solvenoncommitted(model.government, model, aᶜ, grid, t, terminal; kwargs...)
end

function solvenoncommitted(government::Government, model::AbstractModel, aᶜ::F, grid::NonCommittedGrid, t::AbstractVector, terminal::NonCommittedStationarySolution; tolerance=1e-7, maxiters=100, verbose=true) where F
    terminal.converged || error("The non-committed terminal continuation has not converged.")
    beliefs, capacities = size(grid)
    nodes, dates = beliefs * capacities, length(t)
    scale = terminal.parameters.scale
    T = eltype(scale)
    values = Array{T}(undef, nodes, 5, dates)
    values[:, :, end] .= stationaryvalues(terminal.solution.u, terminal.parameters)
    announcements = Vector{T}(undef, dates)
    announcements[end] = terminal.parameters.aᶜ
    residuals = Matrix{T}(undef, 5, dates)
    residuals[:, end] .= terminal.residuals
    gain, upperinvestment = Vector{T}(undef, dates), Vector{T}(undef, dates)
    gain[end] = maximum(terminal.evaluation.gain)
    upperinvestment[end] = maximum(a -> a.allocation.investment, view(terminal.evaluation.allocations, :, capacities))
    iterations = zeros(Int, dates)
    retcodes = fill(terminal.solution.retcode, dates)
    state = copy(terminal.solution.u)
    next, residual = similar(state), similar(state)
    lower, upper = fill(-T(Inf), length(state)), fill(T(Inf), length(state))
    lower[1:3nodes] .= zero(T)
    lower[4nodes+1:5nodes] .= zero(T)
    upper[4nodes+1:5nodes] .= inv(scale[5])
    equations = SciMLBase.NonlinearFunction{true}(noncommittedresidual!; jac=noncommittedjacobian!, jac_prototype=stationaryjacobianprototype(terminal.parameters))
    algorithm = NonlinearSolve.BoundedTrustRegion(; autodiff=ADTypes.AutoFiniteDiff(), concrete_jac=true)
    allocations = similar(terminal.evaluation.allocations)
    # Beliefs are absorbing at 0 and 1. Capacity moves upwards, with zero investment required at its upper boundary.
    for k in (dates - 1):-1:1
        announcements[k] = aᶜ(t[k])
        stationary = NonCommittedStationaryParameters(model, grid, announcements[k], terminal.parameters.singular, scale)
        copyto!(next, state)
        parameters = NonCommittedTimeParameters(stationary, next, t[k + 1] - t[k])
        problem = SciMLBase.NonlinearProblem(equations, state, parameters; lb=lower, ub=upper)
        solution = NonlinearSolve.solve(problem, algorithm; abstol=tolerance, reltol=zero(tolerance), maxiters, show_trace=Val(false))
        noncommittedresidual!(residual, solution.u, parameters)
        blocks = reshape(residual, nodes, 5)
        for field in 1:5
            residuals[field, k] = maximum(abs, view(blocks, :, field))
        end
        view(values, :, :, k) .= reshape(solution.u, nodes, 5) .* transpose(scale)
        physical = view(values, :, :, k)
        noncommittedallocations!(allocations, noncommittedtaxallocation, model, grid, physical, announcements[k], reshape(view(physical, :, 5), size(grid)))
        u = reshape(view(physical, :, 4), size(grid))
        gains = hiddenpolicygains(model, grid, allocations, u)
        gain[k] = max(maximum(gains[1]), maximum(gains[2]), maximum(gains[3]), zero(T))
        upperinvestment[k] = maximum(a -> a.allocation.investment, view(allocations, :, capacities))
        retcodes[k], iterations[k] = solution.retcode, solution.stats.nsteps
        if verbose && (k == dates - 1 || k == 1 || k % 10 == 0)
            @info "Non-committed backward equilibrium" t=t[k] iterations=iterations[k] residual=maximum(view(residuals, :, k)) gain=gain[k]
        end
        if !(SciMLBase.successful_retcode(solution) && maximum(view(residuals, :, k)) <= tolerance && gain[k] <= tolerance && upperinvestment[k] <= tolerance)
            error("Non-committed equilibrium failed at t=$(t[k]): retcode=$(solution.retcode), residuals=$(residuals[:, k]), hidden gain=$(gain[k]), upper investment=$(upperinvestment[k]).")
        end
        copyto!(state, solution.u)
    end
    NonCommittedTransition(model, grid, t, announcements, values, scale, residuals, gain, upperinvestment, iterations, retcodes, terminal)
end

"Recover allocations and physical implicit-step residuals at a stored calendar date."
function noncommittedevaluation(solution::NonCommittedTransition, k::Integer)
    model, grid = solution.model, solution.grid
    values = view(solution.values, :, :, k)
    ratio = reshape(view(values, :, 5), size(grid))
    allocations = noncommittedallocations(noncommittedtaxallocation, model, grid, values, solution.aᶜ[k], ratio)
    q, vᵈ, vᶜ, u = map(j -> reshape(values[:, j], size(grid)), 1:4)
    gains = hiddenpolicygains(model, grid, allocations, u)
    gain = max.(gains[1], gains[2], gains[3], zero(eltype(u)))
    residuals = SA.SVector(ntuple(j -> solution.residuals[j, k] * model.household.r * solution.scale[j], 4))
    NonCommittedEvaluation(grid, solution.aᶜ[k], q, vᵈ, vᶜ, u, allocations, beliefderivative(model.government, u, grid), gain, residuals, solution.iterations[k])
end
