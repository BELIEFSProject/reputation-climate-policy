"Normalised solver time s=t/horizon and physical state scales."
struct ScaledCommittedParameters{P, T, S}
    parameters::P
    horizon::T
    scale::S
end

struct CommittedSolveFailure{S, T} <: Exception
    solution::S
    scale::T
end

struct CommittedHorizon{T}
    horizon::T
    residual::T
    change::T
    drift::T
    nodes::Int
    iterations::Int
end

struct CommittedHorizonFailure{S, T, H} <: Exception
    solution::S
    scale::T
    history::H
end

Base.showerror(io::IO, failure::CommittedHorizonFailure) = print(io, "Committed horizon did not converge by ", last(failure.history).horizon, " years: path change=", last(failure.history).change, ", tail drift=", last(failure.history).drift, ". The candidate and continuation history are retained in the exception.")

Base.showerror(io::IO, failure::CommittedSolveFailure) = print(io, "Committed BVP failed: ", failure.solution.retcode, ", residual=", maximum(abs, failure.solution.resid), ". The candidate is available in exception.solution and exception.scale.")

function dynamics(u::SA.StaticVector, parameters::ScaledCommittedParameters, s)
    parameters.horizon .* dynamics(u .* parameters.scale, parameters.parameters, parameters.horizon * s) ./ parameters.scale
end

function dynamics!(du, u, parameters::CommittedParameters, t)
    copyto!(du, dynamics(SA.SVector{8}(u), parameters, t))
    nothing
end

function dynamics!(du, u, parameters::ScaledCommittedParameters, t)
    copyto!(du, dynamics(SA.SVector{length(parameters.scale)}(u), parameters, t))
    nothing
end

function initialboundary(u::SA.StaticVector{8}, parameters::ScaledCommittedParameters)
    scale = parameters.scale
    initialboundary(u .* scale, parameters.parameters) ./ SA.SVector(scale[1], scale[6], scale[7], scale[8])
end

function initialboundary(u::SA.StaticVector{10}, parameters::ScaledCommittedParameters)
    scale = parameters.scale
    initialboundary(u .* scale, parameters.parameters) ./ SA.SVector(scale[1], scale[5], scale[7], scale[8], scale[9])
end

function terminalboundary(u::SA.StaticVector, parameters::ScaledCommittedParameters)
    terminalboundary(u .* parameters.scale, parameters.parameters, parameters.scale)
end

function initialboundary!(residual, u, parameters::CommittedParameters)
    copyto!(residual, initialboundary(SA.SVector{8}(u), parameters))
    nothing
end

function terminalboundary!(residual, u, parameters::CommittedParameters)
    copyto!(residual, terminalboundary(SA.SVector{8}(u), parameters))
    nothing
end

function initialboundary!(residual, u, parameters::ScaledCommittedParameters)
    copyto!(residual, initialboundary(SA.SVector{length(parameters.scale)}(u), parameters))
    nothing
end

function terminalboundary!(residual, u, parameters::ScaledCommittedParameters)
    copyto!(residual, terminalboundary(SA.SVector{length(parameters.scale)}(u), parameters))
    nothing
end

function committedscale(model::FlowModel, xᶜ₀, reference::CommittedAllocation)
    r, dirty, clean = model.household.r, model.dirty, model.clean
    xscale, qscale = max(xᶜ₀, dirty.kᵈ), clean.c
    vscale, vcscale = dirty.γᵈ * dirty.kᵈ^2 / (2r), qscale * xscale
    welfarescale = reference.y / r

    return SA.SVector(xscale, qscale, vscale, vcscale, welfarescale / xscale, welfarescale / qscale, welfarescale / vscale, welfarescale / vcscale)
end

committedoption(t, (r, ξ, increase, s, horizon)) = exp(-r * t) * ξ / 2 * (2 * increase / horizon)^2 * (1 - s - t / horizon)^2

"An explicit reference allocation supplies the initial path, including its terminal-value derivatives."
function committedguess(model::FlowModel, xᶜ₀, reference::CommittedAllocation, horizon)
    ratio = (1 - model.bank.κᶜ) * model.bank.θᶜ / ((1 - model.bank.κᵈ) * model.bank.θ)
    initial = first(committedpolicy(model, xᶜ₀, reference.vᵈ, model.clean.c * xᶜ₀, reference.q, 0., 0., 0.))
    q = initial.pᶜ / model.household.r
    if q < model.clean.c
        _, _, ∂g = committedtail(model, xᶜ₀, reference.vᵈ, q)
        return @closure s -> begin
            λvᵈ = s * ∂g[2]
            λvᶜ = ratio * λvᵈ
            SA.SVector(xᶜ₀, q, reference.vᵈ, q * xᶜ₀, ∂g[1] - q * λvᶜ, 0., λvᵈ, λvᶜ)
        end
    end

    _, _, ∂g = committedtail(model, reference.xᶜ, reference.vᵈ, reference.q)
    increase = reference.xᶜ - xᶜ₀
    return @closure s -> begin
        xᶜ = xᶜ₀ + increase * s * (2 - s)
        q = model.clean.c + 2 * model.clean.ξ * increase * (1 - s) / horizon
        integrand = Base.Fix2(committedoption, (model.household.r, model.clean.ξ, increase, s, horizon))
        option, _ = QuadGK.quadgk(integrand, 0., horizon * (1 - s); atol=1e-12)
        λvᵈ = s * ∂g[2]
        λvᶜ = ratio * λvᵈ
        return SA.SVector(xᶜ, q, reference.vᵈ, q * xᶜ + option, ∂g[1] - q * λvᶜ, s * ∂g[3] - xᶜ * λvᶜ, λvᵈ, λvᶜ)
    end
end

function scaledguess(p, s, (guess, scale))
    SA.MVector(guess(s) ./ scale)
end

function solvecommitted(model::FlowModel, xᶜ₀, reference::CommittedAllocation, horizon; kwargs...)
    guess = committedguess(model, xᶜ₀, reference, horizon)
    scale = committedscale(model, xᶜ₀, reference)
    solvecommitted(model, xᶜ₀, guess, scale, horizon; kwargs...)
end

"Committed BVP with irreversible investment and stationary terminal complementarity."
function solvecommitted(model::FlowModel, xᶜ₀, guess, scale::AbstractVector, horizon; nodes = 151, tolerance = 1e-8, maxiters = 80, verbose = true)
    solvecommitted(CommittedParameters(model, xᶜ₀), guess, scale, horizon; nodes, tolerance, maxiters, verbose)
end

function solvecommitted(physical::AbstractCommittedParameters, guess, scale::AbstractVector, horizon; nodes=151, tolerance=1e-8, maxiters=80, verbose=true)
    parameters = ScaledCommittedParameters(physical, horizon, scale)

    initialguess = Base.Fix{3}(scaledguess, (guess, scale))
    conditions = length(scale) ÷ 2
    equations = SciMLBase.BVPFunction{true}(dynamics!, (initialboundary!, terminalboundary!); bcresid_prototype=(zeros(eltype(scale), conditions), zeros(eltype(scale), conditions)), twopoint=Val(true))
    problem = SciMLBase.TwoPointBVProblem(equations, initialguess, (0., 1.), parameters; nlls=Val(false))

    # Differentiate at a scale larger than rounding noise in the scalar policy maximisation.
    jac_alg = BVD.BVPJacobianAlgorithm(ADTypes.AutoSparse(ADTypes.AutoFiniteDiff(; relstep=1e-5, absstep=1e-5)))
    nlsolve = NonlinearSolve.TrustRegion()
    # MIRK3 collocation avoids the right endpoint, where investment can switch off at q=c.
    alg = BVD.MIRK3(; jac_alg, nlsolve)

    if verbose
        @info "Solving the committed BVP" horizon nodes tolerance maxiters
    end

    nlsolve_kwargs = (; abstol=tolerance, reltol=tolerance, maxiters, show_trace=Val(verbose))
    dt = inv(nodes - 1)
    solution = BVD.solve(problem, alg; dt, adaptive=false, abstol=tolerance, reltol=tolerance, nlsolve_kwargs, verbose)

    BVD.BoundaryValueDiffEqMIRK.interp_setup!(solution.interp.cache)
    if !SciMLBase.successful_retcode(solution) || maximum(abs, solution.resid) > tolerance
        throw(CommittedSolveFailure(solution, scale))
    end

    solution, scale
end

"Warm start at the same calendar date; extend the previous terminal state beyond its horizon."
committedguess(s, data::Tuple) = committedguess(s, data, first(data).prob.p.parameters)

function committedguess(s, (solution, scale, horizon), ::CommittedParameters)
    previous = solution.prob.p.horizon
    u = SA.SVector{length(scale)}(solution(min(s * horizon / previous, 1.))) .* scale
    elapsed = s * horizon - previous
    elapsed <= 0. && return u
    committedextension(u, solution.prob.p.parameters, elapsed)
end

committedextension(u::SA.StaticVector{8}, ::CommittedParameters, _) = u

"Compare private valuations, capacity and issuance over the earlier half of the previous path."
function committedchange(previous, solution, scale)
    model = solution.prob.p.parameters.model
    variables = convergencevariables(solution.prob.p.parameters)
    horizon = solution.prob.p.horizon
    previoushorizon = previous.prob.p.horizon
    change = 0.
    for t in range(0., previoushorizon / 2, 21)
        left = SA.SVector{length(scale)}(previous(t / previoushorizon)) .* scale
        right = SA.SVector{length(scale)}(solution(t / horizon)) .* scale
        change = max(change, maximum(abs((right[j] - left[j]) / scale[j]) for j in variables))
        a = first(committedpolicy(model, left)).a
        b = first(committedpolicy(model, right)).a
        change = max(change, abs(b - a) / (model.dirty.η * model.dirty.kᵈ))
    end
    change
end

convergencevariables(::CommittedParameters) = 1:4
horizonconverged(::CommittedParameters, change, drift, tolerance) = max(change, drift) <= tolerance

"Private-state drifts over the final fifth, in units of their discounted state scales."
function committeddrift(solution, scale)
    parameters = solution.prob.p.parameters
    horizon = solution.prob.p.horizon
    drift = 0.
    for s in range(0.8, 1., 7)
        u = SA.SVector{length(scale)}(solution(s)) .* scale
        rhs = dynamics(u, parameters, s * horizon)
        drift = max(drift, maximum(abs(rhs[j] / (parameters.model.household.r * scale[j])) for j in 1:4))
    end
    drift
end

function solvecommitted(model::FlowModel, xᶜ₀, reference::CommittedAllocation, horizon, step; kwargs...)
    scale = committedscale(model, xᶜ₀, reference)
    solvecommitted(model, xᶜ₀, committedguess(model, xᶜ₀, reference, horizon), scale, horizon, step; kwargs...)
end

"Extend the horizon until the earlier path and stationary tail converge, retaining calendar mesh resolution."
function solvecommitted(model::FlowModel, xᶜ₀, guess, scale::AbstractVector, horizon, step; nodes=11, tolerance=1e-8, maxiters=40, horizontolerance=1e-4, horizonlimit=600., minimumstep=0.5, verbose=true)
    solvecommitted(CommittedParameters(model, xᶜ₀), guess, scale, horizon, step; nodes, tolerance, maxiters, horizontolerance, horizonlimit, minimumstep, verbose)
end

function solvecommitted(parameters::AbstractCommittedParameters, guess, scale::AbstractVector, horizon, step; nodes=11, tolerance=1e-8, maxiters=40, horizontolerance=1e-4, horizonlimit=600., minimumstep=0.5, verbose=true)
    verbose && @info "Starting horizon continuation" horizon nodes horizontolerance horizonlimit
    solution, scale = solvecommitted(parameters, guess, scale, horizon; nodes, tolerance, maxiters, verbose=false)
    spacing = horizon / (nodes - 1)
    drift = committeddrift(solution, scale)
    history = [CommittedHorizon(horizon, maximum(abs, solution.resid), Inf, drift, length(solution.t), solution.original.stats.nsteps)]
    verbose && @info "Initial committed horizon converged" horizon residual=maximum(abs, solution.resid) drift nodes=length(solution.t)
    while horizon < horizonlimit
        next = min(horizon + step, horizonlimit)
        nextnodes = ceil(Int, next / spacing) + 1
        nextguess = Base.Fix2(committedguess, (solution, scale, next))
        candidate = try
            first(solvecommitted(parameters, nextguess, scale, next; nodes=nextnodes, tolerance, maxiters, verbose=false))
        catch failure
            failure isa CommittedSolveFailure || rethrow()
            step /= 2
            verbose && @info "Reducing the horizon increment" horizon step residual=maximum(abs, failure.solution.resid)
            step >= minimumstep || rethrow()
            continue
        end
        change = committedchange(solution, candidate, scale)
        drift = committeddrift(candidate, scale)
        push!(history, CommittedHorizon(next, maximum(abs, candidate.resid), change, drift, length(candidate.t), candidate.original.stats.nsteps))
        verbose && @info "Horizon continuation" horizon=next change drift nodes=length(candidate.t)
        solution, horizon = candidate, next
        if horizonconverged(parameters, change, drift, horizontolerance)
            return solution, scale, history
        end
        step *= 1.5
    end
    throw(CommittedHorizonFailure(solution, scale, history))
end

terminalvalue(u::SA.StaticVector{8}, parameters::CommittedParameters) = terminalvalue(committedtailallocation(u, parameters), parameters.model)

function savecommittedtail!(file, terminal, parameters::CommittedParameters)
    file["problem/tail"] = "Stationary zero-investment continuation; terminal value equals government payoff divided by r"
    file["problem/boundary"] = "Stationary private values; complementary investment and issuance bounds"
    file["solution/order"] = ["xᶜ", "q", "vᵈ", "vᶜ", "λxᶜ", "λq", "λvᵈ", "λvᶜ"]
    file["solution/tail/value"] = terminalvalue(terminal, parameters)
    nothing
end

function committedtailallocation(terminal, parameters::CommittedParameters)
    first(committedtail(parameters.model, terminal[1], terminal[3], terminal[2]))
end
