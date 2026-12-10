"Midpoint transcription with a separately chosen constant issuance after the last date."
struct CommitmentParameters{M,T,S,Q,W}
    model::M
    xᶜ₀::T
    scale::S
    nodes::Q
    weights::W
    vscale::T
end

function CommitmentParameters(model, xᶜ₀, nodes, weights, reference)
    r = model.household.r
    b = collateral(model.bank, reference.vᵈ, reference.vᶜ)
    scale = SA.SVector(max(xᶜ₀, reference.xᶜ), model.clean.c, max(b, model.bank.k̄), max(model.climate.sᶜ₀, inv(model.climate.β)))
    CommitmentParameters(model, xᶜ₀, scale, nodes, weights, reference.y / r)
end

struct CommitmentCell{A,T}
    low::A
    high::A
    share::T
end

commitmentaverage(f, cell::CommitmentCell) = cell.share * f(cell.low) + (1 - cell.share) * f(cell.high)

struct CommittedPath{T,X,A,C,L,V}
    time::T
    states::X
    cells::A
    tail::C
    costates::L
    payoff::V
    residual::V
    optimality::V
    retcode::Symbol
end

function commitmentstage(model, u, share, upper, ∂upper, smoothing)
    floor = issuancelower(model.energy, model.dirty, 1.)
    ratio = floor + (1 - floor) * share
    allocation = collateralallocation(model, u..., ratio * upper, smoothing)
    responses = dirtyresponses(model.dirty, true, allocation.xᵈ >= model.dirty.kᵈ)
    ∂g, ∂p, ∂π, ∂e = collateralderivatives(model, allocation, u[3], responses, u[4], smoothing)
    ∂Π = collateralprofitgradient(model, allocation, ∂p, ∂π)
    q = allocation.q
    ∂i = q > model.clean.c ? inv(model.clean.ξ) : 0.
    r = model.household.r
    _, wc = collateralweights(model.bank)
    ∂sᶜ = -allocation.y * last(damages(allocation.e, u[4], model.climate))
    # Issuance is a share of the emissions at zero levy, evaluated at this state.
    ∂a = SA.SVector(ratio * ∂upper[1], 0., ratio * ∂upper[2], 0., (1 - floor) * upper)
    ∂f = SA.@SMatrix [0. ∂i 0. 0. 0.; -∂p[1] r -∂p[2] 0. 0.; -∂Π[1] wc*q*∂i r-∂Π[2] 0. 0.; ∂e[1] 0. ∂e[2] 0. 0.]
    ∂f += SA.SVector(0., -∂p[3], -∂Π[3], ∂e[3]) * transpose(∂a)
    ∂payoff = SA.SVector(∂g[1], -q * ∂i, ∂g[2], ∂sᶜ, 0.) + ∂g[3] * ∂a
    allocation, SA.SVector(collateraldrift(model, allocation)..., allocation.e), ∂f, ∂payoff
end

"Collocate two admissible issuance rates at the same state and optimise their durations."
function commitmentcell(model, u, controls, smoothing)
    low, high, share = controls
    untaxed = untaxedcollateralallocation(model, u..., smoothing)
    responses = dirtyresponses(model.dirty, false, untaxed.xᵈ >= model.dirty.kᵈ)
    _, _, _, ∂upper = collateralderivatives(model, untaxed, u[3], responses, u[4], smoothing)
    a₁, f₁, ∂f₁, ∂g₁ = commitmentstage(model, u, low, untaxed.e, ∂upper, smoothing)
    a₂, f₂, ∂f₂, ∂g₂ = commitmentstage(model, u, high, untaxed.e, ∂upper, smoothing)
    state = SA.SVector(1, 2, 3, 4)
    ∂f = hcat(share * ∂f₁[:, state] + (1 - share) * ∂f₂[:, state], share * ∂f₁[:, 5], (1 - share) * ∂f₂[:, 5], f₁ - f₂)
    ∂g = SA.SVector((share * ∂g₁[state] + (1 - share) * ∂g₂[state])..., share * ∂g₁[5], (1 - share) * ∂g₂[5], a₁.payoff - a₂.payoff)
    CommitmentCell(a₁, a₂, share), share * f₁ + (1 - share) * f₂, ∂f, ∂g
end

"The continuation (Q,B,V) and its derivatives in inherited capacity, carbon and issuance."
function commitmentterminal(parameters::CommitmentParameters, xᶜ, sᶜ, a)
    model = parameters.model
    valueat = (tail, x) -> issuancevalue(model, tail, x, sᶜ, parameters.nodes, parameters.weights)
    dx = 1e-5 * xᶜ
    tail = issuancecontinuation(model, a, xᶜ - dx)
    value, ∂sᶜ = valueat(tail, xᶜ)
    lower = first(valueat(tail, xᶜ - dx))
    upper = first(valueat(tail, xᶜ + dx))
    ∂xᶜ = (upper - lower) / (2dx)
    amax = model.dirty.η * model.dirty.kᵈ
    amin = issuancelower(model.energy, model.dirty, amax)
    iszero(amax) && return value, ∂xᶜ, ∂sᶜ, zero(value)
    lo, hi = max(amin, a - 1e-5 * amax), min(amax, a + 1e-5 * amax)
    left = issuancecontinuation(model, lo, xᶜ)
    right = issuancecontinuation(model, hi, xᶜ)
    ∂a = (first(valueat(right, xᶜ)) - first(valueat(left, xᶜ))) / (hi - lo)
    value, ∂xᶜ, ∂sᶜ, ∂a
end

mutable struct CommitmentEvaluation{T,V,M}
    point::V
    value::T
    gradient::V
    residual::V
    jacobian::M
end

function commitmentvariables(point, time)
    n = length(time)
    reshape(view(point, 1:4n), 4, n), reshape(view(point, (4n + 1):(length(point) - 1)), 3, n - 1)
end

discountweight(r, t, dt) = exp(-r * t) * (-expm1(-r * dt)) / r

function evaluatecommitment!(evaluation, point, parameters, time, smoothing)
    evaluation.point == point && return evaluation
    model, scale = parameters.model, parameters.scale
    states, controls = commitmentvariables(point, time)
    n = length(time)
    stages = threadedmap(1:(n - 1)) do k
        u = SA.SVector{4}(view(states, :, k) .+ view(states, :, k + 1)) .* (scale / 2)
        commitmentcell(model, u, view(controls, :, k), smoothing)
    end
    r = model.household.r
    gradient, residual, jacobian = evaluation.gradient, evaluation.residual, evaluation.jacobian
    fill!(gradient, 0.)
    fill!(jacobian, 0.)
    value = 0.
    identity = SA.SMatrix{4,4}(LA.I)
    state = SA.SVector(1, 2, 3, 4)
    policy = SA.SVector(5, 6, 7)
    # In scaled coordinates the residual is uₖ₊₁ - uₖ - Δt F / scale.
    # NLopt takes the transpose of the constraint Jacobian.
    for (k, (cell, f, ∂f, ∂g)) in enumerate(stages)
        dt = time[k + 1] - time[k]
        weight = discountweight(r, time[k], dt) / parameters.vscale
        rows = (4k - 3):4k
        next = (4k + 1):(4k + 4)
        indices = (4n + 3k - 2):(4n + 3k)
        value += weight * commitmentaverage(a -> a.payoff, cell)
        residual[rows] .= view(states, :, k + 1) .- view(states, :, k) .- dt .* f ./ scale
        ∂midpoint = -dt .* ∂f[:, state] .* transpose(scale) ./ (2 .* scale)
        jacobian[rows, rows] .= transpose(∂midpoint) - identity
        jacobian[next, rows] .= transpose(∂midpoint) + identity
        jacobian[indices, rows] .= transpose(-dt .* ∂f[:, policy] ./ scale)
        ∂state = weight .* ∂g[state] .* scale ./ 2
        gradient[rows] .+= ∂state
        gradient[next] .+= ∂state
        gradient[indices] .= weight .* ∂g[policy]
    end
    u = SA.SVector{4}(view(states, :, n)) .* scale
    amax = model.dirty.η * model.dirty.kᵈ
    amin = issuancelower(model.energy, model.dirty, amax)
    (Q, B, V), ∂xᶜ, ∂sᶜ, ∂a = commitmentterminal(parameters, u[1], u[4], amin + (amax - amin) * point[end])
    weight = exp(-r * last(time)) / parameters.vscale
    value += weight * V
    gradient[4n - 3] += weight * ∂xᶜ[3] * scale[1]
    gradient[4n] += weight * ∂sᶜ * scale[4]
    gradient[end] = weight * ∂a[3] * (amax - amin)
    # q(H) = Q(x_c(H), ā) and b(H) = B(x_c(H), ā).
    terminal = (4n - 3):(4n - 2)
    prices = SA.SVector(2, 3)
    residual[terminal] .= (u[prices] - SA.SVector(Q, B)) ./ scale[prices]
    jacobian[4n - 3, terminal] .= -∂xᶜ[SA.SVector(1, 2)] .* scale[1] ./ scale[prices]
    jacobian[(4n - 2):(4n - 1), terminal] .= SA.SMatrix{2,2}(LA.I)
    jacobian[end, terminal] .= -∂a[SA.SVector(1, 2)] .* (amax - amin) ./ scale[prices]
    copyto!(evaluation.point, point)
    evaluation.value = value
    evaluation
end

function commitmentguess(parameters::CommitmentParameters, time, path, issuance, tailissuance)
    model, scale = parameters.model, parameters.scale
    n = length(time)
    guess = zeros(7n - 2)
    states, controls = commitmentvariables(guess, time)
    floor = issuancelower(model.energy, model.dirty, 1.)
    for k in eachindex(time)
        states[:, k] .= path(time[k]) ./ scale
    end
    for k in 1:(n - 1)
        t = (time[k] + time[k + 1]) / 2
        u = SA.SVector{4}(view(states, :, k) .+ view(states, :, k + 1)) .* (scale / 2)
        upper = untaxedcollateralallocation(model, u...).e
        iszero(upper) && continue
        low, high, share = issuance(t)
        controls[1, k] = clamp((low / upper - floor) / (1 - floor), 0., 1.)
        controls[2, k] = clamp((high / upper - floor) / (1 - floor), 0., 1.)
        controls[3, k] = share
    end
    amax = model.dirty.η * model.dirty.kᵈ
    if !iszero(amax)
        guess[end] = (tailissuance / amax - floor) / (1 - floor)
    end
    guess
end

function commitmentguess(parameters::CommitmentParameters, time)
    model, xᶜ₀ = parameters.model, parameters.xᶜ₀
    a = model.dirty.η * model.dirty.kᵈ
    tail = issuancecontinuation(model, a, xᶜ₀ / 2)
    path = issuancepath(model, tail, xᶜ₀, model.climate.sᶜ₀)
    initial = issuanceallocation(model, path(last(time)), a)
    commitmentguess(parameters, time, path, Base.Returns(SA.SVector(0., a, 0.)), initial.e)
end

function commitmentguess(parameters::CommitmentParameters, time, previous::CommittedPath)
    model = parameters.model
    H = last(previous.time)
    xᶜ, _, _, sᶜ = view(previous.states, :, size(previous.states, 2))
    continuation = issuancepath(model, previous.tail, xᶜ, sᶜ)
    states = ntuple(i -> FI.linear_interp(previous.time, view(previous.states, i, :)), 4)
    path = t -> t <= H ? SA.SVector(map(f -> f(t), states)) : continuation(t - H)
    issuance = t -> begin
        cell = t < H ? previous.cells[searchsortedlast(previous.time, t)] : last(previous.cells)
        SA.SVector(cell.low.a, cell.high.a, cell.share)
    end
    commitmentguess(parameters, time, path, issuance, previous.tail.a)
end

function commitmentgradient(evaluation, free, controls)
    jacobian = evaluation.jacobian
    multipliers = -(jacobian[free, :] \ evaluation.gradient[free])
    evaluation.gradient[controls] + jacobian[controls, :] * multipliers, multipliers
end

"Clear the state equations locally with the proposed issuance choices held fixed."
function commitmentstates!(evaluation, point, parameters, time, smoothing, free)
    for _ in 1:8
        evaluatecommitment!(evaluation, point, parameters, time, smoothing)
        maximum(abs, evaluation.residual) <= 1e-10 && return point
        step = transpose(evaluation.jacobian[free, :]) \ evaluation.residual
        point[free] .-= step
    end
    error("Could not clear the state equations while refining issuance durations.")
end

"Equalise the two Hamiltonian values where both issuance choices are used."
function polishcommitment(evaluation, point, parameters, time, smoothing, free)
    _, controls = commitmentvariables(point, time)
    indices = findall(k -> 1e-6 < controls[3, k] < 1 - 1e-6 && abs(controls[1, k] - controls[2, k]) > 1e-5, axes(controls, 2))
    isempty(indices) && return point
    shares = (4length(time)) .+ 3 .* indices
    r = parameters.model.household.r
    weights = map(k -> discountweight(r, time[k], time[k + 1] - time[k]) / parameters.vscale, indices)
    trial = copy(point)
    function differences(m, _)
        copyto!(trial, point)
        trial[shares] .= inv.(1 .+ exp.(-m))
        commitmentstates!(evaluation, trial, parameters, time, smoothing, free)
        gradient, _ = commitmentgradient(evaluation, free, shares)
        gradient ./ weights
    end
    guess = log.(point[shares] ./ (1 .- point[shares]))
    maximum(abs, differences(guess, nothing)) <= 1e-6 && return trial
    problem = SciMLBase.NonlinearProblem(differences, guess)
    algorithm = NonlinearSolve.TrustRegion(; autodiff=ADTypes.AutoFiniteDiff(; relstep=1e-5, absstep=1e-6))
    solution = NonlinearSolve.solve(problem, algorithm; abstol=1e-7, reltol=1e-7, maxiters=20)
    SciMLBase.successful_retcode(solution) || return point
    differences(solution.u, nothing)
    trial
end

function transcribecommitment(parameters::CommitmentParameters, time, guess, widths, objectivefactor, accuracy, maxeval)
    model, scale = parameters.model, parameters.scale
    n = length(time)
    dimension = length(guess)
    evaluation = CommitmentEvaluation(fill(NaN, dimension), 0., zeros(dimension), zeros(4n - 2), zeros(dimension, 4n - 2))
    lower = zeros(dimension)
    upper = vcat(fill(Inf, 4n), ones(dimension - 4n))
    if iszero(model.dirty.η * model.dirty.kᵈ)
        upper[4n + 1:end] .= 0.
    end
    lower[1:4:4n] .= parameters.xᶜ₀ / scale[1]
    lower[4:4:4n] .= model.climate.sᶜ₀ / scale[4]
    upper[1], upper[4] = lower[1], lower[4]
    guess[1], guess[4] = upper[1], upper[4]
    opt = NLopt.Opt(:LD_SLSQP, dimension)
    NLopt.maxeval!(opt, maxeval)
    NLopt.ftol_abs!(opt, accuracy^2)
    NLopt.xtol_rel!(opt, accuracy)
    # Keep the discounted objective on a scale comparable to the state equations.
    smoothing = Ref(first(widths))
    NLopt.max_objective!(opt, (p, g) -> begin
        evaluatecommitment!(evaluation, p, parameters, time, smoothing[])
        isempty(g) || (g .= objectivefactor .* evaluation.gradient)
        objectivefactor * evaluation.value
    end)
    NLopt.equality_constraint!(opt, (c, p, g) -> begin
        evaluatecommitment!(evaluation, p, parameters, time, smoothing[])
        copyto!(c, evaluation.residual)
        isempty(g) || copyto!(g, evaluation.jacobian)
    end, fill(accuracy, 4n - 2))
    indices = (4n + 1):dimension
    # Clear the private path at the proposed policy before releasing issuance.
    fixedlower, fixedupper = copy(lower), copy(upper)
    fixedlower[indices] .= fixedupper[indices] .= view(guess, indices)
    NLopt.lower_bounds!(opt, fixedlower)
    NLopt.upper_bounds!(opt, fixedupper)
    _, point, retcode = NLopt.optimize(opt, guess)
    evaluatecommitment!(evaluation, point, parameters, time, smoothing[])
    maximum(abs, evaluation.residual) <= 1e-6 || error("Private path failed to clear at the trial issuance. Residual $(maximum(abs, evaluation.residual)).")
    NLopt.lower_bounds!(opt, lower)
    NLopt.upper_bounds!(opt, upper)
    for width in widths
        smoothing[] = width
        # Match the optimisation accuracy to the current credit approximation.
        stageaccuracy = max(accuracy, width * 1e-3)
        NLopt.ftol_abs!(opt, stageaccuracy^2)
        NLopt.xtol_rel!(opt, stageaccuracy)
        fill!(evaluation.point, NaN)
        _, point, retcode = NLopt.optimize(opt, point)
        if width > 0.
            @info "Committed credit smoothing step" horizon=last(time) intervals=n-1 width retcode evaluations=NLopt.numevals(opt)
        end
    end
    free = vcat(2:3, 5:4n)
    if smoothing[] > 0.
        point = polishcommitment(evaluation, point, parameters, time, smoothing[], free)
    end
    evaluatecommitment!(evaluation, point, parameters, time, smoothing[])
    value = evaluation.value * parameters.vscale
    states, controls = commitmentvariables(point, time)
    states = states .* scale
    stages = threadedmap(1:(n - 1)) do k
        u = SA.SVector{4}(view(states, :, k) .+ view(states, :, k + 1)) / 2
        cell, f, _, _ = commitmentcell(model, u, view(controls, :, k), 0.)
        dt = time[k + 1] - time[k]
        residual = (SA.SVector{4}(view(states, :, k + 1) .- view(states, :, k)) - dt * f) ./ scale
        cell, maximum(abs, residual)
    end
    cells = map(stages) do (cell, _)
        cell.low.a <= cell.high.a ? cell : CommitmentCell(cell.high, cell.low, 1 - cell.share)
    end
    # The state equations determine the multipliers, including the free initial q and b.
    gradient, multipliers = commitmentgradient(evaluation, free, indices)
    choices = view(point, indices)
    optimality = maximum(abs, choices .- clamp.(choices .+ gradient, 0., 1.))
    residual = max(maximum(abs, evaluation.residual), maximum(last, stages))
    r = model.household.r
    costates = map(1:(n - 1)) do k
        dt = time[k + 1] - time[k]
        weight = discountweight(r, time[k], dt) / parameters.vscale
        -dt / weight .* SA.SVector{4}(view(multipliers, (4k - 3):4k)) ./ scale
    end
    amax = model.dirty.η * model.dirty.kᵈ
    amin = issuancelower(model.energy, model.dirty, amax)
    a = amin + (amax - amin) * point[end]
    tail = issuancecontinuation(model, a, states[1, end] / 2)
    CommittedPath(time, states, cells, tail, costates, value, residual, optimality, retcode)
end

function commitmentconverged(solution, tolerance)
    solution.retcode in (:SUCCESS, :STOPVAL_REACHED, :FTOL_REACHED, :XTOL_REACHED, :ROUNDOFF_LIMITED, :MAXEVAL_REACHED) && solution.residual <= 10tolerance && solution.optimality <= 10tolerance
end

"Remove surplus permits only when the terminal values are equivalent."
function minimumissuance(parameters::CommitmentParameters, solution::CommittedPath)
    model, tail = parameters.model, solution.tail
    xᶜ, q, b, sᶜ = view(solution.states, :, size(solution.states, 2))
    a = minimumissuance(model, tail, xᶜ, sᶜ)
    a >= tail.a && return solution
    a > 0. && tail.a - a <= 32eps(tail.a) && return solution
    floor = issuancelower(model.energy, model.dirty, model.dirty.η * model.dirty.kᵈ)
    candidate = issuancecontinuation(model, max(floor, a), xᶜ)
    old, _ = issuancevalue(model, tail, xᶜ, sᶜ, parameters.nodes, parameters.weights)
    new, _ = issuancevalue(model, candidate, xᶜ, sᶜ, parameters.nodes, parameters.weights)
    scale = SA.SVector(parameters.scale[2], parameters.scale[3], parameters.vscale)
    maximum(abs, (new - old) ./ scale) <= 1e-9 || return solution
    payoff = solution.payoff + exp(-model.household.r * last(solution.time)) * (new[3] - old[3])
    terminal = maximum(abs, (new[SA.SVector(1, 2)] - SA.SVector(q, b)) ./ scale[SA.SVector(1, 2)])
    CommittedPath(solution.time, solution.states, solution.cells, candidate, solution.costates, payoff, max(solution.residual, terminal), solution.optimality, solution.retcode)
end

function solvecommitment(parameters::CommitmentParameters, time, guess::AbstractVector; tolerance=1e-7, maxeval=600)
    solution = transcribecommitment(parameters, time, guess, (0.,), 1., tolerance, maxeval)
    if !commitmentconverged(solution, tolerance)
        @info "Smoothing the credit switch for collocation" horizon=last(time) intervals=length(time)-1 residual=solution.residual optimality=solution.optimality
        restart = commitmentguess(parameters, time, solution)
        solution = transcribecommitment(parameters, time, restart, (1e-3, 1e-4, 1e-5, 1e-6), 50., tolerance / 100, maxeval)
    end
    @info "Committed issuance" horizon=last(time) intervals=length(time)-1 residual=solution.residual optimality=solution.optimality retcode=solution.retcode payoff=solution.payoff tailissuance=solution.tail.a
    commitmentconverged(solution, tolerance) || error("Committed issuance failed at H=$(last(time)). Residual $(solution.residual), optimality $(solution.optimality), return code $(solution.retcode).")
    solution
end

solvecommitment(parameters::CommitmentParameters, time; kwargs...) = solvecommitment(parameters, time, commitmentguess(parameters, time); kwargs...)
solvecommitment(parameters::CommitmentParameters, time, previous::CommittedPath; kwargs...) = solvecommitment(parameters, time, commitmentguess(parameters, time, previous); kwargs...)

midpoints(time) = (view(time, 1:(length(time) - 1)) .+ view(time, 2:length(time))) ./ 2

function commitmentweights(time, r)
    discount = exp.(-r .* time)
    (discount[1:end-1] - discount[2:end]) ./ r
end

function commitmentchange(parameters, previous::CommittedPath, current::CommittedPath, window)
    model = parameters.model
    times = range(0., window; length=51)
    change = 0.
    for (i, scale) in enumerate(parameters.scale)
        p = FI.linear_interp(previous.time, view(previous.states, i, :))
        c = FI.linear_interp(current.time, view(current.states, i, :))
        change = max(change, maximum(t -> abs(c(t) - p(t)) / scale, times))
    end
    iszero(model.dirty.η * model.dirty.kᵈ) && return change
    scales = (model.dirty.η * model.dirty.kᵈ, model.dirty.γᵈ * model.dirty.kᵈ / model.dirty.η)
    for (name, scale) in zip((:a, :τ), scales)
        f = Base.Fix2(getproperty, name)
        p = FI.linear_interp(midpoints(previous.time), map(cell -> commitmentaverage(f, cell), previous.cells); extrap=FI.ExtendExtrap())
        c = FI.linear_interp(midpoints(current.time), map(cell -> commitmentaverage(f, cell), current.cells); extrap=FI.ExtendExtrap())
        change = max(change, maximum(t -> abs(c(t) - p(t)) / scale, times))
    end
    change
end

commitmentmesh(H, step) = range(0., H; length=ceil(Int, H / step) + 1)

"Refine the comparison window and one coarse interval beyond it."
function commitmentmesh(H, coarse, step, window)
    time = commitmentmesh(H, coarse)
    k = searchsortedfirst(time, min(window + coarse, H))
    fine = commitmentmesh(time[k], step)
    vcat(fine, time[k + 1:end])
end

function commitmentpeaks(parameters, solution)
    model, cells = parameters.model, solution.cells
    threadedmap(eachindex(cells)) do k
        cell = cells[k]
        a = cell.low
        u = SA.SVector(a.xᶜ, a.q, a.b, (solution.states[4, k] + solution.states[4, k + 1]) / 2, solution.costates[k]...)
        issuance, value = collateralpolicypeak(model, u, 17)
        issuance, max(0., value - commitmentaverage(a -> collateralhamiltonian(model, a, u), cell))
    end
end

"Introduce a missed Hamiltonian peak through the less-used issuance choice."
function resolvecommitment(parameters, solution::CommittedPath; gaintolerance=1e-6, kwargs...)
    model = parameters.model
    floor = issuancelower(model.energy, model.dirty, 1.)
    time = solution.time
    weights = commitmentweights(time, model.household.r) ./ parameters.vscale
    for _ in 1:4
        peaks = commitmentpeaks(parameters, solution)
        gains = last.(peaks)
        gain = LA.dot(weights, gains)
        if gain <= gaintolerance
            @info "Checked issuance switches" horizon=last(time) intervals=length(time)-1 discountedgain=gain peakgain=maximum(gains) payoff=solution.payoff
            return solution
        end
        @info "Improving issuance choices" horizon=last(time) discountedgain=gain peakyear=midpoints(time)[argmax(gains)]
        guess = commitmentguess(parameters, time, solution)
        _, controls = commitmentvariables(guess, time)
        for k in findall(>(gaintolerance / length(gains)), weights .* gains)
            cell = solution.cells[k]
            a = cell.low
            sᶜ = (solution.states[4, k] + solution.states[4, k + 1]) / 2
            upper = untaxedcollateralallocation(model, a.xᶜ, a.q, a.b, sᶜ).e
            j = cell.share < 0.5 ? 1 : 2
            controls[j, k] = clamp((peaks[k][1] / upper - floor) / (1 - floor), 0., 1.)
        end
        solution = solvecommitment(parameters, time, guess; kwargs...)
    end
    gain = LA.dot(weights, last.(commitmentpeaks(parameters, solution)))
    error("Unresolved Hamiltonian gain $(gain) at horizon $(last(solution.time)).")
end

"Compare solutions at common calendar dates while extending the horizon and refining the mesh."
function solvecommitment(parameters::CommitmentParameters, horizons, steps::Tuple, window; pathtolerance, kwargs...)
    coarse = first(steps)
    current = resolvecommitment(parameters, solvecommitment(parameters, commitmentmesh(first(horizons), coarse); kwargs...); kwargs...)
    horizonchanges = Tuple{Float64,Float64}[]
    meshchanges = Tuple{Float64,Float64}[]
    for H in Iterators.drop(horizons, 1)
        previous = current
        current = resolvecommitment(parameters, solvecommitment(parameters, commitmentmesh(H, coarse), previous; kwargs...); kwargs...)
        change = commitmentchange(parameters, previous, current, window)
        push!(horizonchanges, (H, change))
        @info "Committed horizon comparison" H window change
        change <= pathtolerance || continue

        finer = current
        for step in Iterators.drop(steps, 1)
            time = commitmentmesh(H, coarse, step, window)
            @info "Refining committed mesh" H step window intervals=length(time)-1
            refined = resolvecommitment(parameters, solvecommitment(parameters, time, finer; kwargs...); kwargs...)
            meshchange = commitmentchange(parameters, finer, refined, window)
            push!(meshchanges, (step, meshchange))
            @info "Committed mesh comparison" H step window change=meshchange
            finer = refined
            meshchange <= pathtolerance || continue

            time = commitmentmesh(last(previous.time), coarse, step, window)
            @info "Checking the previous horizon on the refined mesh" H=last(previous.time) step intervals=length(time)-1
            comparison = resolvecommitment(parameters, solvecommitment(parameters, time, previous; kwargs...); kwargs...)
            change = commitmentchange(parameters, comparison, refined, window)
            push!(horizonchanges, (H, change))
            @info "Committed horizon comparison on refined mesh" H step window change
            if change <= pathtolerance
                return minimumissuance(parameters, refined), horizonchanges, meshchanges
            end
            break
        end
    end
    error("Committed path failed the horizon or mesh comparison over years 0–$(window). Horizon changes $(horizonchanges), mesh changes $(meshchanges).")
end

function commitmentdiagnostics(parameters, solution; tolerance=1e-6)
    model, scale = parameters.model, parameters.scale
    time, cells = solution.time, solution.cells
    r = model.household.r
    weights = commitmentweights(time, r)
    price = map(cell -> commitmentaverage(a -> a.pᶜ, cell), cells)
    profit = map(cell -> commitmentaverage(a -> collateralprofit(model, a), cell), cells)
    emissions = map(cell -> commitmentaverage(a -> a.e, cell), cells)
    flows = SA.SVector(LA.dot(weights, price), LA.dot(weights, profit))
    terminal = issuancepath(model, solution.tail, solution.states[1, end], solution.states[4, end])(0.)
    private = (SA.SVector{2}(view(solution.states, 2:3, 1)) - flows - exp(-r * last(time)) * terminal[SA.SVector(2, 3)]) ./ SA.SVector(scale[2], scale[3])
    carbon = (solution.states[4, end] - solution.states[4, 1] - LA.dot(diff(time), emissions)) / scale[4]
    gains = last.(commitmentpeaks(parameters, solution))
    discountedgain = LA.dot(weights, gains) / parameters.vscale
    discountedgain <= tolerance || error("Issuance search found a discounted Hamiltonian gain of $(discountedgain).")
    maximum(abs, private) <= 1e-3 || error("Discounted private valuation errors $(private).")
    abs(carbon) <= tolerance || error("Cumulative carbon balance error $(carbon).")
    private, carbon, maximum(gains), discountedgain
end
