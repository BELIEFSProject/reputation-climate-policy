"Check inherited capacity, non-negative equity and feasibility of the stationary continuation."
committedfeasibility(solution, scale, model) = committedfeasibility(solution, scale, model, solution.prob.p.parameters)

function committedfeasibility(solution, scale, model, parameters::AbstractCommittedParameters)
    violation = 0.
    previous = solution.prob.p.parameters.xᶜ₀
    for s in range(0., 1.; length = 2length(solution.t) - 1)
        u = SA.SVector{length(scale)}(solution(s)) .* scale
        state = committedstate(u)
        violation = max(violation, (previous - state.xᶜ) / scale[1], -state.vᵈ / scale[3], -state.vᶜ / scale[4])
        previous = state.xᶜ
    end
    u = SA.SVector{length(scale)}(solution(1.)) .* scale
    state = committedstate(u)
    tail = committedtailallocation(u, solution.prob.p.parameters)
    violation = max(violation, (state.q - model.clean.c) / scale[2], -tail.a / (model.dirty.η * model.dirty.kᵈ), -tail.τ, -tail.h, tail.h - model.dirty.η * tail.xᵈ, tail.xᵈ - model.dirty.kᵈ)
    violation
end

terminalinvestmentgap(q, c, tail) = q - c

function committedfeasibility(solution, scale, model, parameters::AbstractCollateralCommittedParameters)
    violation = 0.
    previous = parameters.xᶜ₀
    for s in range(0., 1.; length = 2length(solution.t) - 1)
        xᶜ, _, b = SA.SVector{8}(solution(s)) .* scale
        violation = max(violation, (previous - xᶜ) / scale[1], -b / scale[3])
        previous = xᶜ
    end
    terminal = SA.SVector{8}(solution(1.)) .* scale
    tail = committedtailallocation(terminal, parameters)
    max(violation, terminalinvestmentgap(terminal[2], model.clean.c, parameters.tail) / scale[2], -tail.a / (model.dirty.η * model.dirty.kᵈ), -tail.τ, -tail.h, tail.h - model.dirty.η * tail.xᵈ, tail.xᵈ - model.dirty.kᵈ)
end

function committedcashflows(s, (solution, scale, model))
    horizon, r = solution.prob.p.horizon, model.household.r
    u = SA.SVector{length(scale)}(solution(s)) .* scale
    state = committedstate(u)
    allocation = first(committedpolicy(model, u))
    horizon * exp(-r * horizon * s) * SA.SVector(allocation.pᶜ, allocation.profit, cleanprofit(allocation.pᶜ, state.xᶜ, allocation.investment, model.clean), allocation.payoff)
end

"Private cash-flow valuations and government welfare, including the stationary terminal value."
function committedvaluation(solution, scale, model; tolerance = 1e-7, maxevals = 10_000)
    horizon, r = solution.prob.p.horizon, model.household.r
    integrand = Base.Fix2(committedcashflows, (solution, scale, model))
    integral = SA.SVector(0., 0., 0., 0.)
    for j in 1:(length(solution.t) - 1)
        value, quadratureerror = QuadGK.quadgk(integrand, solution.t[j], solution.t[j + 1]; atol = tolerance, rtol = tolerance, maxevals)
        if quadratureerror > max(tolerance, tolerance * LA.norm(value))
            error("Cash-flow quadrature failed on interval $(j): error=$(quadratureerror).")
        end
        integral += value
    end
    terminal = SA.SVector{length(scale)}(solution(1.)) .* scale
    tail = committedtailallocation(terminal, solution.prob.p.parameters)
    continuation = SA.SVector(tail.pᶜ / r, tail.profit / r, tail.pᶜ * tail.xᶜ / r, terminalvalue(terminal, solution.prob.p.parameters))
    values = integral + exp(-r * horizon) * continuation
    initial = SA.SVector{length(scale)}(solution(0.)) .* scale
    state = committedstate(initial)
    residuals = (SA.SVector(values[1], values[2], values[3]) - SA.SVector(state.q, state.vᵈ, state.vᶜ)) ./ SA.SVector(scale[2], scale[3], scale[4])
    values, residuals
end
