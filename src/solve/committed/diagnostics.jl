"Collocation Jacobian at the returned candidate, including unsuccessful solves."
function committedjacobian(solution)
    nonlinear = solution.original
    jacobian = copy(nonlinear.prob.f.jac_prototype)
    nonlinear.prob.f.jac(jacobian, nonlinear.u, nonlinear.prob.p)
    jacobian
end

"Check inherited capacity, non-negative equity and feasibility of the stationary continuation."
function committedfeasibility(solution, scale, model)
    violation = 0.
    previous = solution.prob.p.parameters.xᶜ₀
    for s in range(0., 1.; length=2length(solution.t) - 1)
        u = SA.SVector{length(scale)}(solution(s)) .* scale
        violation = max(violation, (previous - u[1]) / scale[1], -u[3] / scale[3], -u[4] / scale[4])
        previous = u[1]
    end
    u = SA.SVector{length(scale)}(solution(1.)) .* scale
    tail = committedtailallocation(u, solution.prob.p.parameters)
    violation = max(violation, (u[2] - model.clean.c) / scale[2], -tail.a / (model.dirty.η * model.dirty.kᵈ), -tail.τ, -tail.h, tail.h - model.dirty.η * tail.xᵈ, tail.xᵈ - model.dirty.kᵈ)
    violation
end

function committedcashflows(s, (solution, scale, model))
    horizon, r = solution.prob.p.horizon, model.household.r
    u = SA.SVector{length(scale)}(solution(s)) .* scale
    allocation = first(committedpolicy(model, u))
    horizon * exp(-r * horizon * s) * SA.SVector(allocation.pᶜ, allocation.profit, cleanprofit(allocation.pᶜ, u[1], allocation.investment, model.clean), allocation.payoff)
end

"Private cash-flow valuations and government welfare, including the stationary terminal value."
function committedvaluation(solution, scale, model; tolerance=1e-7, maxevals=10_000)
    horizon, r = solution.prob.p.horizon, model.household.r
    integrand = Base.Fix2(committedcashflows, (solution, scale, model))
    integral = SA.SVector(0., 0., 0., 0.)
    for j in 1:(length(solution.t) - 1)
        value, quadratureerror = QuadGK.quadgk(integrand, solution.t[j], solution.t[j + 1]; atol=tolerance, rtol=tolerance, maxevals)
        quadratureerror <= max(tolerance, tolerance * LA.norm(value)) || error("Cash-flow quadrature failed on interval $(j): error=$(quadratureerror).")
        integral += value
    end
    terminal = SA.SVector{length(scale)}(solution(1.)) .* scale
    tail = committedtailallocation(terminal, solution.prob.p.parameters)
    continuation = SA.SVector(tail.pᶜ / r, tail.profit / r, tail.pᶜ * tail.xᶜ / r, terminalvalue(terminal, solution.prob.p.parameters))
    values = integral + exp(-r * horizon) * continuation
    initial = SA.SVector{length(scale)}(solution(0.)) .* scale
    residuals = (SA.SVector(values[1], values[2], values[3]) - SA.SVector(initial[2], initial[3], initial[4])) ./ SA.SVector(scale[2], scale[3], scale[4])
    values, residuals
end
