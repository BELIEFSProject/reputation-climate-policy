"Collocation Jacobian at the returned candidate, including unsuccessful solves."
function committedjacobian(solution)
    nonlinear = solution.original
    jacobian = copy(nonlinear.prob.f.jac_prototype)
    nonlinear.prob.f.jac(jacobian, nonlinear.u, nonlinear.prob.p)
    jacobian
end

"Independent private cash-flow integrals and government payoff, including the stationary tail."
function committedvaluation(solution, scale, model; tolerance=1e-7, maxevals=10_000)
    horizon = solution.prob.p.horizon
    r = model.household.r
    integrand = @closure s -> begin
        local u = SA.SVector{8}(solution(s)) .* scale
        local a = first(committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8]; zguess=solution.prob.p.parameters.zguess))
        horizon * exp(-r * horizon * s) * SA.SVector(a.pᶜ, a.profit, cleanprofit(a.pᶜ, u[1], a.investment, model.clean), a.payoff)
    end
    integral = zero(SA.SVector{4, eltype(scale)})
    for j in 1:(length(solution.t) - 1)
        value, quadratureerror = QuadGK.quadgk(integrand, solution.t[j], solution.t[j + 1]; atol=tolerance, rtol=tolerance, maxevals)
        if quadratureerror > max(tolerance, tolerance * LA.norm(value))
            error("Cash-flow quadrature did not meet tolerance on interval $(j); refine the path or increase maxevals. Estimated error=$(quadratureerror).")
        end
        integral += value
    end
    terminal = SA.SVector{8}(solution(1)) .* scale
    tail = first(committedterminal(terminal, solution.prob.p.parameters))
    values = integral + exp(-r * horizon) * SA.SVector(tail.pᶜ, tail.profit, tail.pᶜ * tail.xᶜ, tail.payoff) / r
    initial = SA.SVector{8}(solution(0)) .* scale
    residuals = (SA.SVector(values[1], values[2], values[3]) - SA.SVector(initial[2], initial[3], initial[4])) ./ SA.SVector(scale[2], scale[3], scale[4])

    values, residuals
end
