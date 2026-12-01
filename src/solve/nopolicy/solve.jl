"Private calendar-time dynamics at zero permit prices, retaining both collateral channels."
function dynamics(u::SA.StaticVector{4}, model::AbstractModel, t)
    xᶜ, q, vᵈ, vᶜ = u
    a = committedtaxallocation(model, max(xᶜ, zero(xᶜ)), max(vᵈ, zero(vᵈ)), max(vᶜ, zero(vᶜ)), q, zero(q))
    r = model.household.r
    SA.SVector(a.investment, r * q - a.pᶜ, r * vᵈ - a.profit, r * vᶜ - cleanprofit(a.pᶜ, xᶜ, a.investment, model.clean))
end

"Trace the investing no-policy stable path backwards to xᶜ₀; return (trace, initial time, steady state)."
function solvenopolicy(model::AbstractModel, xᶜ₀; horizon=10_000.0, displacement=1e-6, tolerance=1e-9)
    reference = committedstationary(model, zero(model.household.r))
    if !(0 < xᶜ₀ < reference.xᶜ)
        throw(DomainError(xᶜ₀, "The investing no-policy benchmark requires initial clean capacity below its stationary level."))
    end
    r, ξ, c = model.household.r, model.clean.ξ, model.clean.c
    ∂w, ∂p, ∂π = committedderivatives(model, reference, zero(r), zero(r))
    # Positive-investment Jacobian in (xᶜ,q,vᵈ,vᶜ), including price and collateral effects.
    jacobian = [0 inv(ξ) 0 0; -∂p[1] r -∂p[2] -∂p[3]; -∂π[1] 0 r-∂π[2] -∂π[3]; -reference.pᶜ-reference.xᶜ*∂p[1] c/ξ -reference.xᶜ*∂p[2] r-reference.xᶜ*∂p[3]]
    eigensystem = LA.eigen(jacobian)
    stable = findall(λ -> isreal(λ) && real(λ) < 0, eigensystem.values)
    if length(stable) != 1
        error("The no-policy benchmark requires one real stable direction; eigenvalues=$(eigensystem.values).")
    end
    direction = SA.SVector{4}(real.(eigensystem.vectors[:, only(stable)]))
    direction /= -direction[1]
    steady = SA.SVector(reference.xᶜ, reference.q, reference.vᵈ, reference.vᶜ)
    # The displacement controls only the local stable-manifold approximation.
    step = min(displacement * max(reference.xᶜ, one(reference.xᶜ)), (reference.xᶜ - xᶜ₀) / 2)
    initial = steady + step * direction
    condition = (u, t, integrator) -> u[1] - xᶜ₀
    callback = SciMLBase.ContinuousCallback(condition, SciMLBase.terminate!, SciMLBase.terminate!; abstol=0)
    problem = ODE.ODEProblem(dynamics, initial, (zero(r), -oftype(r, horizon)), model)
    trace = ODE.solve(problem; callback, abstol=tolerance, reltol=tolerance)
    if !SciMLBase.successful_retcode(trace) || abs(last(trace.u)[1] - xᶜ₀) > tolerance * max(one(xᶜ₀), xᶜ₀)
        error("No-policy trace failed to reach initial clean capacity: retcode=$(trace.retcode), capacity=$(last(trace.u)[1]).")
    end
    trace, last(trace.t), steady
end
