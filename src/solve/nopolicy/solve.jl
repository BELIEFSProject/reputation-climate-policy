"Private calendar-time dynamics at zero permit prices, retaining both collateral channels."
function dynamics(u::SA.StaticVector{4}, model::AbstractModel, t)
    xᶜ, q, vᵈ, vᶜ = u
    a = committedtaxallocation(model, max(xᶜ, zero(xᶜ)), max(vᵈ, zero(vᵈ)), max(vᶜ, zero(vᶜ)), q, zero(q))
    r = model.household.r
    SA.SVector(a.investment, r * q - a.pᶜ, r * vᵈ - a.profit, r * vᶜ - cleanprofit(a.pᶜ, xᶜ, a.investment, model.clean))
end

"Stationary no-policy allocation at inherited capacity, using the dirty price to clear energy markets."
function nopolicyallocation(pᵈ, (model, xᶜ))
    r = model.household.r
    xᵈ = dirtyoutput(pᵈ, 0., model.dirty)
    gᵈ, gᶜ = energymarginals(xᵈ, xᶜ, model.energy)
    p = pᵈ / gᵈ
    x = energyaggregate(xᵈ, xᶜ, model.energy)
    z = inputratio(p, x, model)
    q = p * gᶜ / r
    vᵈ = dirtyprofit(pᵈ, 0., xᵈ, model.dirty) / r
    vᶜ = q * xᶜ
    production = productionallocation(model, z, vᵈ, vᶜ)
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, production, xᵈ, 0., model.dirty.η * model.dirty.kᵈ, 0., 0.)
end

function nopolicyresidual(pᵈ, parameters)
    allocation = nopolicyallocation(pᵈ, parameters)
    allocation.x - energyaggregate(allocation.xᵈ, allocation.xᶜ, first(parameters).energy)
end

function nopolicyallocation(model::AbstractModel, xᶜ)
    parameters = (model, xᶜ)
    pᵈ = positivezero(Base.Fix2(nopolicyresidual, parameters), model.dirty.γᵈ * model.dirty.kᵈ)
    nopolicyallocation(pᵈ, parameters)
end

"Return (callable path, initial time, steady state), tracing backwards only when capacity must grow."
function solvenopolicy(model::AbstractModel, xᶜ₀; horizon=10_000.0, displacement=1e-6, tolerance=1e-9)
    reference = committedstationary(model, zero(model.household.r))
    r, ξ, c = model.household.r, model.clean.ξ, model.clean.c
    if xᶜ₀ >= reference.xᶜ
        allocation = nopolicyallocation(model, xᶜ₀)
        steady = SA.SVector(xᶜ₀, allocation.q, allocation.vᵈ, allocation.vᶜ)
        if !(allocation.q <= c + tolerance * max(c, 1.))
            error("Stationary no-policy allocation requires investment: q=$(allocation.q), c=$(c).")
        end

        return Base.Returns(steady), 0., steady
    end
    ∂w, ∂p, ∂π = committedderivatives(model, reference)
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
    if !SciMLBase.successful_retcode(trace) || abs(last(trace.u)[1] - xᶜ₀) > tolerance * max(xᶜ₀, 1.)
        error("No-policy trace failed to reach initial clean capacity: retcode=$(trace.retcode), capacity=$(last(trace.u)[1]).")
    end
    trace, last(trace.t), steady
end
