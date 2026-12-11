"Private continuation under a constant supply of permits."
struct IssuanceContinuation{T,S,P,F}
    a::T
    steady::S
    e::T
    λ::T
    trace::P
    clock::F
end

struct StationaryIssuance{T,S}
    a::T
    steady::S
end

function issuanceallocation(model, u, a)
    collateralallocation(model, u[1], u[2], u[3], u[4], a)
end

function issuancedynamics(u, (model, a), t)
    allocation = issuanceallocation(model, u, a)
    SA.SVector(collateraldrift(model, allocation)..., allocation.e)
end

function issuancereference(model, a)
    committedstationary(model, pᵈ -> permitprice(a, pᵈ, model.dirty), 0.)
end

function stationaryissuance(model, xᶜ, a, b)
    r = model.household.r
    residual = b -> r * b - collateralprofit(model, collateralallocation(model, xᶜ, 0., b, 0., a))
    b = iszero(b) ? b : positivezero(residual, b)

    allocation = collateralallocation(model, xᶜ, 0., b, 0., a)
    SA.SVector(xᶜ, allocation.pᶜ / r, b, 0.), allocation
end

"Trace the private saddle path backwards. Its fourth coordinate integrates emissions."
function issuancecontinuation(model, a, lower, reference; tolerance=1e-10)
    r, ξ, c = model.household.r, model.clean.ξ, model.clean.c
    xᶜ, b = reference.xᶜ, collateral(model.bank, reference.vᵈ, reference.vᶜ)
    steady = SA.SVector(xᶜ, c, b, 0.)
    if lower >= xᶜ
        return StationaryIssuance(a, steady)
    end

    lower *= 1 - 1e-6
    allocation = issuanceallocation(model, steady, a)
    _, ∂p, ∂π, _ = collateralderivatives(model, allocation, 0.)
    ∂Π = collateralprofitgradient(model, allocation, ∂p, ∂π)
    _, wc = collateralweights(model.bank)
    jacobian = SA.@SMatrix [0. inv(ξ) 0.; -∂p[1] r -∂p[2]; -∂Π[1] wc*c/ξ r-∂Π[2]]

    eigen = LA.eigen(jacobian)
    stable = findall(λ -> isreal(λ) && real(λ) < 0., eigen.values)
    if !(length(stable) == 1)
        error("Constant issuance $(a) requires one real stable direction. Eigenvalues $(eigen.values).")
    end

    j = only(stable)
    direction = real.(eigen.vectors[:, j]) / real(eigen.vectors[1, j])
    step = min(1e-5 * xᶜ, (xᶜ - lower) / 2)
    seed = steady - step * SA.SVector(direction..., 0.)

    condition = (u, t, integrator) -> u[1] - lower
    callback = SciMLBase.ContinuousCallback(condition, SciMLBase.terminate!; abstol=0.)
    problem = SciMLBase.ODEProblem(issuancedynamics, seed, (0., -10_000.), (model, a))
    trace = ODE.solve(problem, ODE.Tsit5(); callback, abstol=tolerance, reltol=tolerance)
    if !(trace.retcode == SciMLBase.ReturnCode.Terminated)
        error("Constant issuance $(a) failed to reach capacity $(lower). Return code $(trace.retcode).")
    end

    capacity = reverse(map(first, trace.u))
    slopes = map(q -> inv(cleaninvestment(q, model.clean)), reverse(map(u -> u[2], trace.u)))
    clock = FI.hermite_interp(capacity, reverse(trace.t), slopes)
    IssuanceContinuation(a, steady, allocation.e, real(eigen.values[j]), trace, clock)
end

issuancecontinuation(model, a, lower; kwargs...) = issuancecontinuation(model, a, lower, issuancereference(model, a); kwargs...)

function issuancepoint(tail::IssuanceContinuation, t, e₀)
    if t <= 0.
        return tail.trace(t)
    end

    seed = first(tail.trace.u)
    point = tail.steady + exp(tail.λ * t) * (seed - tail.steady)
    carbon = tail.e * t + (e₀ - tail.e) * expm1(tail.λ * t) / tail.λ
    SA.setindex(point, carbon, 4)
end

function issuancepath(model, tail::IssuanceContinuation, xᶜ, m)
    if xᶜ >= tail.steady[1]
        return issuancepath(model, StationaryIssuance(tail.a, tail.steady), xᶜ, m)
    end

    seed = first(tail.trace.u)
    t = xᶜ <= seed[1] ? tail.clock(xᶜ) : log((tail.steady[1] - xᶜ) / (tail.steady[1] - seed[1])) / tail.λ
    e₀ = issuanceallocation(model, seed, tail.a).e
    offset = m - issuancepoint(tail, t, e₀)[4]

    @closure h -> begin
        point = issuancepoint(tail, t + h, e₀)
        SA.setindex(point, point[4] + offset, 4)
    end
end

function issuancepath(model, tail::StationaryIssuance, xᶜ, m)
    point, allocation = stationaryissuance(model, xᶜ, tail.a, tail.steady[3])

    @closure h -> SA.setindex(point, m + h * allocation.e, 4)
end

function issuancevalue(model, tail::IssuanceContinuation, xᶜ, m, nodes, weights)
    if xᶜ >= tail.steady[1]
        return issuancevalue(model, StationaryIssuance(tail.a, tail.steady), xᶜ, m, nodes, weights)
    end

    path = issuancepath(model, tail, xᶜ, m)
    _, q, b, _ = path(0.)
    r = model.household.r

    V, ∂m = 0., 0.
    for (node, weight) in zip(nodes, weights)
        u = path(node / r)
        allocation = issuanceallocation(model, u, tail.a)
        V += weight * allocation.payoff / r
        ∂m += weight * allocation.y * ∂ₘd(u[4], model.climate) / r
    end

    SA.SVector(q, b, V), ∂m
end

function issuancevalue(model, tail::StationaryIssuance, xᶜ, m, nodes, weights)
    u, _ = stationaryissuance(model, xᶜ, tail.a, tail.steady[3])
    allocation = issuanceallocation(model, SA.setindex(u, m, 4), tail.a)
    r = model.household.r
    integral, ∂m, _ = carboncontinuation(m, allocation.e, r, model.climate, nodes, weights)
    V = allocation.payoff / r + allocation.y * (integral - d(m, model.climate) / r)

    SA.SVector(u[2], u[3], V), allocation.y * ∂m
end

"Permit demand along the continuation, capped at its current constant issuance."
function minimumissuance(model, tail::StationaryIssuance, xᶜ, m)
    _, allocation = stationaryissuance(model, xᶜ, tail.a, tail.steady[3])
    min(tail.a, allocation.e)
end

function minimumissuance(model, tail::IssuanceContinuation, xᶜ, m)
    if xᶜ >= tail.steady[1]
        return minimumissuance(model, StationaryIssuance(tail.a, tail.steady), xᶜ, m)
    end
    path = issuancepath(model, tail, xᶜ, m)
    emissions(u) = issuanceallocation(model, u, tail.a).e
    required = max(tail.e, emissions(path(0.)))
    tol = 32eps(tail.a)
    if required >= tail.a - tol
        return tail.a
    end

    for (j, u) in enumerate(tail.trace.u)
        if u[1] < xᶜ
            break
        end

        required = max(required, emissions(u))
        if j > 1
            t = (tail.trace.t[j - 1] + tail.trace.t[j]) / 2
            required = max(required, emissions(tail.trace(t)))
        end
        if required >= tail.a - tol
            return tail.a
        end
    end
    min(tail.a, required)
end
