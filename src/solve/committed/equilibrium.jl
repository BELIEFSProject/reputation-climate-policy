## Static equilibrium

struct CommittedGeometry{T}
    n::T
    p::T
    x::T
    y::T
    nz::T
    nv::T
    pz::T
    pv::T
    xz::T
    xv::T
    yz::T
    yv::T
    nvᶜ::T
    pvᶜ::T
    xvᶜ::T
    yvᶜ::T
    creditgap::T
end

struct CommittedAllocation{T}
    z::T
    n::T
    ω::T
    p::T
    pᵈ::T
    pᶜ::T
    x::T
    xᵈ::T
    xᶜ::T
    y::T
    L::T
    L̄::T
    μ::T
    vᵈ::T
    vᶜ::T
    q::T
    a::T
    τ::T
    h::T
    e::T
    investment::T
    welfare::T
    payoff::T
    profit::T
end

"Find a positive equilibrium root in log z; Roots searches and bisects any bracket found."
function committedroot(residual, context; upper=1.0)
    logarithmicresidual = @closure z -> residual(exp(z))
    z = try
        # Keep the callback type concrete when initialising the hybrid Roots solve.
        problem = Roots.ZeroProblem(logarithmicresidual, log(float(upper)))
        exp(Roots.solve!(Roots.init(problem, Roots.Order1(), Roots.Bisection())))
    catch exception
        if !(exception isa Roots.ConvergenceFailed)
            rethrow()
        end
        throw(DomainError(context, "Roots could not find a positive static-equilibrium root."))
    end
    oftype(float(upper), z)
end

function committedgeometry(model::AbstractModel, z, vᵈ, vᶜ; creditbranch=:auto)
    @unpack household, firm, bank = model
    ϕ = inversefrisch(household)
    L̄ = lendinglimit(vᵈ, vᶜ, bank)
    fz = f(z, firm)
    constrained = constrainedlabour(z, L̄, household, firm, bank.δᴸ)
    unconstrained = unconstrainedlabour(z, household, firm, household.r, bank.δᴸ)
    n = min(constrained, unconstrained)
    share = firm.α * z^firm.ρ / fz
    binding = creditbranch === :binding || (creditbranch === :auto && constrained <= unconstrained)
    nz = binding ? -firm.ρ * share * n / ((1 + ϕ) * z) : (1 - firm.ρ) * share * n / (ϕ * z)
    nv = binding ? n * (1 - bank.κᵈ) * bank.θ / ((1 + ϕ) * bank.κₗ * L̄) : zero(n)
    nvᶜ = binding ? n * (1 - bank.κᶜ) * bank.θᶜ / ((1 + ϕ) * bank.κₗ * L̄) : zero(n)
    p = energyprice(z, n, household, firm)
    output = y(n, z, firm)
    pz, pv = p * (ϕ * nz / n + (firm.ρ - 1) / z), p * ϕ * nv / n
    xz, xv = n + z * nz, z * nv
    yz, yv = output * (nz / n + share / z), output * nv / n
    pvᶜ, xvᶜ, yvᶜ = p * ϕ * nvᶜ / n, z * nvᶜ, output * nvᶜ / n
    T = promote_type(typeof(n), typeof(p), typeof(output), typeof(vᵈ), typeof(vᶜ))

    CommittedGeometry{T}(n, p, z * n, output, nz, nv, pz, pv, xz, xv, yz, yv, nvᶜ, pvᶜ, xvᶜ, yvᶜ, log(unconstrained / constrained))
end

function committedallocationat(model, xᶜ, vᵈ, vᶜ, q, z, τ; geometry=committedgeometry(model, z, vᵈ, vᶜ), xᵈ=dirtyoutput(geometry.p, τ, model.dirty), h=dirtyabatement(τ, xᵈ, model.dirty), a=iszero(τ) ? model.dirty.η * model.dirty.kᵈ : model.dirty.η * xᵈ - h)
    @unpack household, firm, bank, dirty, clean = model
    investment = cleaninvestment(q, clean)
    welfare = w(geometry.n, xᵈ, h, investment, xᶜ, geometry.y, household, dirty, clean, model.government, model.climate.γ)
    pᵈ, pᶜ = geometry.p .* energymarginals(xᵈ, xᶜ, model.energy)
    profit = (pᵈ - dirty.η * τ) * xᵈ - dirty.γᵈ * xᵈ^2 / 2 + τ * h - dirty.ζ * h^2 / 2
    payoff = governmentpayoff(welfare, τ, model.government)
    ω = wage(z, geometry.n, household)
    L = liquidity(z, geometry.n, household, firm, bank.δᴸ)
    μ = max(shadowcost(z, geometry.n, household, firm, bank.δᴸ, household.r), zero(q))
    T = promote_type(typeof(geometry.p), typeof(welfare), typeof(xᶜ), typeof(vᵈ), typeof(vᶜ), typeof(q), typeof(a), typeof(τ))

    CommittedAllocation{T}(z, geometry.n, ω, geometry.p, pᵈ, pᶜ, geometry.x, xᵈ, xᶜ, geometry.y, L, lendinglimit(vᵈ, vᶜ, bank), μ, vᵈ, vᶜ, q, a, τ, h, dirty.η * xᵈ - h, investment, welfare, payoff, profit)
end

"Clear the intratemporal markets for a given expected levy and private valuations."
function committedtaxallocation(model, xᶜ, vᵈ, vᶜ, q, τ)
    residual = @closure z -> begin
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        g.x - xᶜ - dirtyoutput(g.p, τ, model.dirty)
    end
    z = committedroot(residual, (:allocation, xᶜ, vᵈ, vᶜ, τ))
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, z, τ)
end

"Clear energy markets at fixed permit issuance; the levy adjusts with the energy price."
function committedallocation(model, xᶜ, vᵈ, vᶜ, q, a)
    residual = @closure z -> begin
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        g.x - xᶜ - dirtyoutput(g.p, permitprice(a, g.p, model.dirty), model.dirty)
    end
    z = committedroot(residual, (:issuance, xᶜ, vᵈ, vᶜ, a))
    geometry = committedgeometry(model, z, vᵈ, vᶜ)
    τ = permitprice(a, geometry.p, model.dirty)
    committedallocationat(model, xᶜ, vᵈ, vᶜ, q, z, τ; geometry, a)
end

"Stationary reference for the initial guess, at p=rc."
function committedstationary(model::AbstractModel, τ)
    r = model.household.r
    q = model.clean.c
    p = r * q
    xᵈ = dirtyoutput(p, τ, model.dirty)
    vᵈ = dirtyprofit(p, τ, xᵈ, model.dirty) / r
    residual = @closure z -> begin
        local n = pricelabour(z, p, model)
        local vᶜ = q * max(z * n - xᵈ, zero(q))
        committedgeometry(model, z, vᵈ, vᶜ).p - p
    end
    z = committedroot(residual, (:stationary, τ))
    n = pricelabour(z, p, model)
    vᶜ = q * (z * n - xᵈ)
    if !(vᶜ > 0)
        error("The stationary reference requires positive clean capacity.")
    end
    geometry = committedgeometry(model, z, vᵈ, vᶜ)

    committedallocationat(model, geometry.x - xᵈ, vᵈ, vᶜ, q, z, τ; geometry)
end

## Policy and fixed-issuance derivatives

"Government payoff, clean price and dirty profit gradients, ordered as (xᶜ,vᵈ,vᶜ,a)."
function committedderivatives(model, allocation, λq, λvᵈ; creditbranch=:auto, dirtybranch=:auto)
    @unpack household, dirty = model
    margin = allocation.pᵈ - dirty.η * allocation.τ
    roundoff = 64 * eps(one(float(margin)))
    geometry = committedgeometry(model, allocation.z, allocation.vᵈ, allocation.vᶜ)
    creditkink = abs(geometry.creditgap) <= roundoff
    active = allocation.a <= allocation.e + roundoff * max(one(margin), abs(allocation.a))
    capacitykink = abs(margin - dirty.γᵈ * dirty.kᵈ) <= roundoff * max(one(margin), abs(margin))
    boundary = allocation.a <= roundoff || allocation.a >= dirty.η * dirty.kᵈ - roundoff

    function derivatives(creditbranch, dirtybranch)
        g = committedgeometry(model, allocation.z, allocation.vᵈ, allocation.vᶜ; creditbranch)
        capacity = dirtybranch === :capacity || (dirtybranch === :auto && allocation.xᵈ >= dirty.kᵈ)
        χ = capacity ? zero(margin) : inv(dirty.γᵈ + (active ? dirty.ζ * dirty.η^2 : zero(margin)))
        issuancesupply = active && !capacity ? dirty.ζ * dirty.η * χ : zero(margin)
        τp = active && !capacity ? dirty.ζ * dirty.η * χ : zero(margin)
        τa = !active ? zero(margin) : capacity ? -dirty.ζ : -dirty.ζ * dirty.γᵈ * χ
        gᵈ, gᶜ = energymarginals(allocation.xᵈ, allocation.xᶜ, model.energy)
        hessian = energyhessian(allocation.xᵈ, allocation.xᶜ, model.energy)
        jacobian = SA.SMatrix{2, 2}(g.xz, -χ * gᵈ * g.pz, -gᵈ, one(margin) - χ * g.p * hessian[1, 1])
        forcing = SA.SMatrix{2, 4}(gᶜ, χ * g.p * hessian[1, 2], -g.xv, χ * gᵈ * g.pv, -g.xvᶜ, χ * gᵈ * g.pvᶜ, zero(margin), issuancesupply)
        responses = jacobian \ forcing
        ∂z, ∂xᵈ = SA.SVector{4}(responses[1, :]), SA.SVector{4}(responses[2, :])
        ∂n = g.nz * ∂z + SA.SVector(zero(margin), g.nv, g.nvᶜ, zero(margin))
        ∂p = g.pz * ∂z + SA.SVector(zero(margin), g.pv, g.pvᶜ, zero(margin))
        capacitydirection = SA.SVector(one(margin), zero(margin), zero(margin), zero(margin))
        ∂pᵈ = gᵈ * ∂p + g.p * (hessian[1, 1] * ∂xᵈ + hessian[1, 2] * capacitydirection)
        ∂pᶜ = gᶜ * ∂p + g.p * (hessian[2, 1] * ∂xᵈ + hessian[2, 2] * capacitydirection)
        direction = SA.SVector(zero(margin), zero(margin), zero(margin), one(margin))
        ∂τ = τp * ∂pᵈ + τa * direction
        ∂h = active ? dirty.η * ∂xᵈ - direction : zero(direction)
        ∂e = dirty.η * ∂xᵈ - ∂h
        ∂y = g.yz * ∂z + SA.SVector(zero(margin), g.yv, g.yvᶜ, zero(margin))
        ∂w = (1 - model.climate.γ * allocation.e) * ∂y - household.ν * allocation.n^inversefrisch(household) * ∂n - model.government.υ * allocation.xᵈ * ∂xᵈ - dirty.ζ * allocation.h * ∂h - model.climate.γ * allocation.y * ∂e - model.government.κτ * allocation.τ * ∂τ
        ∂π = allocation.xᵈ * ∂pᵈ - allocation.e * ∂τ
        ∂w, ∂pᶜ, ∂π
    end

    selected = derivatives(creditbranch, dirtybranch)
    if creditbranch !== :auto || dirtybranch !== :auto || (!creditkink && !capacitykink)
        return selected
    end

    # At a maximising kink, combine limiting gradients to make the issuance derivative zero.
    slope(d) = d[1][4] - λq * d[2][4] - λvᵈ * d[3][4]
    creditbranches = creditkink ? (boundary ? (:slack,) : (:slack, :binding)) : (:auto,)
    dirtybranches = capacitykink ? (boundary ? (:auto,) : (:interior, :capacity)) : (:auto,)
    selected = derivatives(first(creditbranches), first(dirtybranches))
    left, right = selected, selected
    for creditbranch in creditbranches, dirtybranch in dirtybranches
        candidate = derivatives(creditbranch, dirtybranch)
        if abs(slope(candidate)) < abs(slope(selected))
            selected = candidate
        end
        if slope(candidate) < slope(left)
            left = candidate
        end
        if slope(candidate) > slope(right)
            right = candidate
        end
    end
    if !boundary && slope(left) < 0 < slope(right)
        weight = slope(right) / (slope(right) - slope(left))
        selected = map((l, r) -> weight * l + (1 - weight) * r, left, right)
    end
    selected
end

"Choose issuance through the equivalent allocation root and compare bounds and credit/capacity corners."
function committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ; zguess=one(xᶜ))
    xᶜ = max(xᶜ, eps(one(float(xᶜ))))
    vᵈ = max(vᵈ, zero(vᵈ))
    vᶜ = max(vᶜ, zero(vᶜ))
    pricecostate = λq + xᶜ * λvᶜ
    @unpack household, dirty = model
    untaxed = @closure z -> begin
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        g.x - xᶜ - dirtyoutput(g.p, zero(q), dirty)
    end
    upper = committedroot(untaxed, (:untaxed, xᶜ, vᵈ))
    abated = @closure z -> begin
        local g = committedgeometry(model, z, vᵈ, vᶜ)
        g.x - xᶜ - min(g.p / (dirty.γᵈ + dirty.ζ * dirty.η^2), dirty.kᵈ)
    end
    lower = min(committedroot(abated, (:abatement, xᶜ, vᵈ); upper), upper)

    residual = @closure z -> begin
        local ratio = clamp(z, lower, upper)
        local g = committedgeometry(model, ratio, vᵈ, vᶜ)
        local xᵈ = g.x - xᶜ
        local τ = (g.p - dirty.γᵈ * xᵈ) / dirty.η
        local h = τ / dirty.ζ
        local e = dirty.η * xᵈ - h
        local τz = (g.pz - dirty.γᵈ * g.xz) / dirty.η
        slope = -household.ν * g.n^inversefrisch(household) * g.nz + (1 - model.climate.γ * e) * g.yz - (model.government.υ * xᵈ + model.climate.γ * dirty.η * g.y + λvᵈ * dirty.γᵈ * xᵈ) * g.xz + (model.climate.γ * g.y - (1 + λvᵈ) * τ) * τz / dirty.ζ - pricecostate * g.pz - model.government.κτ * τ * τz
        z - clamp(ratio + slope, lower, upper)
    end
    z = if lower == upper
        lower
    else
        try
            Roots.find_zero(residual, clamp(zguess, lower, upper), Roots.Order0())
        catch exception
            if !(exception isa Roots.ConvergenceFailed)
                rethrow()
            end
            Roots.find_zero(residual, (lower, upper), Roots.Brent())
        end
    end
    z = clamp(oftype(upper, z), lower, upper)
    candidate = @closure ratio -> begin
        local g = committedgeometry(model, ratio, vᵈ, vᶜ)
        local xᵈ = clamp(g.x - xᶜ, zero(q), dirty.kᵈ)
        local τ = clamp((g.p - dirty.γᵈ * xᵈ) / dirty.η, zero(q), dirty.ζ * dirty.η * xᵈ)
        committedallocationat(model, xᶜ, vᵈ, vᶜ, q, ratio, τ; geometry=g)
    end
    value = @closure a -> a.payoff - pricecostate * a.pᶜ - λvᵈ * a.profit
    allocation = candidate(z)
    for ratio in (lower, upper)
        boundary = candidate(ratio)
        if value(boundary) > value(allocation)
            allocation = boundary
        end
    end
    leftgap = committedgeometry(model, lower, vᵈ, vᶜ).creditgap
    rightgap = committedgeometry(model, upper, vᵈ, vᶜ).creditgap
    if signbit(leftgap) != signbit(rightgap)
        creditratio = oftype(upper, Roots.find_zero(z -> committedgeometry(model, z, vᵈ, vᶜ).creditgap, (lower, upper), Roots.Brent()))
        corner = candidate(creditratio)
        if value(corner) > value(allocation)
            allocation = corner
        end
    end
    g = committedgeometry(model, upper, vᵈ, vᶜ)
    if g.x - xᶜ >= dirty.kᵈ - 64eps(one(q)) * max(one(q), dirty.kᵈ)
        taxtop = clamp((g.p - dirty.γᵈ * dirty.kᵈ) / dirty.η, zero(q), dirty.ζ * dirty.η * dirty.kᵈ)
        curvature = 1 + λvᵈ + model.government.κτ * dirty.ζ
        vertex = curvature > 0 ? clamp((model.climate.γ * g.y + λvᵈ * dirty.ζ * dirty.η * dirty.kᵈ) / curvature, zero(q), taxtop) : zero(q)
        for a in (dirty.η * dirty.kᵈ, dirty.η * dirty.kᵈ - vertex / dirty.ζ, dirty.η * dirty.kᵈ - taxtop / dirty.ζ)
            τ = permitprice(a, g.p, dirty)
            capacity = committedallocationat(model, xᶜ, vᵈ, vᶜ, q, upper, τ; geometry=g, a)
            if value(capacity) > value(allocation)
                allocation = capacity
            end
        end
    end
    ∂w, ∂p, ∂π = committedderivatives(model, allocation, pricecostate, λvᵈ)

    allocation, ∂w, ∂p, ∂π
end

## Stationary tail with interior dirty utilisation

"Stationary tail at p=rq; return gradients of f=vᵈ-πd/r, g=w/r and τ in (xᶜ,vᵈ,q)."
function committedtail(model, xᶜ, vᵈ, q)
    r = model.household.r
    xᶜ = max(xᶜ, eps(one(float(xᶜ))))
    vᵈ = max(vᵈ, zero(vᵈ))
    q = max(q, eps(one(float(q))))
    if model.firm.ρ < 0
        maximumprice = model.firm.A * model.firm.α^inv(model.firm.ρ) / (1 + r * model.bank.δᴸ)
        if r * q >= maximumprice
            throw(DomainError((q, r * q, maximumprice), "The stationary tail price rq exceeds the CES price range; no positive input ratio exists."))
        end
    end
    vᶜ = q * xᶜ
    residual = @closure z -> committedgeometry(model, z, vᵈ, vᶜ).p - r * q
    z = committedroot(residual, (:tail, xᶜ, vᵈ, q))
    geometry = committedgeometry(model, z, vᵈ, vᶜ)
    xᵈ = geometry.x - xᶜ
    τ = (geometry.p - model.dirty.γᵈ * xᵈ) / model.dirty.η
    # Extend the interior tail smoothly to infeasible trial points; validate after the solve.
    h = τ / model.dirty.ζ
    allocation = committedallocationat(model, xᶜ, vᵈ, vᶜ, min(q, model.clean.c), z, τ; geometry, xᵈ, h, a=model.dirty.η * xᵈ - h)
    ∂vᶜ = SA.SVector(q, zero(q), xᶜ)
    ∂z = (SA.SVector(zero(q), -geometry.pv, r) - geometry.pvᶜ * ∂vᶜ) / geometry.pz
    ∂n = geometry.nz * ∂z + SA.SVector(zero(q), geometry.nv, zero(q)) + geometry.nvᶜ * ∂vᶜ
    ∂p = SA.SVector(zero(q), zero(q), r)
    ∂xᵈ = geometry.xz * ∂z + SA.SVector(-one(q), geometry.xv, zero(q)) + geometry.xvᶜ * ∂vᶜ
    ∂τ = (∂p - model.dirty.γᵈ * ∂xᵈ) / model.dirty.η
    ∂h = ∂τ / model.dirty.ζ
    ∂e = model.dirty.η * ∂xᵈ - ∂h
    ∂y = geometry.yz * ∂z + SA.SVector(zero(q), geometry.yv, zero(q)) + geometry.yvᶜ * ∂vᶜ
    ∂w = (1 - model.climate.γ * allocation.e) * ∂y - model.household.ν * geometry.n^inversefrisch(model.household) * ∂n - model.government.υ * xᵈ * ∂xᵈ - model.dirty.ζ * h * ∂h - model.climate.γ * geometry.y * ∂e - model.government.κτ * τ * ∂τ
    ∂f = SA.SVector(zero(q), one(q), zero(q)) - (xᵈ * ∂p - allocation.e * ∂τ) / r

    allocation, ∂f, ∂w / r, ∂τ
end

committedcomplementarity(a, b) = hypot(a, b) - a - b
