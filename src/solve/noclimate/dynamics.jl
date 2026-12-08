"Energy-market residual at zero permit prices and slack credit."
function noclimateresidual(z, xᶜ, model::AbstractModel{<:AbstractHousehold, <:CESFirm})
    @unpack household, firm, bank, dirty = model
    n = unconstrainedlabour(z, household, firm, household.r, bank.δᴸ)
    return energymarketresidual(z, n, xᶜ, 0, household, firm, dirty)
end

function noclimateresidual(z, (xᶜ, model))
    noclimateresidual(z, xᶜ, model)
end

"Clear energy markets at clean capacity xᶜ, assuming slack credit and no policy."
function noclimateprice(xᶜ, model::AbstractModel{<:AbstractHousehold, <:CESFirm, AdditiveEnergy})
    @unpack household, firm, bank, dirty = model
    residual = Base.Fix2(noclimateresidual, (xᶜ, model))
    n = unconstrainedlabour(1, household, firm, household.r, bank.δᴸ)
    p = energyprice(1, n, household, firm)
    xᵈ = dirtyoutput(p, 0, dirty)

    # Bounds use allocations at z=1; z=0 makes CES prices singular when ρ<0.
    lower = min(1, (xᶜ + xᵈ) / (2n))
    upper = max(1, (xᶜ + dirty.kᵈ) / n)

    z = Roots.find_zero(residual, (lower, upper), Roots.Bisection())
    n = unconstrainedlabour(z, household, firm, household.r, bank.δᴸ)
    
    return energyprice(z, n, household, firm)
end

"Calendar-time drift for (xᶜ,q), with no policy and slack credit."
function dynamics(u::SA.StaticVector{2}, model::AbstractModel{<:AbstractHousehold, <:CESFirm})
    xᶜ, q = u
    # Extend trial stages below zero so the callback can locate the boundary.
    p = noclimateprice(max(xᶜ, zero(xᶜ)), model)
    SA.SVector(cleaninvestment(q, model.clean), model.household.r * q - p)
end
function dynamics(u::SA.StaticVector{2}, model::AbstractModel{<:AbstractHousehold, <:CESFirm}, t)
    dynamics(u, model)
end


function dynamics!(du::AbstractVector, u::AbstractVector, model::AbstractModel{<:AbstractHousehold, <:CESFirm}, t)
    copyto!(du, dynamics(SA.SVector{2}(u), model, t))
    nothing
end

noclimatedomain(u, t, integrator) = min(u[1], u[2])

function noclimateinitialise(callback, u, t, integrator)
    if min(u[1], u[2]) < 0
        SciMLBase.terminate!(integrator)
    end
    nothing
end

"Stop at xᶜ=0 or q=0 in either time direction; also stop initially outside the domain."
noclimatecallback() = SciMLBase.ContinuousCallback(noclimatedomain, SciMLBase.terminate!, SciMLBase.terminate!; initialize=noclimateinitialise, abstol=0)

"Zero-investment reference at p=rc, retaining the dirty-capacity constraint."
function noclimatesteady(model::AbstractModel{<:AbstractHousehold, <:CESFirm, AdditiveEnergy})
    household, firm, bank, clean = model.household, model.firm, model.bank, model.clean
    p = household.r * clean.c
    z = ((((1 + household.r * bank.δᴸ) * p / (firm.A * firm.α))^(firm.ρ / (1 - firm.ρ)) - firm.α) / (1 - firm.α))^(-1 / firm.ρ)
    n̄ = unconstrainedlabour(z, household, firm, household.r, bank.δᴸ)
    SA.SVector(z * n̄ - dirtyoutput(p, 0., model.dirty), clean.c)
end

"Trace the stable branch back to inherited capacity; return (path, initial time, steady state)."
function solvenoclimate(model::AbstractModel{<:AbstractHousehold, <:CESFirm, AdditiveEnergy}, xᶜ₀; horizon=10_000., displacement=1e-6, tolerance=1e-9)
    steady = noclimatesteady(model)
    if xᶜ₀ >= steady[1]
        steady = SA.SVector(xᶜ₀, noclimateprice(xᶜ₀, model) / model.household.r)
        return Base.Returns(steady), 0., steady
    end
    household, firm, bank = model.household, model.firm, model.bank
    p = household.r * model.clean.c
    z = ((((1 + household.r * bank.δᴸ) * p / (firm.A * firm.α))^(firm.ρ / (1 - firm.ρ)) - firm.α) / (1 - firm.α))^(-1 / firm.ρ)
    ∂p = ForwardDiff.derivative(z -> energyprice(z, unconstrainedlabour(z, household, firm, household.r, bank.δᴸ), household, firm), z)
    ∂market = ForwardDiff.derivative(Base.Fix2(noclimateresidual, (steady[1], model)), z)
    jacobian = SA.SMatrix{2, 2}(0., -∂p / ∂market, 1 / model.clean.ξ, household.r)
    eigensystem = LA.eigen(jacobian)
    direction = SA.SVector{2}(eigensystem.vectors[:, argmin(eigensystem.values)])
    direction /= -direction[1]
    step = min(displacement * max(steady[1], 1.), (steady[1] - xᶜ₀) / 2)
    initial = steady + step * direction
    callback = SciMLBase.ContinuousCallback((u, t, integrator) -> u[1] - xᶜ₀, SciMLBase.terminate!, SciMLBase.terminate!; abstol=0.)
    trace = ODE.solve(ODE.ODEProblem(dynamics, initial, (0., -horizon), model); callback, abstol=tolerance, reltol=tolerance)
    if !SciMLBase.successful_retcode(trace) || abs(last(trace.u)[1] - xᶜ₀) > tolerance * max(xᶜ₀, 1.)
        error("No-climate stable branch did not reach inherited capacity: retcode=$(trace.retcode), capacity=$(last(trace.u)[1]), target=$(xᶜ₀).")
    end
    trace, last(trace.t), steady
end
