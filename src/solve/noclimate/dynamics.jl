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
function noclimateprice(xᶜ, model::AbstractModel{<:AbstractHousehold, <:CESFirm})
    model.energy isa AdditiveEnergy || throw(ArgumentError("The two-state slack-credit illustration assumes additive energy; use solvenopolicy for CES energy with collateral finance."))
    if xᶜ < 0
        throw(DomainError(xᶜ, "Clean capacity must be non-negative."))
    end

    @unpack household, firm, bank, dirty = model
    if !(firm.ρ < 1) || iszero(firm.ρ)
        throw(DomainError(firm.ρ, "The no-climate reduction requires CES production with ρ < 1 and ρ ≠ 0."))
    end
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
