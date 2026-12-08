"Labour allowed by the working-capital limit."
function constrainedlabour(z, L̄, household::AbstractHousehold, firm::AbstractFirm, δᴸ)
    ((1 - firm.α) * L̄ / (δᴸ * household.ν * f(z, firm)))^inv(1 + inversefrisch(household))
end

function constrainedlabour(z, L̄, household::LinearHousehold, firm::AbstractFirm, δᴸ)
    sqrt((1 - firm.α) * L̄ / (δᴸ * household.ν * f(z, firm)))
end

"Constrained and unconstrained labour supply at energy-labour ratio `z`."
function labour(z, L̄, household::AbstractHousehold, firm::AbstractFirm, δᴸ, r)
    constrained = constrainedlabour(z, L̄, household, firm, δᴸ)
    unconstrained = unconstrainedlabour(z, household, firm, r, δᴸ)
    
    return min(constrained, unconstrained)
end

"Wage at cleared labour supply."
wage(z, n, household::AbstractHousehold) = household.ν * n^inversefrisch(household)

wage(z, n, household::LinearHousehold) = household.ν * n

"Energy price at a given energy-labour ratio."
function energyprice(z, n, household::AbstractHousehold, firm::CESFirm)
    firm.α / (1 - firm.α) * household.ν * n^inversefrisch(household) * z^(firm.ρ - 1)
end

energyprice(z, n, household::LinearHousehold, firm::CESFirm) = firm.α / (1 - firm.α) * household.ν * n * z^(firm.ρ - 1)

"CES input ratio at a given energy price p and total energy x."
inputratio(p, x, household::AbstractHousehold, firm::CESFirm) = (firm.α / (1 - firm.α) * household.ν * x^inversefrisch(household) / p)^inv(1 + inversefrisch(household) - firm.ρ)

inputratio(p, x, household::LinearHousehold, firm::CESFirm) = (firm.α / (1 - firm.α) * household.ν * x / p)^inv(2 - firm.ρ)

function energyprice(z, n, household::AbstractHousehold, firm::CobbDouglasFirm)
    firm.α / (1 - firm.α) * household.ν * n^inversefrisch(household) / z
end

function energyprice(z, n, household::AbstractHousehold, firm::LeontiefFirm)
    error("The Leontief energy price is not defined by an interior input ratio.")
end

"Total energy demand."
energydemand(z, n) = z * n

"Working capital required by a firm."
liquidity(n, x, ω, p, δᴸ) = δᴸ * (ω * n + p * x)

"Working capital expressed using equilibrium wages."
liquidity(z, n, household::AbstractHousehold, firm::AbstractFirm, δᴸ) = δᴸ * household.ν * n^(1 + inversefrisch(household)) * f(z, firm) / (1 - firm.α)

"Shadow cost of the borrowing constraint."
function shadowcost(z, n, household::LinearHousehold, firm::AbstractFirm, δᴸ, r)
    firm.A * (1 - firm.α) * f(z, firm)^((1 - firm.ρ) / firm.ρ) / (δᴸ * household.ν * n) - r - inv(δᴸ)
end

function shadowcost(z, n, household::Household, firm::AbstractFirm, δᴸ, r)
    firm.A * (1 - firm.α) * f(z, firm)^((1 - firm.ρ) / firm.ρ) / (δᴸ * household.ν * n^household.ϕ) - r - inv(δᴸ)
end

"Dirty energy market supply."
function dirtyoutput(z, n, p, expectedtax, household::AbstractHousehold, firm::AbstractFirm, dirty::AbstractDirtyEnergy)
    p = energyprice(z, n, household, firm)
    dirtyoutput(p, expectedtax, dirty)
end

"Dirty energy market supply computed from the equilibrium energy price."
dirtysupply(z, n, expectedtax, household, firm, dirty) = dirtyoutput(energyprice(z, n, household, firm), expectedtax, dirty)

"Energy-market-clearing residual."
energymarketresidual(z, n, xc, expectedtax, household, firm, dirty) = energydemand(z, n) - xc - dirtysupply(z, n, expectedtax, household, firm, dirty)

"Government welfare flow in the general-equilibrium model."
function w(n, xd, h, investment, xc, y, household::AbstractHousehold, dirty::AbstractDirtyEnergy, clean::CleanEnergy, government::AbstractGovernment, γ)
    νcost = v(n, household)
    y * (1 - γ * (dirty.η * xd - h)) - νcost - government.υ * xd^2 / 2 - clean.c * investment - clean.ξ * investment^2 / 2 - abatementcost(h, dirty)
end

function w(n, xd, h, investment, xc, y, household::AbstractHousehold, dirty::AbstractDirtyEnergy, clean::CleanEnergy, government::AbstractGovernment, climate::AbstractClimate, sᶜ)
    damage = first(damages(dirty.η * xd - h, sᶜ, climate))
    y * (1 - damage) - v(n, household) - government.υ * xd^2 / 2 - clean.c * investment - clean.ξ * investment^2 / 2 - abatementcost(h, dirty)
end
