abstract type AbstractEnergyAggregate end

struct AdditiveEnergy <: AbstractEnergyAggregate end

struct CESEnergy{T <: Real} <: AbstractEnergyAggregate
    α::T
    ρ::T
end

function EnergyAggregate(calibration::Calibration)
    α, ρ = calibration.αᵉ, calibration.ρᵉ
    isone(ρ) && α == one(α) / 2 ? AdditiveEnergy() : CESEnergy(α, ρ)
end

energyaggregate(xᵈ, xᶜ, ::AdditiveEnergy) = xᵈ + xᶜ

"Normalisation preserves x=2xᵈ when xᵈ=xᶜ, including the additive limit."
function energyaggregate(xᵈ, xᶜ, energy::CESEnergy)
    α, ρ = energy.α, energy.ρ
    if iszero(ρ)
        return 2 * xᵈ^α * xᶜ^(1 - α)
    end
    if ρ < 0 && (iszero(xᵈ) || iszero(xᶜ))
        return zero(xᵈ + xᶜ)
    end
    2 * (α * xᵈ^ρ + (1 - α) * xᶜ^ρ)^inv(ρ)
end

energymarginals(xᵈ, xᶜ, ::AdditiveEnergy) = SA.SVector(one(xᵈ + xᶜ), one(xᵈ + xᶜ))
energyhessian(xᵈ, xᶜ, ::AdditiveEnergy) = zero(SA.SMatrix{2, 2, typeof(xᵈ + xᶜ)})

function energymarginals(xᵈ, xᶜ, energy::CESEnergy)
    x = energyaggregate(xᵈ, xᶜ, energy)
    if iszero(energy.ρ)
        return SA.SVector(energy.α * x / xᵈ, (1 - energy.α) * x / xᶜ)
    end
    factor = 2 * (x / 2)^(1 - energy.ρ)
    SA.SVector(factor * energy.α * xᵈ^(energy.ρ - 1), factor * (1 - energy.α) * xᶜ^(energy.ρ - 1))
end

function energyhessian(xᵈ, xᶜ, energy::CESEnergy)
    x = energyaggregate(xᵈ, xᶜ, energy)
    gᵈ, gᶜ = energymarginals(xᵈ, xᶜ, energy)
    cross = (1 - energy.ρ) * gᵈ * gᶜ / x
    SA.SMatrix{2, 2}(-(1 - energy.ρ) * gᵈ / xᵈ + (1 - energy.ρ) * gᵈ^2 / x, cross, cross, -(1 - energy.ρ) * gᶜ / xᶜ + (1 - energy.ρ) * gᶜ^2 / x)
end

abstract type AbstractDirtyEnergy{T <: Real} end

struct DirtyEnergy{T <: Real} <: AbstractDirtyEnergy{T}
    kᵈ::T
    γᵈ::T
    η::T
    ζ::T
end

"Dirty production without an intensive abatement margin, the ζ→∞ limit."
struct UnabatedDirtyEnergy{T <: Real} <: AbstractDirtyEnergy{T}
    kᵈ::T
    γᵈ::T
    η::T
end

DirtyEnergy(kᵈ, γᵈ, η, ζ) = DirtyEnergy(promote(kᵈ, γᵈ, η, ζ)...)
UnabatedDirtyEnergy(kᵈ, γᵈ, η) = UnabatedDirtyEnergy(promote(kᵈ, γᵈ, η)...)
DirtyEnergy(calibration::Calibration) = isinf(calibration.ζ) ? UnabatedDirtyEnergy(calibration.kᵈ, calibration.γᵈ, calibration.η) : DirtyEnergy(calibration.kᵈ, calibration.γᵈ, calibration.η, calibration.ζ)

function dirtyoutput(p, expectedtax, de::DirtyEnergy)
    clamp(max((p - de.η * expectedtax) / de.γᵈ, p / (de.γᵈ + de.ζ * de.η^2)), zero(p + expectedtax), de.kᵈ)
end

dirtyoutput(p, expectedtax, de::UnabatedDirtyEnergy) = clamp((p - de.η * expectedtax) / de.γᵈ, zero(p + expectedtax), de.kᵈ)

"Compliance chosen before the levy increment, from its conditional expected rate."
dirtyabatement(expectedtax, xd, de::DirtyEnergy) = clamp(expectedtax / de.ζ, zero(expectedtax + xd), de.η * xd)
dirtyabatement(expectedtax, xd, de::UnabatedDirtyEnergy) = zero(expectedtax + xd)

dirtyemissions(expectedtax, xd, de::AbstractDirtyEnergy) = de.η * xd - dirtyabatement(expectedtax, xd, de)

abatementcost(h, de::DirtyEnergy) = de.ζ * h^2 / 2
abatementcost(h, de::UnabatedDirtyEnergy) = zero(h)
marginalabatementcost(h, de::DirtyEnergy) = de.ζ * h
marginalabatementcost(h, de::UnabatedDirtyEnergy) = zero(h)
abatementresponse(x, de::DirtyEnergy) = x / de.ζ
abatementresponse(x, de::UnabatedDirtyEnergy) = zero(x)

"Positive normalisation of distance to the zero-levy boundary."
taxgap(τ, de::DirtyEnergy) = τ / de.ζ
taxgap(τ, de::UnabatedDirtyEnergy) = τ * de.η^2 / de.γᵈ

"Dirty supply and permit-price derivatives when utilisation and abatement are interior."
function interiorresponses(de::DirtyEnergy)
    denominator = de.γᵈ + de.ζ * de.η^2
    1. / denominator, de.ζ * de.η / denominator, de.ζ * de.η / denominator, -de.ζ * de.γᵈ / denominator
end

interiorresponses(de::UnabatedDirtyEnergy) = (0., 1. / de.η, 1. / de.η, -de.γᵈ / de.η^2)

function dirtyresponses(de::DirtyEnergy, active, capacity)
    χ = capacity ? zero(de.γᵈ) : inv(de.γᵈ + (active ? de.ζ * de.η^2 : zero(de.γᵈ)))
    d = active && !capacity ? de.ζ * de.η * χ : zero(χ)
    τp = d
    τa = !active ? zero(χ) : capacity ? -de.ζ : -de.ζ * de.γᵈ * χ
    χ, d, τp, τa
end

function dirtyresponses(de::UnabatedDirtyEnergy, active, capacity)
    active && return zero(de.γᵈ), inv(de.η), inv(de.η), -de.γᵈ / de.η^2
    capacity ? (zero(de.γᵈ), zero(de.γᵈ), zero(de.γᵈ), zero(de.γᵈ)) : (inv(de.γᵈ), zero(de.γᵈ), zero(de.γᵈ), zero(de.γᵈ))
end

"Conditional mean dirty cash flow, including abatement and avoided permit payments."
function dirtyprofit(p, expectedtax, xd, de::AbstractDirtyEnergy)
    h = dirtyabatement(expectedtax, xd, de)
    dirtyprofit(p, expectedtax, xd, h, de)
end

dirtyprofit(p, expectedtax, xd, h, de::DirtyEnergy) = (p - de.η * expectedtax) * xd - de.γᵈ * xd^2 / 2 + expectedtax * h - abatementcost(h, de)
dirtyprofit(p, expectedtax, xd, h, de::UnabatedDirtyEnergy) = iszero(xd) ? zero(xd) : (p - de.η * expectedtax) * xd - de.γᵈ * xd^2 / 2

"Constant-policy present value of dirty-sector profits."
function dirtyvalue(p, expectedtax, xd, r, de::AbstractDirtyEnergy)
    dirtyprofit(p, expectedtax, xd, de) / r
end

"Select zero permit prices when issuance covers installed capacity."
permitprice(a, p, de::UnabatedDirtyEnergy) = a >= de.η * de.kᵈ ? zero(a + p) : max((p - de.γᵈ * a / de.η) / de.η, zero(a + p))

"Inverse permit demand at a given energy price; zero prices allow excess issuance."
function permitprice(a, p, de::DirtyEnergy)
    max(min(de.ζ * (de.η * p - de.γᵈ * a) / (de.γᵈ + de.ζ * de.η^2), de.ζ * (de.η * de.kᵈ - a)), zero(a + p))
end

abstract type AbstractCleanEnergy{T <: Real} end

struct CleanEnergy{T <: Real} <: AbstractCleanEnergy{T}
    c::T
    ξ::T
end

CleanEnergy(c, ξ) = CleanEnergy(promote(c, ξ)...)
CleanEnergy(calibration::Calibration) = CleanEnergy(calibration.cˣ, calibration.ξˣ)

function cleaninvestment(qᵉ, ce::CleanEnergy)
    max((qᵉ - ce.c) / ce.ξ, 0)
end

"Constant-policy clean marginal investment value."
cleanmarginalvalue(p, investment, r, ce::CleanEnergy) = p / r

"Clean equity cash flow, after installation and adjustment spending."
cleanprofit(p, xᶜ, investment, clean::CleanEnergy) = p * xᶜ - clean.c * investment - clean.ξ * investment^2 / 2
