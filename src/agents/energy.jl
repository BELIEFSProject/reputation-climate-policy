abstract type AbstractEnergyAggregate end

struct AdditiveEnergy <: AbstractEnergyAggregate end

struct CESEnergy{T <: Real} <: AbstractEnergyAggregate
    α::T
    ρ::T
end

function EnergyAggregate(calibration::Calibration)
    α, ρ = calibration.αᵉ, calibration.ρᵉ
    if !(0 < α < 1 && ρ <= 1)
        throw(ArgumentError("Require 0<αᵉ<1 and ρᵉ≤1 for the energy CES."))
    end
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

function DirtyEnergy(; calibration = Calibration(), kᵈ = calibration.kᵈ, γᵈ = calibration.γᵈ, η = calibration.η, ζ = calibration.ζ)
    return DirtyEnergy(promote(kᵈ, γᵈ, η, ζ)...)
end

DirtyEnergy(calibration::Calibration; kwargs...) =
    DirtyEnergy(; calibration, kwargs...)

function dirtyoutput(p, expectedtax, de::DirtyEnergy)
    clamp(max((p - de.η * expectedtax) / de.γᵈ, p / (de.γᵈ + de.ζ * de.η^2)), zero(p + expectedtax), de.kᵈ)
end

"Compliance chosen before the levy increment, from its conditional expected rate."
dirtyabatement(expectedtax, xd, de::DirtyEnergy) = clamp(expectedtax / de.ζ, zero(expectedtax + xd), de.η * xd)

dirtyemissions(expectedtax, xd, de::DirtyEnergy) = de.η * xd - dirtyabatement(expectedtax, xd, de)

"Conditional mean dirty cash flow, including abatement and avoided permit payments."
function dirtyprofit(p, expectedtax, xd, de::DirtyEnergy)
    h = dirtyabatement(expectedtax, xd, de)
    (p - de.η * expectedtax) * xd - de.γᵈ * xd^2 / 2 + expectedtax * h - de.ζ * h^2 / 2
end

"Constant-policy present value of dirty-sector profits."
function dirtyvalue(p, expectedtax, xd, r, de::DirtyEnergy)
    dirtyprofit(p, expectedtax, xd, de) / r
end

"Inverse permit demand at a given energy price; zero prices allow excess issuance."
function permitprice(a, p, de::DirtyEnergy)
    if a < 0
        throw(DomainError(a, "Permit issuance must be non-negative."))
    end
    max(min(de.ζ * (de.η * p - de.γᵈ * a) / (de.γᵈ + de.ζ * de.η^2), de.ζ * (de.η * de.kᵈ - a)), zero(a + p))
end

abstract type AbstractCleanEnergy{T <: Real} end

struct CleanEnergy{T <: Real} <: AbstractCleanEnergy{T}
    c::T
    ξ::T
end

function CleanEnergy(; calibration = Calibration(),
                     c = calibration.cˣ,
                     ξ = calibration.ξˣ)
    return CleanEnergy(promote(c, ξ)...)
end

CleanEnergy(calibration::Calibration; kwargs...) =
    CleanEnergy(; calibration, kwargs...)

function cleaninvestment(qᵉ, ce::CleanEnergy)
    max((qᵉ - ce.c) / ce.ξ, 0)
end

"Constant-policy clean marginal investment value."
cleanmarginalvalue(p, investment, r, ce::CleanEnergy) = p / r

"Clean equity cash flow, after installation and adjustment spending."
cleanprofit(p, xᶜ, investment, clean::CleanEnergy) = p * xᶜ - clean.c * investment - clean.ξ * investment^2 / 2
