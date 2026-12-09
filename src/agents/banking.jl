abstract type AbstractBank{T <: Real} end

struct Bank{T <: Real} <: AbstractBank{T}
    k̄::T
    θ::T
    θᶜ::T
    κₗ::T
    κᵈ::T
    κᶜ::T
    δᴸ::T
end

Bank(k̄, θ, θᶜ, κₗ, κᵈ, κᶜ, δᴸ) = Bank(promote(k̄, θ, θᶜ, κₗ, κᵈ, κᶜ, δᴸ)...)
Bank(calibration::Calibration) = Bank(calibration.k̄, calibration.θ, calibration.θᶜ, calibration.κₗ, calibration.κᵈᵇ, calibration.κᶜᵇ, calibration.δᴸ)

"Share of each sector's value available to support loans after its capital requirement."
collateralweights(bank::Bank) = ((1 - bank.κᵈ) * bank.θ, (1 - bank.κᶜ) * bank.θᶜ)

function collateral(bank::Bank, vᵈ, vᶜ)
    wd, wc = collateralweights(bank)
    wd * vᵈ + wc * vᶜ
end

"Maximum lending supported by usable energy equity after meeting capital requirements."
lendinglimit(b, bank::Bank) = (bank.k̄ + b) / bank.κₗ
lendinglimit(vᵈ, vᶜ, bank::Bank) = lendinglimit(collateral(bank, vᵈ, vᶜ), bank)
