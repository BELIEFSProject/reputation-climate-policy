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

"Total bank equity, including fixed ownership shares in both energy sectors."
bankequity(vᵈ, vᶜ, bank::Bank) = bank.k̄ + bank.θ * vᵈ + bank.θᶜ * vᶜ

"Minimum equity requirement for loans and energy equity."
liquidityrequirement(L, vᵈ, vᶜ, bank::Bank) = bank.κₗ * L + bank.κᵈ * bank.θ * vᵈ + bank.κᶜ * bank.θᶜ * vᶜ

"Maximum lending supported by the two energy valuations."
lendinglimit(vᵈ, vᶜ, bank::Bank) = (bank.k̄ + (1 - bank.κᵈ) * bank.θ * vᵈ + (1 - bank.κᶜ) * bank.θᶜ * vᶜ) / bank.κₗ
