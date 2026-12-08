abstract type AbstractClimate end

struct Climate{T <: Real} <: AbstractClimate
    γ::T
end

"Cumulative CO₂ without a temperature lag; β includes the conversion from model emissions to warming."
struct CumulativeClimate{T <: Real} <: AbstractClimate
    γ::T
    β::T
    sᶜ₀::T
end

CumulativeClimate(calibration::Calibration) = CumulativeClimate(calibration.γᵀ, calibration.β, calibration.sᶜ₀)

d(sᶜ, climate::CumulativeClimate) = -expm1(-climate.γ * (climate.β * sᶜ)^2 / 2)

"Damage fraction and its derivatives in current emissions and cumulative emissions."
damages(e, sᶜ, climate::Climate) = (d(e, climate), climate.γ, 0.)
damages(e, sᶜ, climate::CumulativeClimate) = (d(sᶜ, climate), 0., climate.γ * climate.β^2 * sᶜ * exp(-climate.γ * (climate.β * sᶜ)^2 / 2))

Climate(calibration::Calibration) = Climate(calibration.γ)


function d(e, climate::Climate)
    climate.γ * e
end
