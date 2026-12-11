abstract type AbstractClimate end

"Cumulative CO₂e in Gt and warming proportional to cumulative emissions."
struct CumulativeClimate{T <: Real} <: AbstractClimate
    γ::T
    β::T
    m₀::T
end

CumulativeClimate(calibration::Calibration) = CumulativeClimate(calibration.γᵀ, calibration.β, calibration.m₀)

"Fraction of undamaged output remaining."
d(m, climate::CumulativeClimate) = exp(-climate.γ * (climate.β * m)^2)

∂ₘd(m, climate::CumulativeClimate) = -2 * climate.γ * climate.β^2 * m * d(m, climate)
