struct Government{T <: Real}
    κᵇ::T
    τ̄::T
    υ::T # Welfare weight on dirty operating costs; γᵈ gives the resource-cost benchmark.
    κτ::T # Private enforcement cost, shared by committed and non-committed governments.
end

function Government(; calibration = Calibration(), κᵇ = calibration.κᵇ, τ̄ = calibration.τ̄, υ = calibration.υ, κτ = calibration.κτ)
    κτ >= 0 || throw(ArgumentError("The implementation-cost coefficient must be non-negative."))
    Government(promote(κᵇ, τ̄, υ, κτ)...)
end

Government(calibration::Calibration; kwargs...) =
    Government(; calibration, kwargs...)

policycost(τ, government::Government) = government.κτ * τ^2 / 2
governmentpayoff(welfare, τ, government::Government) = welfare - policycost(τ, government)

"Interior first-order condition with the public filter fixed during a hidden deviation."
function noncommittedlevy(φ, τᶜ, ∂φu, government::Government, signal::Signal)
    if iszero(τᶜ) || ∂φu <= 0 || iszero(φ) || isone(φ)
        return zero(τᶜ + ∂φu)
    end
    weight = φ * (1 - φ) * (signal.ϵ / signal.σ)^2 * ∂φu
    weight * τᶜ / (government.κτ + weight)
end

"Firms' expected tax under public belief `φ`."
expectedtax(τᶜ, τⁿᶜ, φ) = φ * τᶜ + (1 - φ) * τⁿᶜ

"Diffusion coefficient for posterior beliefs."
function beliefdiffusion(φ, τᶜ, τⁿᶜ, signal::Signal)
    φ * (1 - φ) * signal.ϵ / signal.σ * (τᶜ - τⁿᶜ)
end

"Drift of posterior beliefs under a hidden policy."
function beliefdrift(τ̂, expectedtax, σφ, signal::Signal)
    signal.ϵ / signal.σ * σφ * (τ̂ - expectedtax)
end
