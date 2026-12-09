abstract type AbstractGovernment{T <: Real} end

struct Government{T <: Real} <: AbstractGovernment{T}
    κᵇ::T
    τ̄::T
    υ::T # Welfare weight on dirty operating costs; γᵈ gives the resource-cost benchmark.
    κτ::T # Private enforcement cost, shared by committed and non-committed governments.
end

struct CostlessGovernment{T <: Real} <: AbstractGovernment{T}
    κᵇ::T
    τ̄::T
    υ::T
    κτ::T
end

Government(κᵇ, τ̄, υ, κτ) = Government(promote(κᵇ, τ̄, υ, κτ)...)

function Government(calibration::Calibration)
    parameters = (calibration.κᵇ, calibration.τ̄, calibration.υ, calibration.κτ)
    iszero(calibration.κτ) ? CostlessGovernment(parameters...) : Government(parameters...)
end

function CostlessGovernment(κᵇ, τ̄, υ)
    parameters = promote(κᵇ, τ̄, υ)
    CostlessGovernment(parameters..., zero(first(parameters)))
end

CostlessGovernment(κᵇ, τ̄, υ, κτ) = CostlessGovernment(κᵇ, τ̄, υ)
CostlessGovernment(calibration::Calibration) = CostlessGovernment(calibration.κᵇ, calibration.τ̄, calibration.υ)

policycost(τ, government::Government) = government.κτ * τ^2 / 2
policycost(τ, government::CostlessGovernment) = zero(τ)
governmentpayoff(welfare, τ, government::AbstractGovernment) = welfare - policycost(τ, government)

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
