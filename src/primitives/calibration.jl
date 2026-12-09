"Annual calibration adapted from Baldwin et al. (2020); unmatched primitives remain illustrative."
Base.@kwdef struct Calibration{T <: Real}
    taxfactor::T = 1e-3 # USD/tCO₂e to trillion USD/GtCO₂e.
    r::T = 0.04
    ν::T = 0.70
    ϕ::T = 1.0
    A::T = 1.0
    α::T = 0.30 # Illustrative: labour replaces the paper's non-energy output composite.
    ρ::T = 1 - inv(0.46) # Final-output substitution elasticity, Appendix B.1.
    αᵉ::T = 1 - 0.32 # Dirty weight; the paper reports the clean weight ω.
    ρᵉ::T = 1 - inv(5.0) # Illustrative energy substitution elasticity of five.
    γ::T = 0.08
    γᵀ::T = 0.01 # Dietz–Venmans temperature-damage curvature, per squared degree Celsius.
    β::T = 0.01 # Illustrative warming per normalised cumulative-emissions unit.
    sᶜ₀::T = 1.2 / β # Illustrative inherited warming of 1.2 degrees Celsius.
    κτ::T = 0.10 # Private implementation cost κτ*τ²/2, common to both governments.
    τ̄::T = 0.25
    κᵇ::T = 1.0

    ϵ::T = 1.0
    σ::T = 0.38

    # General-equilibrium stranded-assets calibration.
    kᵈ::T = 1.0
    initialcleanratio::T = 0.46 / 3.61
    γᵈ::T = 0.25
    η::T = 1.0
    ζ::T = 0.50 # Quadratic abatement cost; Inf selects a technology with h=0.
    cˣ::T = 3.2 # Illustrative: below the initial no-policy clean value, so both benchmarks invest.
    ξˣ::T = 100.0
    υ::T = γᵈ # Government weight on dirty operating costs.
    δᴸ::T = 0.25
    κₗ::T = 0.10
    κᵈᵇ::T = 0.20
    θ::T = 0.005
    θᶜ::T = θ # Common ownership share in the current model.
    κᶜᵇ::T = 0.10
    k̄::T = 0.008 # Non-energy bank equity, denoted v̄ in the note.
end

"Global electricity reference in 2023. Prices, utilisation and the abatement target are scenario assumptions."
function electricitycalibration(; overrides...)
    r, δᴸ, κₗ = get(overrides, :r, 0.04), get(overrides, :δᴸ, 0.25), get(overrides, :κₗ, 0.10)
    fossil, clean, carbon, gdp = 18_002., 11_683., 14.4, 107.35 # TWh, TWh, GtCO₂, trillion USD.
    kᵈ = get(overrides, :kᵈ, 1.)
    xᵈ = 0.65 * kᵈ # Reference dirty utilisation.
    energyunit = fossil / xᵈ
    xᶜ = clean / energyunit
    pᵈ = 70. * energyunit / (1e6 * gdp) # 70 USD/MWh; a common busbar price.
    ρ, ρᵉ = get(overrides, :ρ, 1 - inv(0.46)), get(overrides, :ρᵉ, 0.75)
    αᵉ = inv(1 + (xᶜ / xᵈ)^(1 - ρᵉ))
    x = 2 * (αᵉ * xᵈ^ρᵉ + (1 - αᵉ) * xᶜ^ρᵉ)^inv(ρᵉ)
    share = (1 + r * δᴸ) * pᵈ * (xᵈ + xᶜ)
    α = share / (share + (1 - share) * x^ρ)
    A = (α * x^ρ + 1 - α)^(-inv(ρ))
    ν = (1 - share) / (1 + r * δᴸ)
    taxfactor = 1e-3 * carbon / gdp
    β = 0.000480 * carbon
    η = inv(xᵈ) # Gross reference emissions equal one model unit per year.
    γᵈ = pᵈ / xᵈ
    ζ = 100. * taxfactor / 0.5 # Scenario: 100 USD/t marginal cost at half of reference emissions.
    cˣ = 1400. * energyunit / (1000 * 8760 * 0.35 * gdp) # USD/kW and a 35% capacity factor.
    ξˣ = 4.58419 / kᵈ^2 # Match 927 TWh of effective capacity growth in year one of the no-policy path.
    θ, κᵈᵇ, κᶜᵇ = 0.005, 0.20, 0.10
    b = θ * ((1 - κᵈᵇ) * pᵈ * xᵈ / 2 + (1 - κᶜᵇ) * pᵈ * xᶜ) / r
    k̄ = 1.03 * κₗ * δᴸ / (1 + r * δᴸ) - b
    Calibration(; taxfactor, r, ν, A, α, ρ, αᵉ, ρᵉ, β, initialcleanratio=xᶜ / kᵈ, γᵈ, η, ζ, cˣ, ξˣ, δᴸ, κₗ, κᵈᵇ, κᶜᵇ, θ, k̄, overrides...)
end

"Parameter overrides relative to Calibration defaults; illustrative restores the pre-Baldwin primitives."
const calibrations = Dict(
    :baldwin => Dict{Symbol, Float64}(),
    :illustrative => Dict(:ρ => -0.5, :αᵉ => 0.5, :ρᵉ => 0.5, :ζ => 1.0, :cˣ => 4.0))

function Calibration(name::Symbol; overrides...)
    name === :electricity && return electricitycalibration(; overrides...)
    Calibration(; calibrations[name]..., overrides...)
end
