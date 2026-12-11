const baldwinpower = 3.61 # TW
const baldwinintensity = 0.91 * 44 / 12 # GtCO₂ per TW-year
const baldwinemissions = baldwinintensity * baldwinpower

"Annual calibration in average TW, GtCO₂e and fractions of reference GDP."
Base.@kwdef struct Calibration{T <: Real}
    taxfactor::T = 1e-3 / 60.11 # USD/tCO₂e to reference GDP per GtCO₂e.
    r::T = 0.015
    ν::T = 0.70
    ϕ::T = 1.0
    ρ::T = 1 - inv(0.46) # Final-output substitution elasticity, Appendix B.1.
    A::T = iszero(ρ) ? baldwinpower^(-0.30) : (0.30 * baldwinpower^(-ρ) + 0.70)^inv(ρ)
    α::T = 0.30 * baldwinpower^(-ρ) / (0.30 * baldwinpower^(-ρ) + 0.70)
    αᵉ::T = 1 - 0.32 # Dirty weight; the paper reports the clean weight ω.
    ρᵉ::T = 1 - inv(5.0) # Illustrative energy substitution elasticity of five.
    γᵀ::T = 0.005 # Half the Dietz–Venmans coefficient in their equation (7).
    β::T = 0.000480 # °C per GtCO₂e, effective TCRE.
    m₀::T = 1.2 / β # Warming-equivalent cumulative emissions in GtCO₂e.
    κτ::T = 0.10 * baldwinemissions^2
    τ̄::T = 0.25 / baldwinemissions
    κᵇ::T = 1.0

    ϵ::T = baldwinemissions
    σ::T = 0.38

    # General-equilibrium stranded-assets calibration.
    kᵈ::T = baldwinpower
    initialcleanratio::T = 0.46 / 3.61
    γᵈ::T = 0.25 / baldwinpower^2
    η::T = baldwinintensity
    ζ::T = 0.50 / baldwinemissions^2
    cˣ::T = 3.2 / baldwinpower
    ξˣ::T = 100.0 / baldwinpower^2
    υ::T = γᵈ # Government weight on dirty operating costs.
    δᴸ::T = 0.25
    κₗ::T = 0.10
    κᵈᵇ::T = 0.20
    θ::T = 0.005
    θᶜ::T = θ # Common ownership share in the current model.
    κᶜᵇ::T = 0.10
    k̄::T = 0.02 # Non-energy bank equity, denoted v̄ in the note.
end

"Global electricity reference in 2023. Prices, utilisation and the abatement target are scenario assumptions."
function electricitycalibration(; overrides...)
    r, δᴸ, κₗ = get(overrides, :r, 0.04), get(overrides, :δᴸ, 0.25), get(overrides, :κₗ, 0.10)
    fossil, clean, carbon, gdp = 18_002., 11_683., 14.4, 107.35 # TWh, TWh, GtCO₂, trillion USD.
    xᵈ, xᶜ = fossil / 8760, clean / 8760 # Annual TWh divided by hours per year.
    kᵈ = get(overrides, :kᵈ, xᵈ / 0.65)
    pᵈ = 70. * 8760 / (1e6 * gdp) # Reference GDP per TW-year.
    ρ, ρᵉ = get(overrides, :ρ, 1 - inv(0.46)), get(overrides, :ρᵉ, 0.75)
    αᵉ = inv(1 + (xᶜ / xᵈ)^(1 - ρᵉ))
    x = 2 * (αᵉ * xᵈ^ρᵉ + (1 - αᵉ) * xᶜ^ρᵉ)^inv(ρᵉ)
    share = (1 + r * δᴸ) * pᵈ * (xᵈ + xᶜ)
    α = share / (share + (1 - share) * x^ρ)
    A = (α * x^ρ + 1 - α)^(-inv(ρ))
    ν = (1 - share) / (1 + r * δᴸ)
    taxfactor = 1e-3 / gdp
    η = carbon / xᵈ
    γᵈ = pᵈ / xᵈ
    ζ = 100. * taxfactor / (carbon / 2)
    cˣ = 1.4 / (0.35 * gdp) # 1400 USD/kW and a 35% capacity factor.
    ξˣ = 4.58419 / (xᵈ / 0.65)^2
    θ, κᵈᵇ, κᶜᵇ = 0.005, 0.20, 0.10
    b = θ * ((1 - κᵈᵇ) * pᵈ * xᵈ / 2 + (1 - κᶜᵇ) * pᵈ * xᶜ) / r
    k̄ = 1.03 * κₗ * δᴸ / (1 + r * δᴸ) - b
    Calibration(; taxfactor, r, ν, A, α, ρ, αᵉ, ρᵉ, kᵈ, initialcleanratio=xᶜ / kᵈ, γᵈ, η, ζ, cˣ, ξˣ, δᴸ, κₗ, κᵈᵇ, κᶜᵇ, θ, k̄, ϵ=carbon, κτ=0.10*carbon^2, τ̄=0.25/carbon, overrides...)
end

"Parameter overrides relative to Calibration defaults; illustrative restores the pre-Baldwin primitives."
const calibrations = Dict(
    :baldwin => Dict{Symbol, Float64}(),
    :illustrative => Dict(:ρ => -0.5, :αᵉ => 0.5, :ρᵉ => 0.5, :ζ => inv(baldwinemissions^2), :cˣ => 4.0 / baldwinpower))

function Calibration(name::Symbol; overrides...)
    if name === :electricity
        return electricitycalibration(; overrides...)
    end

    Calibration(; calibrations[name]..., overrides...)
end
