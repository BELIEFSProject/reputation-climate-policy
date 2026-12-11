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
    κτ::T = 5. # FIXME: The calibration does not make any sense 0.10 * baldwinemissions^2
    τ̄::T = 0.25 / baldwinemissions
    κᵇ::T = 1.0

    ϵ::T = 1.0 # TODO: I think this should just stay 1. Why not?
    σ::T = 0.38

    # General-equilibrium stranded-assets calibration.
    kᵈ::T = baldwinpower
    initialcleanratio::T = 0.46 / 3.61
    γᵈ::T = 0.25 / baldwinpower^2
    η::T = baldwinintensity
    ζ::T = 1 / baldwinemissions^2
    cˣ::T = 2.8 # TODO: Find better estimate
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

"Parameter overrides relative to Calibration defaults; illustrative restores the pre-Baldwin primitives."
const calibrations = Dict(
    :baldwin => Dict{Symbol, Float64}(),
    :illustrative => Dict(:ρ => -0.5, :αᵉ => 0.5, :ρᵉ => 0.5, :ζ => inv(baldwinemissions^2), :cˣ => 4.0 / baldwinpower))

function Calibration(name::Symbol; overrides...)
    Calibration(; calibrations[name]..., overrides...)
end
