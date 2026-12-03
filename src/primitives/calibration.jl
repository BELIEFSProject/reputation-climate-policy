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
    κτ::T = 0.10 # Private implementation cost κτ*τ²/2, common to both governments.
    τ̄::T = 0.25
    κᵇ::T = 1.0

    ϵ::T = 1.0
    σ::T = 0.38

    # General-equilibrium stranded-assets calibration.
    kᵈ::T = 1.0
    γᵈ::T = 0.25
    η::T = 1.0
    ζ::T = 0.50 # Quadratic abatement cost; Inf selects a technology with h=0.
    cˣ::T = 4.0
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
