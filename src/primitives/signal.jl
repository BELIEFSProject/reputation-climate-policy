struct Signal{T <: Real}
    ϵ::T
    σ::T
end

Signal(ϵ, σ) = Signal(promote(ϵ, σ)...)
Signal(calibration::Calibration) = Signal(calibration.ϵ, calibration.σ)


μ(τ, signal::Signal) = signal.ϵ * τ
