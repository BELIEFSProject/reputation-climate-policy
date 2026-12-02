struct Climate{T <: Real}
    γ::T
end

Climate(calibration::Calibration) = Climate(calibration.γ)


function d(e, climate::Climate)
    climate.γ * e
end
