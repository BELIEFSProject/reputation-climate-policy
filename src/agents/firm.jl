abstract type AbstractFirm{T <: Real} end

struct CESFirm{T <: Real} <: AbstractFirm{T}
    A::T
    α::T
    ρ::T
end

struct CobbDouglasFirm{T <: Real} <: AbstractFirm{T}
    A::T
    α::T
end

struct LeontiefFirm{T <: Real} <: AbstractFirm{T}
    A::T
    α::T
end

const Firm = CESFirm

CESFirm(A, α, ρ) = CESFirm(promote(A, α, ρ)...)
CobbDouglasFirm(A, α) = CobbDouglasFirm(promote(A, α)...)
LeontiefFirm(A, α) = LeontiefFirm(promote(A, α)...)

CESFirm(calibration::Calibration) = CESFirm(calibration.A, calibration.α, calibration.ρ)
CobbDouglasFirm(calibration::Calibration) = CobbDouglasFirm(calibration.A, calibration.α)
LeontiefFirm(calibration::Calibration) = LeontiefFirm(calibration.A, calibration.α)

function F(n, x, firm::CESFirm)
    firm.A * (firm.α * x^firm.ρ + (1 - firm.α) * n^firm.ρ)^inv(firm.ρ)
end

function F(n, x, firm::CobbDouglasFirm)
    firm.A * x^firm.α * n^(1 - firm.α)
end

function F(n, x, firm::LeontiefFirm)
    firm.A * min(x / firm.α, n / (1 - firm.α))
end

function f(z, firm::CESFirm)
    1 + firm.α * (z^firm.ρ - 1)
end

f(z, firm::CobbDouglasFirm) = z^firm.α

function f(z, firm::LeontiefFirm)
    min(z / firm.α, inv(1 - firm.α))
end

function inputratio(p, ω, firm::CESFirm)
    ((1 - firm.α) / firm.α * p / ω)^inv(firm.ρ - 1)
end

inputratio(p, ω, firm::CobbDouglasFirm) =
    firm.α / (1 - firm.α) * ω / p

inputratio(_, _, ::LeontiefFirm) = error("The Leontief input ratio is not unique.")

function y(n, z, firm::AbstractFirm)
    firm.A * n * f(z, firm)^inv(firm.ρ)
end

function y(n, z, firm::CobbDouglasFirm)
    firm.A * n * f(z, firm)
end

function y(n, z, firm::LeontiefFirm)
    firm.A * n * f(z, firm)
end
