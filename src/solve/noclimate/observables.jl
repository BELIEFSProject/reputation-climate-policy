struct NoClimateAllocation{T} <: SA.FieldVector{15, T}
    q::T
    xᶜ::T
    x::T
    p::T
    z::T
    n::T
    ω::T
    y::T
    xᵈ::T
    investment::T
    e::T
    L::T
    πᵈ::T
    πᶜ::T
    welfare::T
end

"Recover allocations and profit flows from (xᶜ,q), at zero policy and climate damages."
function noclimateallocation(u, model::AbstractModel{<:AbstractHousehold, <:CESFirm})
    @unpack household, firm, dirty, clean, bank, government = model
    xᶜ, q = u
    p = noclimateprice(max(xᶜ, zero(xᶜ)), model)
    xᵈ = dirtyoutput(p, zero(p), dirty)
    x = xᶜ + xᵈ
    z = inputratio(p, x, model)
    n = x / z
    ω = wage(z, n, household)
    output = y(n, z, firm)
    investment = cleaninvestment(q, clean)
    e = dirtyemissions(zero(p), xᵈ, dirty)
    L = liquidity(z, n, household, firm, bank.δᴸ)
    πᵈ = dirtyprofit(p, zero(p), xᵈ, dirty)
    πᶜ = cleanprofit(p, xᶜ, investment, clean)
    welfare = w(n, xᵈ, zero(p), investment, xᶜ, output, household, dirty, clean, government, zero(p))
    NoClimateAllocation(promote(q, xᶜ, x, p, z, n, ω, output, xᵈ, investment, e, L, πᵈ, πᶜ, welfare)...)
end
