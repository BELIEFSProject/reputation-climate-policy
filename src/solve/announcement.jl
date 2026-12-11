"Two issuance regimes and the share of time spent at the lower rate."
struct IssuanceMix{A,T}
    low::A
    high::A
    share::T
end

IssuanceMix(a) = IssuanceMix(a, a, 1.)

function issuancemap(f, policy::IssuanceMix)
    if iszero(policy.share)
        a = f(policy.high)
        return IssuanceMix(a, a, one(policy.share))
    end
    if isone(policy.share) || policy.low == policy.high
        a = f(policy.low)
        return IssuanceMix(a, a, one(policy.share))
    end

    IssuanceMix(f(policy.low), f(policy.high), policy.share)
end

issuanceaverage(f, a) = f(a)

function issuanceaverage(f, policy::IssuanceMix)
    if iszero(policy.share)
        return f(policy.high)
    end
    if isone(policy.share)
        return f(policy.low)
    end

    policy.share * f(policy.low) + (1 - policy.share) * f(policy.high)
end

"Right-continuous issuance mixtures on calendar intervals, with a single rate after the horizon."
struct IssuanceAnnouncement{T,A}
    time::T
    a::A
end

(policy::IssuanceAnnouncement)(t) = policy.a[max(1, searchsortedlast(policy.time, t))]

IssuanceAnnouncement(time, a::AbstractVector{<:Real}) = IssuanceAnnouncement(time, IssuanceMix.(a))

function IssuanceAnnouncement(time, low, high, share, tail)
    stages = IssuanceMix.(low, high, share)
    IssuanceAnnouncement(time, vcat(stages, IssuanceMix(tail, tail, one(eltype(share)))))
end

function announcementmesh(policy::IssuanceAnnouncement, step)
    dates = [first(policy.time)]
    for (left, right) in zip(policy.time[1:end-1], policy.time[2:end])
        append!(dates, range(left, right; length=ceil(Int, (right - left) / step) + 1)[2:end])
    end
    dates
end
