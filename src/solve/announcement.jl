"Right-continuous issuance on calendar intervals, with a constant continuation."
struct IssuanceAnnouncement{T,A}
    time::T
    a::A
end

(policy::IssuanceAnnouncement)(t) = policy.a[max(1, searchsortedlast(policy.time, t))]

function IssuanceAnnouncement(time, low, high, share, tail)
    dates, issuance = [first(time)], eltype(low)[]
    for k in eachindex(share)
        switch = time[k] + share[k] * (time[k + 1] - time[k])
        if switch > time[k] + 1e-8
            push!(issuance, low[k])
            push!(dates, time[k + 1] - switch <= 1e-8 ? time[k + 1] : switch)
        end
        if last(dates) < time[k + 1]
            push!(issuance, high[k])
            push!(dates, time[k + 1])
        end
    end
    push!(issuance, tail)
    IssuanceAnnouncement(dates, issuance)
end

function announcementmesh(policy::IssuanceAnnouncement, step)
    dates = [first(policy.time)]
    for (left, right) in zip(policy.time[1:end-1], policy.time[2:end])
        append!(dates, range(left, right; length=ceil(Int, (right - left) / step) + 1)[2:end])
    end
    dates
end
