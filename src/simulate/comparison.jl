"Read the conditional paths before interpolating or evaluating them in parallel."
function noncommittedpaths(filename)
    JLD2.jldopen(filename, "r") do file
        group = file["solution/noncommitted"]
        map(keys(group)) do name
            group["$(name)/time"], group["$(name)/states"]
        end
    end
end

function comparisonvalues(fields, model, allocation, a, τ, sᶜ)
    values = map(fields) do field
        field === :a && return a
        field === :τ && return τ
        field === :sᶜ && return sᶜ
        field === :payoff && return governmentpayoff(allocation.welfare, τ, model.government)
        getfield(allocation, field)
    end
    SA.SVector(values)
end

function comparisonpath(path, parameters::CarbonMarkovParameters, tail, fields, before, after)
    times, states = path
    policies = ntuple(j -> FI.linear_interp(times, view(states, j, :)), size(states, 1))
    state = t -> MarkovState(map(itp -> itp(t), policies)...)
    model, T = parameters.model, parameters.deadline
    transition = map(before) do t
        u = state(t)
        sᶜ = model.climate.sᶜ₀ + u.emissions
        aᶜ = parameters.aᶜ(t)
        if t < T
            a = markovallocation(u, parameters, t)
        else
            # The last pre-deadline observation uses the left announcement and the matched private values.
            (q, b, _), _, _ = netzeroterminal(model, tail, u.xᶜ, sᶜ)
            a = noncommittedtaxallocation(model, logistic(u.m), u.xᶜ, q, b, sᶜ, aᶜ, zero(t))
        end
        # A zero levy admits surplus permits. Report the minimum issuance that supports the levy.
        xᵈ = dirtyoutput(a.allocation.pᵈ, a.τⁿᶜ, model.dirty)
        issuance = dirtyemissions(a.τⁿᶜ, xᵈ, model.dirty)
        comparisonvalues(fields, model, a.allocation, issuance, a.τⁿᶜ, sᶜ)
    end
    isempty(after) && return transition, similar(transition, 0)

    terminal = state(T)
    sᶜ = model.climate.sᶜ₀ + terminal.emissions
    horizon = last(after) - T
    capacity = iszero(horizon) ? Base.Returns(terminal.xᶜ) : netzerocapacity(model, tail, terminal.xᶜ, horizon)
    continuation = map(after) do t
        xᶜ = capacity(t - T)
        (q, b, _), _, _ = netzeroterminal(model, tail, xᶜ, sᶜ)
        a = netzeroallocation(model, xᶜ, q, b, sᶜ)
        comparisonvalues(fields, model, a, a.a, a.τ, sᶜ)
    end
    transition, continuation
end

struct ComparisonBand{V}
    mean::V
    lower::V
    upper::V
end

"Pointwise Student-t confidence intervals for a simulated mean."
function comparisonband(paths)
    n = length(paths)
    centre = Statistics.mean(paths)
    x, y = SpecialFunctions.beta_inc_inv((n - 1) / 2, 0.5, 0.05)
    critical = sqrt((n - 1) * y / x)
    margin = map(eachindex(centre)) do i
        squares = sum(path -> abs2.(path[i] - centre[i]), paths)
        critical .* sqrt.(squares ./ (n * (n - 1)))
    end
    ComparisonBand(centre, centre .- margin, centre .+ margin)
end

function noncommittedcomparison(paths, parameters::CarbonMarkovParameters, tail, fields, before, after)
    values = threadedmap(paths) do path
        comparisonpath(path, parameters, tail, fields, before, after)
    end
    comparisonband(map(first, values)), comparisonband(map(last, values))
end
