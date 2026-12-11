"Read the conditional paths before interpolating or evaluating them in parallel."
function noncommittedpaths(filename)
    JLD2.jldopen(filename, "r") do file
        group = file["solution/noncommitted"]
        map(keys(group)) do name
            group["$(name)/time"], group["$(name)/states"]
        end
    end
end

function comparisonvalues(fields, model, allocation, a, τ, m)
    values = map(fields) do field
        if field === :a
            return a
        end

        if field === :τ
            return τ
        end

        if field === :m
            return m
        end

        if field === :payoff
            return governmentpayoff(allocation.welfare, τ, model.government)
        end

        getfield(allocation, field)
    end
    SA.SVector(values)
end

function comparisonpath(path, parameters::CarbonMarkovParameters, fields, dates)
    times, states = path
    policies = ntuple(j -> FI.linear_interp(times, view(states, j, :)), size(states, 1))
    state = t -> MarkovState(map(itp -> itp(t), policies)...)
    model = parameters.model
    map(dates) do t
        u = state(t)
        m = model.climate.m₀ + u.emissions
        issuanceaverage(markovallocation(u, parameters, t)) do a
            # A zero levy admits surplus permits. Report the minimum issuance that supports the levy.
            xᵈ = dirtyoutput(a.allocation.pᵈ, a.τⁿᶜ, model.dirty)
            issuance = dirtyemissions(a.τⁿᶜ, xᵈ, model.dirty)
            comparisonvalues(fields, model, a.allocation, issuance, a.τⁿᶜ, m)
        end
    end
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

function noncommittedcomparison(paths, parameters::CarbonMarkovParameters, fields, dates)
    values = threadedmap(paths) do path
        comparisonpath(path, parameters, fields, dates)
    end
    comparisonband(values)
end
