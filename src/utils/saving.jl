"Stable identity of the model primitives, independent of Julia's session hash seed."
function modelhash(model::AbstractModel)
    identity = IOBuffer()
    for name in fieldnames(typeof(model))
        component = getfield(model, name)
        print(identity, name, "::", typeof(component), ';')
        for field in fieldnames(typeof(component))
            print(identity, field, '=', repr(getfield(component, field)), ';')
        end
    end
    bytes2hex(SHA.sha256(take!(identity)))[1:16]
end

committedfilename(model) = normpath(joinpath(@__DIR__, "..", "..", "data", "committed", "committed-" * modelhash(model) * ".jld2"))

function committedfilename(model, xᶜ₀)
    identity = modelhash(model) * "/minimum-issuance/" * repr(xᶜ₀)
    hash = bytes2hex(SHA.sha256(identity))[1:16]
    joinpath(dirname(committedfilename(model)), "committed-" * hash * ".jld2")
end

function nopolicyfilename(model, xᶜ₀)
    hash = bytes2hex(SHA.sha256(modelhash(model) * "/" * repr(xᶜ₀)))[1:16]
    joinpath("data", "nopolicy", "nopolicy-" * hash * ".jld2")
end

simulationfilename(name, model) = joinpath("data", "simulations", name * "-" * modelhash(model) * ".jld2")

simulationfilename(name, model::CumulativeModel, source) = joinpath(dirname(simulationfilename(name, model)), name * "-" * first(splitext(basename(source))) * ".jld2")

loadprimitive(file, name, type) = type((file["parameters/$(name)/$(field)"] for field in fieldnames(type))...)

"Read the saved primitives, selecting the household, energy and government formulations at construction."
function loadmodel(filename)
    JLD2.jldopen(filename, "r") do file
        if !haskey(file, "parameters/climate/m₀")
            error("$(filename) predates the TW and GtCO₂e calibration. Recompute it with the current model.")
        end

        household = loadprimitive(file, "household", haskey(file, "parameters/household/ϕ") ? Household : LinearHousehold)
        firm = loadprimitive(file, "firm", CESFirm)
        energy = haskey(file, "parameters/energy/α") ? loadprimitive(file, "energy", CESEnergy) : AdditiveEnergy()
        dirty = loadprimitive(file, "dirty", haskey(file, "parameters/dirty/ζ") ? DirtyEnergy : UnabatedDirtyEnergy)
        clean = loadprimitive(file, "clean", CleanEnergy)
        climate = loadprimitive(file, "climate", CumulativeClimate)
        bank = loadprimitive(file, "bank", Bank)
        signal = loadprimitive(file, "signal", Signal)
        governmenttype = iszero(file["parameters/government/κτ"]) ? CostlessGovernment : Government
        government = loadprimitive(file, "government", governmenttype)
        GeneralEquilibriumModel(household, firm, energy, dirty, clean, climate, bank, signal, government)
    end
end

"Save each trajectory on its own time grid, retaining domain exits and the policy source."
function savesimulations(filename, source, ensembles, names, seed, dt)
    if ispath(filename)
        error("Refusing to overwrite saved results: $(filename).")
    end

    mkpath(dirname(filename))
    parameters = first(first(ensembles).u).prob.p
    JLD2.jldopen(filename, "w") do file
        file["problem/source"] = abspath(source)
        file["problem/parameterhash"] = modelhash(parameters.model)
        file["problem/seed"] = seed
        file["problem/dt"] = dt
        file["problem/beliefcoordinate"] = beliefname(parameters.grid)
        file["problem/$(beliefname(parameters.grid))"] = beliefnodes(parameters.grid)
        file["problem/xᶜ"] = parameters.grid.xᶜ
        file["problem/method"] = "Euler–Maruyama; physical conditional-type diffusion"
        file["solution/order"] = collect(string.(fieldnames(eltype(first(first(ensembles).u).u))))
        for (name, ensemble) in zip(names, ensembles), (i, path) in enumerate(ensemble.u)
            file["solution/$(name)/$(i)/time"] = path.t
            file["solution/$(name)/$(i)/states"] = reduce(hcat, path.u)
            file["diagnostics/$(name)/$(i)/retcode"] = string(path.retcode)
        end
        for componentname in fieldnames(typeof(parameters.model))
            component = getfield(parameters.model, componentname)
            for name in fieldnames(typeof(component))
                file["parameters/$(componentname)/$(name)"] = getfield(component, name)
            end
        end
    end
    filename
end

savecommitted(filename, solution, scale, model) = savecommitted(file -> nothing, filename, solution, scale, model)

function savecommitted(filename, solution, scale, model, valuations, valuationresiduals)
    savecommitted(filename, solution, scale, model) do file
        file["diagnostics/valuations"] = collect(valuations)
        file["diagnostics/valuationresiduals"] = collect(valuationresiduals)
    end
end

function savecommitted(filename, solution, scale, model, valuations, valuationresiduals, history::AbstractVector)
    savecommitted(filename, solution, scale, model) do file
        file["diagnostics/valuations"] = collect(valuations)
        file["diagnostics/valuationresiduals"] = collect(valuationresiduals)
        for name in fieldnames(eltype(history))
            file["diagnostics/continuation/$(name)"] = map(stage -> getfield(stage, name), history)
        end
    end
end

"Save physical paths and model primitives without serialising solver closures."
function savecommitted(diagnostics::F, filename, solution, scale, model) where F
    if ispath(filename)
        error("Refusing to overwrite saved results: $(filename).")
    end
    mkpath(dirname(filename))
    states = map(u -> SA.SVector{length(scale)}(u) .* scale, solution.u)
    parameters = solution.prob.p.parameters
    allocations = map(u -> first(committedpolicy(parameters, u)), states)
    tail = committedtailallocation(last(states), parameters)
    JLD2.jldopen(filename, "w") do file
        file["problem/objective"] = "Government payoff maximisation"
        file["problem/parameterhash"] = modelhash(model)
        file["problem/control"] = "Permit issuance a; levy τ(a,pᵈ)"
        file["problem/energyaggregation"] = string(typeof(model.energy))
        file["problem/implementationcost"] = model.government.κτ
        file["problem/issuancebound"] = model.dirty.η * model.dirty.kᵈ
        file["problem/φ₀"] = 1.
        file["problem/xᶜ₀"] = parameters.xᶜ₀
        file["problem/horizon"] = solution.prob.p.horizon
        file["problem/tailissuance"] = tail.a
        file["solution/time"] = solution.t .* solution.prob.p.horizon
        file["solution/normalisedtime"] = solution.t
        file["solution/states"] = reduce(hcat, states)
        file["solution/scale"] = collect(scale)
        file["diagnostics/retcode"] = string(solution.retcode)
        file["diagnostics/residual"] = maximum(abs, solution.resid)
        file["diagnostics/terminalresidual"] = collect(terminalboundary(last(states), parameters, scale))
        for name in fieldnames(typeof(tail))
            file["solution/tail/$(name)"] = getfield(tail, name)
        end
        savecommittedtail!(file, last(states), parameters)
        diagnostics(file)
        for name in fieldnames(eltype(allocations))
            file["solution/allocation/$(name)"] = map(a -> getfield(a, name), allocations)
        end
        saveprimitives!(file, model)
    end
    filename
end

const startyear = 2023
const comparisonhorizon = 200.

function saveallocationpath!(file, group, times, allocations, carbon)
    file["$(group)/time"] = collect(times)
    file["$(group)/m"] = carbon
    for name in fieldnames(eltype(allocations))
        file["$(group)/$(name)"] = map(a -> getfield(a, name), allocations)
    end
end

function savecommitment(filename, parameters, solution, diagnostics)
    if ispath(filename)
        error("Refusing to overwrite saved results: $(filename).")
    end

    model, tail, time, cells = parameters.model, solution.tail, solution.time, solution.cells
    H = last(time)
    continuation = issuancepath(model, tail, solution.states[1, end], solution.states[4, end])
    after = H:1.:max(comparisonhorizon, H + inv(model.household.r))
    states = map(t -> continuation(t - H), after)
    allocations = threadedmap(u -> issuanceallocation(model, u, tail.a), states)
    private, carbon, gain, discountedgain = diagnostics
    mkpath(dirname(filename))
    JLD2.jldopen(filename, "w") do file
        file["problem/objective"] = "Government payoff maximisation"
        file["problem/parameterhash"] = modelhash(model)
        file["problem/control"] = "Permit issuance a"
        file["problem/startyear"] = startyear
        file["problem/xᶜ₀"] = parameters.xᶜ₀
        file["problem/horizon"] = H
        file["problem/tail"] = "Optimised constant issuance with endogenous clean investment and cumulative carbon"
        file["problem/tailissuance"] = tail.a
        file["problem/timemethod"] = "Right-node collocation with exact discounting of within-cell private cash flows"
        file["solution/time"] = collect(time)
        file["solution/states"] = solution.states
        file["solution/order"] = ["xᶜ", "q", "b", "m"]
        file["solution/scale"] = collect(parameters.scale)
        file["solution/value"] = solution.payoff
        file["solution/path/costates"] = reduce(hcat, solution.costates)
        file["solution/path/time"] = midpoints(time)
        file["solution/path/m"] = solution.states[4, 2:end]
        file["solution/path/a_low"] = map(cell -> cell.low.a, cells)
        file["solution/path/a_high"] = map(cell -> cell.high.a, cells)
        file["solution/path/lowshare"] = getproperty.(cells, :share)
        for name in fieldnames(typeof(first(cells).low))
            file["solution/path/$(name)"] = map(cell -> commitmentaverage(Base.Fix2(getfield, name), cell), cells)
        end
        saveallocationpath!(file, "solution/tail/path", after, allocations, map(last, states))
        file["diagnostics/retcode"] = string(solution.retcode)
        file["diagnostics/residual"] = solution.residual
        file["diagnostics/optimality"] = solution.optimality
        file["diagnostics/valuationresiduals"] = collect(private)
        file["diagnostics/carbonbalance"] = carbon
        file["diagnostics/hamiltoniangain"] = gain
        file["diagnostics/discountedhamiltoniangain"] = discountedgain
        saveprimitives!(file, model)
    end
    filename
end

function saveprimitives!(file, model)
    for componentname in fieldnames(typeof(model))
        component = getfield(model, componentname)
        for name in fieldnames(typeof(component))
            file["parameters/$(componentname)/$(name)"] = getfield(component, name)
        end
    end
end


"Reload a saved path as (guess, scale), converting legacy cost-minimisation costates."
function loadcommittedguess(filename)
    time, states, scale = JLD2.jldopen(filename, "r") do file
        states = file["solution/states"]
        objective = haskey(file, "problem/objective") ? file["problem/objective"] : "Cost minimisation"
        if objective == "Cost minimisation"
            states[(size(states, 1) ÷ 2 + 1):end, :] .*= -1.
        elseif !(objective in ("Welfare maximisation", "Government payoff maximisation"))
            error("Unknown objective convention in saved results: $(objective).")
        end
        scaling = file["solution/scale"]
        file["solution/normalisedtime"], states, SA.SVector{length(scaling)}(scaling)
    end
    guess = @closure s -> begin
        j = clamp(searchsortedlast(time, s), 1, length(time) - 1)
        weight = (s - time[j]) / (time[j + 1] - time[j])
        ((1 - weight) * SA.SVector{length(scale)}(view(states, :, j)) + weight * SA.SVector{length(scale)}(view(states, :, j + 1))) ./ scale
    end
    guess, scale
end


noncommittedfilename(model) = normpath(joinpath(@__DIR__, "..", "..", "data", "noncommitted", "noncommitted-" * modelhash(model) * ".jld2"))

noncommittedfilename(source::AbstractString) = joinpath("data", "noncommitted", "noncommitted-" * replace(basename(source), r"^committed-" => ""))

function loadannouncement(source)
    JLD2.jldopen(source, "r") do file
        if !haskey(file, "solution/path/lowshare")
            error("Expected an announcement from scripts/solve/committed.jl.")
        end

        announcement = IssuanceAnnouncement(file["solution/time"], file["solution/path/a_low"], file["solution/path/a_high"], file["solution/path/lowshare"], file["problem/tailissuance"])
        announcement, file["problem/startyear"], file["problem/xᶜ₀"], last(file["solution/tail/path/time"])
    end
end

function savecarbonnoncommitted(filename, solution, source, start, horizon, announcement)
    if ispath(filename)
        error("Refusing to overwrite saved results: $(filename).")
    end

    model, grid = solution.model, solution.grid
    mkpath(dirname(filename))
    JLD2.jldopen(filename, "w") do file
        file["problem/source"] = source
        file["problem/parameterhash"] = modelhash(model)
        file["problem/startyear"] = start
        file["problem/simulationhorizon"] = horizon
        file["problem/xᶜ₀"] = first(grid.xᶜ)
        file["problem/m₀"] = model.climate.m₀
        file["problem/beliefcoordinate"] = beliefname(grid)
        file["problem/tail"] = "Stationary hidden-action equilibrium under constant committed issuance"
        file["problem/timemethod"] = "Backward implicit Euler on a moving carbon grid with duration-weighted issuance"
        file["solution/time"] = collect(solution.t)
        file["solution/coordinate"] = collect(grid.ℓ)
        file["solution/φ"] = allocationbelief.(Ref(grid), eachindex(grid.ℓ))
        file["solution/xᶜ"] = collect(grid.xᶜ)
        file["solution/m"] = reduce(hcat, map(t -> first(carboncoordinates(model, grid, t)), solution.t))
        file["solution/announcement"] = solution.aᶜ
        file["solution/announcementtime"] = announcement.time
        file["solution/announcementrates"] = map(a -> issuanceaverage(identity, a), announcement.a)
        file["solution/announcementlow"] = getproperty.(announcement.a, :low)
        file["solution/announcementhigh"] = getproperty.(announcement.a, :high)
        file["solution/announcementshare"] = getproperty.(announcement.a, :share)
        file["solution/values"] = solution.values
        file["solution/tail/m"] = collect(solution.tail.grid.m)
        file["solution/tail/values"] = solution.tail.values
        file["solution/order"] = ["q", "b", "u", "τⁿᶜ/τᶜ"]
        file["solution/scale"] = collect(solution.scale)
        file["diagnostics/residuals"] = solution.residuals
        file["diagnostics/hiddengain"] = solution.gain
        file["diagnostics/policygap"] = solution.policygap
        file["diagnostics/interior"] = solution.interior
        file["diagnostics/costs"] = solution.costs
        file["diagnostics/upperinvestment"] = solution.upperinvestment
        file["diagnostics/iterations"] = solution.iterations
        file["diagnostics/tailerror"] = solution.tailerror
        saveprimitives!(file, model)
    end
    filename
end

"Save the time-dependent equilibrium and its stationary continuation without solver closures."
savenoncommitted(filename, solution) = savenoncommitted(file -> nothing, filename, solution)

function savenoncommitted(diagnostics::F, filename, solution) where F
    if ispath(filename)
        error("Refusing to overwrite saved results: $(filename).")
    end
    mkpath(dirname(filename))
    JLD2.jldopen(filename, "w") do file
        file["problem/objective"] = "Non-committed government payoff maximisation with hidden deviations"
        file["problem/parameterhash"] = modelhash(solution.model)
        file["problem/announcement"] = "Given issuance schedule; constant after the terminal date"
        file["problem/energyaggregation"] = string(typeof(solution.model.energy))
        file["problem/implementationcost"] = solution.model.government.κτ
        file["problem/issuancebound"] = solution.model.dirty.η * solution.model.dirty.kᵈ
        file["problem/horizon"] = last(solution.t)
        file["problem/tailissuance"] = solution.terminal.parameters.aᶜ
        file["problem/timemethod"] = "Implicit Euler backwards in calendar time"
        file["problem/beliefstencil"] = "Monotone private and hidden-action generators in " * beliefname(solution.grid)
        file["problem/beliefcoordinate"] = beliefname(solution.grid)
        file["problem/belieftails"] = "Known-type continuations on the outer rows"
        file["solution/time"] = solution.t
        file["solution/coordinate"] = beliefnodes(solution.grid)
        file["solution/φ"] = [belief(solution.grid, i) for i in 1:size(solution.grid)[1]]
        file["solution/xᶜ"] = solution.grid.xᶜ
        file["solution/announcement"] = solution.aᶜ
        file["solution/values"] = solution.values
        file["solution/order"] = ["q", "vᵈ", "vᶜ", "u", "τⁿᶜ/τᶜ"]
        file["solution/scale"] = collect(solution.scale)
        file["diagnostics/residuals"] = solution.residuals
        file["diagnostics/hiddengain"] = solution.gain
        file["diagnostics/upperinvestment"] = solution.upperinvestment
        file["diagnostics/iterations"] = solution.iterations
        file["diagnostics/retcodes"] = string.(solution.retcodes)
        diagnostics(file)
        for componentname in fieldnames(typeof(solution.model))
            component = getfield(solution.model, componentname)
            for name in fieldnames(typeof(component))
                file["parameters/$(componentname)/$(name)"] = getfield(component, name)
            end
        end
    end
    filename
end
