using Revise

## Setup
import ArgParse
import SHA
import JLD2
import CairoMakie
import LaTeXStrings: @L_str
import FastClosures: @closure

includet("../../src/primitives/calibration.jl")
includet("../../src/primitives/signal.jl")
includet("../../src/primitives/climate.jl")
includet("../../src/agents/firm.jl")
includet("../../src/agents/households.jl")
includet("../../src/agents/energy.jl")
includet("../../src/agents/banking.jl")
includet("../../src/agents/government.jl")
includet("../../src/solve/model.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration, EnergyAggregate(calibration), CumulativeClimate(calibration))
xᶜ₀ = calibration.kᵈ * calibration.initialcleanratio
start, deadline = deadlineyears
committedfile = deadlinefilename("committed", model, xᶜ₀, deadlineyears)
nopolicyfile = deadlinefilename("nopolicy", model, xᶜ₀, deadlineyears)
isfile(committedfile) || error("Committed path not found: $(committedfile). Run scripts/solve/committed.jl with the same calibration.")
isfile(nopolicyfile) || error("No-policy path not found: $(nopolicyfile). Run scripts/solve/nopolicy.jl with the same calibration.")

## Read saved paths
names = ("xᶜ", "investment", "q", "b", "a", "τ", "e", "h", "sᶜ", "xᵈ", "pᶜ", "L", "n", "y", "welfare", "payoff")
labels = (L"x_c\;[\mathrm{capacity}]", L"\dot{x}_c\;[\mathrm{capacity}/\mathrm{year}]", L"q\;[\mathrm{value}/\mathrm{capacity}]", L"b\;[\mathrm{value}]", L"a\;[\mathrm{emissions}/\mathrm{year}]", L"\tau\;[\mathrm{value}/\mathrm{emissions}]", L"e\;[\mathrm{emissions}/\mathrm{year}]", L"h\;[\mathrm{emissions}/\mathrm{year}]", L"s_c\;[\mathrm{emissions}]", L"x_d\;[\mathrm{energy}/\mathrm{year}]", L"p_c\;[\mathrm{value}/\mathrm{energy}]", L"L\;[\mathrm{value}]", L"n\;[\mathrm{labour}/\mathrm{year}]", L"y\;[\mathrm{value}/\mathrm{year}]", L"w\;[\mathrm{value}/\mathrm{year}]", L"g\;[\mathrm{value}/\mathrm{year}]")
before, after, transition, continuation = JLD2.jldopen(committedfile, "r") do file
    before = start .+ file["solution/before/time"]
    after = start .+ file["solution/after/time"]
    transition = map(name -> file["solution/before/$(name)"], names)
    continuation = map(name -> file["solution/after/$(name)"], names)
    before, after, transition, continuation
end
dates, benchmark = JLD2.jldopen(nopolicyfile, "r") do file
    start .+ file["solution/path/time"], map(name -> file["solution/path/$(name)"], names)
end

## Plot
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1440, 1150))
CairoMakie.Label(figure[0, 1:4], "Committed net zero in $(deadline) and no policy"; fontsize=21)
for j in eachindex(names)
    row, column = fld(j - 1, 4) + 1, mod(j - 1, 4) + 1
    axis = CairoMakie.Axis(figure[row, column]; xlabel="Calendar year", ylabel=labels[j], xticks=2025:35:2170, xtickformat=years -> string.(round.(Int, years)))
    CairoMakie.vlines!(axis, [deadline]; color=:grey, linestyle=:dot)
    line = CairoMakie.lines!(axis, before, transition[j]; color="#0072B2")
    CairoMakie.lines!(axis, after, continuation[j]; color="#0072B2")
    counterfactual = CairoMakie.lines!(axis, dates, benchmark[j]; color="#D55E00", linestyle=:dashdot)
    if j == 1
        CairoMakie.Legend(figure[5, 1:4], [line, counterfactual], ["Committed", "No policy"]; orientation=:horizontal)
    end
end

## Save
figurefile = joinpath("figures", "committed", first(splitext(basename(committedfile))))
outputs = (figurefile * ".png", figurefile * ".pdf")
any(ispath, outputs) && error("Refusing to overwrite saved figures: $(figurefile).")
mkpath(dirname(figurefile))
for output in outputs
    CairoMakie.save(output, figure)
end
@info "Saved committed and no-policy comparison" outputs
figure
