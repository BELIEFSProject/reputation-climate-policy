## Setup
import JLD2
import CairoMakie
import LaTeXStrings: @L_str

source = only(ARGS)
figurefile = joinpath("figures", "committed", first(splitext(basename(source))) * "-path")
outputs = (figurefile * ".png", figurefile * ".pdf")
any(ispath, outputs) && error("Refusing to overwrite saved figures: $(figurefile).")

## Read saved path
states = ("xᶜ", "q", "b", "sᶜ")
flows = ("a", "τ", "e", "investment")
names = (states..., flows...)
labels = (L"x_c\;[\mathrm{capacity}]", L"q\;[\mathrm{value}/\mathrm{capacity}]", L"b\;[\mathrm{value}]", L"s_c\;[\mathrm{emissions}]", L"a\;[\mathrm{emissions}/\mathrm{year}]", L"\tau\;[\mathrm{value}/\mathrm{emissions}]", L"e\;[\mathrm{emissions}/\mathrm{year}]", L"\dot{x}_c\;[\mathrm{capacity}/\mathrm{year}]")
dates, after, transition, continuation = JLD2.jldopen(source, "r") do file
    haskey(file, "solution/tail/path/time") || error("Expected a result from scripts/solve/committed.jl.")
    start = file["problem/startyear"]
    order, nodes = file["solution/order"], file["solution/states"]
    stocks = map(name -> nodes[findfirst(==(name), order), :], states)
    series = map(name -> file["solution/path/$(name)"], flows)
    tail = map(name -> file["solution/tail/path/$(name)"], names)
    start .+ file["solution/time"], start .+ file["solution/tail/path/time"], (stocks..., series...), tail
end

## Figures
CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1440, 620))
CairoMakie.Label(figure[0, 1:4], "Committed issuance without a net-zero deadline"; fontsize=21)
for j in eachindex(names)
    row, column = fld(j - 1, 4) + 1, mod(j - 1, 4) + 1
    axis = CairoMakie.Axis(figure[row, column]; xlabel="Calendar year", ylabel=labels[j], xtickformat=years -> string.(round.(Int, years)))
    CairoMakie.vlines!(axis, [first(after)]; color=:grey, linestyle=:dot)
    path = if j <= length(states)
        CairoMakie.lines!(axis, dates, transition[j]; color="#0072B2")
    else
        series = transition[j]
        CairoMakie.stairs!(axis, dates, vcat(series, last(series)); color="#0072B2", step=:post)
    end
    tail = CairoMakie.lines!(axis, after, continuation[j]; color="#0072B2", linestyle=:dash)
    if j == 1
        CairoMakie.Legend(figure[3, 1:4], [path, tail], ["Optimised path", "Constant-issuance continuation"]; orientation=:horizontal)
    end
end
CairoMakie.Label(figure[4, 1:4], "Flows before the numerical horizon are interval averages."; fontsize=13)

## Save
mkpath(dirname(figurefile))
for output in outputs
    CairoMakie.save(output, figure)
end
@info "Saved committed path figure" outputs
figure
