## Setup
import JLD2
import Statistics
import FastInterpolations as FI
import CairoMakie
import ColorSchemes
import LaTeXStrings: @L_str

# Supply the two saved simulation files, the initial year and the net-zero year.
governmentfile, reputationfile, startyear, deadlineyear = ARGS
start, deadline = parse.(Int, (startyear, deadlineyear))
figurefile = joinpath("figures", "simulations", first(splitext(basename(reputationfile))) * "-beliefs")
outputs = (figurefile * ".png", figurefile * ".pdf")
any(ispath, outputs) && error("Refusing to overwrite saved figures: $(figurefile).")

## Read saved beliefs
function beliefpaths(filename, government)
    JLD2.jldopen(filename, "r") do file
        group = file["solution/$(government)"]
        row = findfirst(==("m"), file["solution/order"])
        map(keys(group)) do name
            group["$(name)/time"], group["$(name)/states"][row, :]
        end
    end
end

logistic(m) = inv(1 + exp(-m))

function beliefs(paths, times)
    hcat(map(paths) do (t, m)
        interpolate = FI.linear_interp(t, m)
        logistic.(interpolate.(times))
    end...)
end

types = ("noncommitted", "committed")
typepaths = map(government -> beliefpaths(governmentfile, government), types)
noncommitted = beliefpaths(reputationfile, "noncommitted")
priors = sort(unique([logistic(first(m)) for (_, m) in noncommitted]))
priorpaths = map(φ -> filter(path -> logistic(first(last(path))) == φ, noncommitted), priors)
support = minimum(last(t) for paths in (typepaths..., priorpaths...) for (t, _) in paths)
times = filter(t -> t <= support, first(first(noncommitted)))
dates = start .+ times
typebeliefs = map(paths -> beliefs(paths, times), typepaths)
priorbeliefs = map(paths -> beliefs(paths, times), priorpaths)

## Plot
function beliefband!(axis, dates, change, colour, label)
    lower = [Statistics.quantile(row, 0.1) for row in eachrow(change)]
    upper = [Statistics.quantile(row, 0.9) for row in eachrow(change)]
    CairoMakie.band!(axis, dates, lower, upper; color=(colour, 0.22))
    CairoMakie.lines!(axis, dates, vec(Statistics.mean(change; dims=2)); color=colour, label=label)
end

CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
figure = CairoMakie.Figure(size=(1120, 780))
CairoMakie.Label(figure[0, 1:2], "Reputation with a net-zero deadline in $(deadline)"; fontsize=21)
change = "Change from initial belief (percentage points)"
ticks = range(start, last(dates); length=5)
ticks = round.(Int, ticks)
typeaxis = CairoMakie.Axis(figure[1, 1]; title="True government type", xlabel="Calendar year", ylabel=change, xticks=ticks)
prioraxis = CairoMakie.Axis(figure[1, 2]; title="Initial beliefs under a non-committed government", xlabel="Calendar year", ylabel=change, xticks=ticks)
pathaxis = CairoMakie.Axis(figure[2, 1]; title=L"Individual paths under non-commitment, $\phi_0=0.5$", xlabel="Calendar year", ylabel=L"\phi\;[\mathrm{probability}]", xticks=ticks)
distribution = CairoMakie.Axis(figure[2, 2]; title="Beliefs in $(round(Int, last(dates)))", xlabel=L"\phi\;[\mathrm{probability}]", ylabel="Cumulative share")

for (data, name, colour) in zip(typebeliefs, ("Non-committed", "Committed"), ("#D55E00", "#0072B2"))
    φ = round(data[1, 1]; digits=2)
    beliefband!(typeaxis, dates, 100 .* (data .- data[1:1, :]), colour, "$(name), prior $(φ)")
    terminal = sort(data[end, :])
    CairoMakie.stairs!(distribution, terminal, (1:length(terminal)) ./ length(terminal); color=colour, step=:post, label=name)
end
for (φ, data) in zip(priors, priorbeliefs)
    colour = get(ColorSchemes.viridis, φ)
    beliefband!(prioraxis, dates, 100 .* (data .- data[1:1, :]), colour, string(round(φ; digits=2)))
end
middle = priorbeliefs[findfirst(φ -> isapprox(φ, 0.5), priors)]
for path in eachcol(middle)
    CairoMakie.lines!(pathaxis, dates, path; color=("#009E73", 0.10), linewidth=1)
end
CairoMakie.lines!(pathaxis, dates, vec(Statistics.mean(middle; dims=2)); color="#006B50", label="Mean")
for axis in (typeaxis, prioraxis)
    CairoMakie.hlines!(axis, [0.]; color=(:grey, 0.6), linewidth=1, linestyle=:dot)
end
for (axis, position) in zip((typeaxis, prioraxis, pathaxis, distribution), (:lt, :lt, :lt, :rb))
    CairoMakie.axislegend(axis; position)
end
CairoMakie.Label(figure[3, 1:2], "Shaded areas span the 10th to 90th percentiles across paths. All paths are shown over their common calendar support."; fontsize=13)

## Save
mkpath(dirname(figurefile))
for output in outputs
    CairoMakie.save(output, figure)
end
@info "Saved reputation figures" outputs paths=map(length, (typepaths..., priorpaths...)) support
figure
