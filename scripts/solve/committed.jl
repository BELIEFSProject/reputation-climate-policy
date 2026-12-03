using Revise

## Setup
import Dates
import ArgParse
import SHA
import Roots
import Printf
import StaticArrays as SA
import JLD2
import QuadGK
import CairoMakie
import LaTeXStrings: @L_str

import ADTypes
import SciMLBase
import BoundaryValueDiffEq as BVD
import OrdinaryDiffEq as ODE
import NonlinearSolve
import LinearAlgebra as LA

import FastClosures: @closure
import UnPack: @unpack

includet("../../src/primitives/calibration.jl")
includet("../../src/primitives/signal.jl")
includet("../../src/primitives/climate.jl")
includet("../../src/agents/firm.jl")
includet("../../src/agents/households.jl")
includet("../../src/agents/energy.jl")
includet("../../src/agents/banking.jl")
includet("../../src/agents/government.jl")
includet("../../src/solve/equilibrium.jl")
includet("../../src/solve/model.jl")
includet("../../src/solve/committed/equilibrium.jl")
includet("../../src/solve/committed/ces.jl")
includet("../../src/solve/committed/dynamics.jl")
includet("../../src/solve/committed/solve.jl")
includet("../../src/solve/committed/diagnostics.jl")
includet("../../src/solve/nopolicy/solve.jl")
includet("../../src/utils/saving.jl")
includet("../../src/utils/arguments.jl")

options = parseparameterarguments(ARGS)
calibration = Calibration(options)
model = GeneralEquilibriumModel(calibration)
xᶜ₀ = calibration.kᵈ * (0.46 / 3.61) # Initial clean/dirty capacity ratio in Baldwin et al. (2020), Table A.1.

## Solve
# Full-information commitment (φ=1), choosing permit issuance a.
horizon = 150.
if haskey(options, :source)
    guess, previousscale = loadcommittedguess(options[:source])
    solution, scale = solvecommitted(model, xᶜ₀, guess, previousscale; horizon, nodes=151, tolerance=1e-8, adaptive=false, maxiters=200, verbose=true)
else
    # Select a terminal regime on a short horizon before extending the stationary tail.
    solution, scale = solvecommitted(model, xᶜ₀; horizon=100., nodes=31, tolerance=1e-8, adaptive=false, maxiters=40, verbose=true)
    guess = let previous=solution, previousscale=scale
        s -> previous(s) .* previousscale
    end
    boundary = solution.prob.p.parameters.boundary
    boundaries = (boundary, filter(b -> b != boundary, defaultboundaries(model.dirty))...)
    solution, scale = solvecommitted(model, xᶜ₀, guess, boundaries; horizon, nodes=151, tolerance=1e-8, adaptive=false, maxiters=40, verbose=true)
end

## Diagnostics
# Solver time is s=t/horizon. Physical variables follow the order below.
xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = solution(0.0) .* scale
initial, ∂w, ∂p, ∂π = committedpolicy(model, xᶜ, vᵈ, vᶜ, q, λq, λvᵈ, λvᶜ)
Printf.@printf("Initial: xc=%.6f q=%.6f vd=%.6f vc=%.6f issuance=%.6f tax=%.6f h=%.6f emissions=%.6f investment=%.6f\n", xᶜ, q, vᵈ, vᶜ, initial.a, initial.τ, initial.h, initial.e, initial.investment)
Printf.@printf("Initial credit: loans=%.6f limit=%.6f multiplier=%.6f\n", initial.L, initial.L̄, initial.μ)

xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ = solution(1.0) .* scale
tail = first(committedterminal(SA.SVector(xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ), solution.prob.p.parameters))
Printf.@printf("Terminal: xc=%.6f q=%.6f vd=%.6f vc=%.6f issuance=%.6f tax=%.6f xd=%.6f h=%.6f emissions=%.6f\n", xᶜ, q, vᵈ, vᶜ, tail.a, tail.τ, tail.xᵈ, tail.h, tail.e)
Printf.@printf("Collocation: retcode=%s residual=%.3e nodes=%d\n", string(solution.retcode), maximum(abs, solution.resid), length(solution.t))
valuations, valuationresiduals = committedvaluation(solution, scale, model)
Printf.@printf("Valuations: q=%.3e vd=%.3e vc=%.3e government payoff=%.8f\n", valuationresiduals[1], valuationresiduals[2], valuationresiduals[3], valuations[4])
if maximum(abs, valuationresiduals) > 1e-3
    error("Discounted cash-flow errors exceed 1e-3 in scaled units; refine the solution before saving.")
end

## Save
filename = savecommitted(committedfilename(model), solution, scale, model, valuations, valuationresiduals)
@info "Saved committed solution" filename

## Figures
if isinteractive()

    if !SciMLBase.successful_retcode(solution)
        error("Cannot plot a failed committed solve: $(solution.retcode).")
    end
    normalisedtimes = range(first(solution.t), last(solution.t); length=501)
    times = normalisedtimes .* solution.prob.p.horizon
    states = map(s -> SA.SVector{8}(solution(s)) .* scale, normalisedtimes)
    allocations = map(states) do u
        first(committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8]; zguess=solution.prob.p.parameters.zguess))
    end
    terminalstate = last(states)
    reference = first(committedterminal(terminalstate, solution.prob.p.parameters))
    cleanprofits = map(a -> cleanprofit(a.pᶜ, a.xᶜ, a.investment, model.clean), allocations)
    unusedpermits = map(a -> a.a - a.e, allocations)
    referenceprofit = cleanprofit(reference.pᶜ, reference.xᶜ, reference.investment, model.clean)

    # Align the zero-policy path at the same inherited capacity and evaluate the same welfare flow.
    benchmarktrace, benchmarkorigin, benchmarksteady = solvenopolicy(model, xᶜ₀)
    # Continue at stationarity if the plotting horizon extends beyond the small local seed.
    benchmarkstates = map(t -> benchmarkorigin + t <= 0 ? SA.SVector{4}(benchmarktrace(benchmarkorigin + t)) : benchmarksteady, times)
    benchmarkallocations = map(u -> committedtaxallocation(model, u[1], u[3], u[4], u[2], zero(u[2])), benchmarkstates)
    benchmarkprofits = map(a -> cleanprofit(a.pᶜ, a.xᶜ, a.investment, model.clean), benchmarkallocations)
    benchmarkunused = map(a -> a.a - a.e, benchmarkallocations)

    # Quantities and numeraire values are normalised; flows are annual.
    allocationnames = (:q, :xᶜ, :x, :p, :z, :n, :ω, :y, :xᵈ, :investment, :e, :L, :profit, :πᶜ, :welfare, :a, :τ, :h, :vᵈ, :vᶜ, :L̄, :μ, :unused)
    labels = (L"q\;[\mathrm{value}/\mathrm{capacity}]", L"x_c\;[\mathrm{capacity}]", L"x\;[\mathrm{energy}/\mathrm{year}]", L"p\;[\mathrm{value}/\mathrm{energy}]", L"z\;[\mathrm{energy}/\mathrm{labour}]", L"n\;[\mathrm{labour}/\mathrm{year}]", L"\omega\;[\mathrm{value}/\mathrm{labour}]", L"y\;[\mathrm{value}/\mathrm{year}]", L"x_d\;[\mathrm{energy}/\mathrm{year}]", L"\dot{x}_c\;[\mathrm{capacity}/\mathrm{year}]", L"e\;[\mathrm{emissions}/\mathrm{year}]", L"L\;[\mathrm{value}]", L"\pi_d\;[\mathrm{value}/\mathrm{year}]", L"\pi_c\;[\mathrm{value}/\mathrm{year}]", L"w\;[\mathrm{value}/\mathrm{year}]", L"a\;[\mathrm{emissions}/\mathrm{year}]", L"\tau\;[\mathrm{value}/\mathrm{emissions}]", L"h\;[\mathrm{emissions}/\mathrm{year}]", L"v_d\;[\mathrm{value}]", L"v_c\;[\mathrm{value}]", L"\bar{L}\;[\mathrm{value}]", L"\mu\;[\mathrm{year}^{-1}]", L"a-e\;[\mathrm{emissions}/\mathrm{year}]")
    colour, benchmarkcolour, referencecolour = "#0072B2", "#D55E00", "#666666"
    allocationnames = (allocationnames..., :pᵈ, :pᶜ, :payoff)
    labels = (labels..., L"p_d\;[\mathrm{value}/\mathrm{energy}]", L"p_c\;[\mathrm{value}/\mathrm{energy}]", L"w\;[\mathrm{value}/\mathrm{year}]")

    CairoMakie.set_theme!(CairoMakie.theme_latexfonts(); fontsize=15, linewidth=2)
    committedfigure = CairoMakie.Figure(size=(1440, 1900))
    CairoMakie.Label(committedfigure[0, 1:4], "Full-information committed government"; fontsize=21)
    for (j, name) in enumerate(allocationnames)
        row, column = fld(j - 1, 4) + 1, mod(j - 1, 4) + 1
        series = name === :πᶜ ? cleanprofits : name === :unused ? unusedpermits : map(a -> getfield(a, name), allocations)
        referencevalue = name === :πᶜ ? referenceprofit : name === :unused ? reference.a - reference.e : getfield(reference, name)
        axis = CairoMakie.Axis(committedfigure[row, column]; xlabel="Calendar time (years)", ylabel=labels[j])
        CairoMakie.lines!(axis, times, series; color=colour)
        benchmarkseries = name === :πᶜ ? benchmarkprofits : name === :unused ? benchmarkunused : map(a -> getfield(a, name), benchmarkallocations)
        CairoMakie.lines!(axis, times, benchmarkseries; color=benchmarkcolour, linestyle=:dashdot)
        CairoMakie.hlines!(axis, [referencevalue]; color=referencecolour, linestyle=:dash)
        CairoMakie.scatter!(axis, [last(times)], [referencevalue]; color=referencecolour, markersize=6)
    end
    phaseaxis = CairoMakie.Axis(committedfigure[7, 3:4]; xlabel=labels[2], ylabel=labels[1], title="Phase portrait")
    CairoMakie.lines!(phaseaxis, map(a -> a.xᶜ, allocations), map(a -> a.q, allocations); color=colour)
    CairoMakie.lines!(phaseaxis, map(a -> a.xᶜ, benchmarkallocations), map(a -> a.q, benchmarkallocations); color=benchmarkcolour, linestyle=:dashdot)
    CairoMakie.scatter!(phaseaxis, [reference.xᶜ], [reference.q]; color=referencecolour, markersize=10)
    CairoMakie.Label(committedfigure[8, 1:4], "Blue: committed; orange dash-dot: no policy; grey: committed stationary tail. Quantities and values are normalised."; fontsize=13)
    committedfigure

end
