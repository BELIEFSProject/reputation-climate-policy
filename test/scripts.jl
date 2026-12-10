using Test
import ArgParse
import SHA
import JLD2
import Roots
import Optim
import StaticArrays as SA
import FastInterpolations as FI
import DifferentialEquations as DE
import StochasticDiffEq as SDE
import SciMLBase
import FastClosures: @closure
import UnPack: @unpack

include("../src/primitives/calibration.jl")
include("../src/primitives/signal.jl")
include("../src/primitives/climate.jl")
include("../src/agents/firm.jl")
include("../src/agents/households.jl")
include("../src/agents/energy.jl")
include("../src/agents/banking.jl")
include("../src/agents/government.jl")
include("../src/solve/equilibrium.jl")
include("../src/solve/model.jl")
include("../src/solve/committed/equilibrium.jl")
include("../src/solve/committed/ces.jl")
include("../src/solve/announcement.jl")
include("../src/solve/noncommitted/types.jl")
include("../src/solve/noncommitted/equilibrium.jl")
include("../src/simulate/markov.jl")
include("../src/utils/arguments.jl")
include("../src/utils/saving.jl")

@testset "Model parameter tree" begin
    c = Calibration()
    model = GeneralEquilibriumModel(c, AdditiveEnergy(), CumulativeClimate(c))
    tree = sprint(print, model)
    @test tree == sprint(show, MIME"text/plain"(), model)
    @test startswith(tree, "GeneralEquilibriumModel\n├─ household = ")
    @test occursin("├─ energy = AdditiveEnergy", tree)
    @test occursin("│  └─ sᶜ₀ = $(repr(c.sᶜ₀))", tree)
    @test occursin("   └─ κτ = $(repr(c.κτ))", tree)
    @test occursin("ζ = $(repr(c.ζ))", sprint(print, c))
end

@testset "Calibration arguments and result identity" begin
    original = Calibration()
    defaults = Calibration(parseparameterarguments(String[]))
    @test all(name -> getfield(original, name) == getfield(defaults, name), fieldnames(Calibration))
    illustrative = Calibration(parseparameterarguments(["--calibration", "illustrative"]))
    @test (illustrative.ρ, illustrative.αᵉ, illustrative.ρᵉ, illustrative.ζ, illustrative.cˣ) == (-0.5, 0.5, 0.5, 1., 4.)
    @test modelhash(GeneralEquilibriumModel(illustrative)) != modelhash(GeneralEquilibriumModel(original))
    overridden = Calibration(parseparameterarguments(["--calibration", "illustrative", "--abatement-cost", "2", "--dirty-cost", "0.4", "--dirty-ownership", "0.01", "--preferred-tax", "50"]))
    @test overridden.ζ == 2.
    @test overridden.γᵈ == overridden.υ == 0.4
    @test overridden.θ == overridden.θᶜ == 0.01
    @test overridden.τ̄ ≈ 0.05
    @test overridden.ρ == illustrative.ρ
    matched = Calibration(; calibrations[:illustrative]...)
    @test modelhash(GeneralEquilibriumModel(illustrative)) == modelhash(GeneralEquilibriumModel(matched))
    options = parseparameterarguments(["--abatement-cost", "2", "--dirty-cost", "0.4", "--dirty-ownership", "0.01", "--source", "example.jld2"])
    calibration = Calibration(options)
    model = GeneralEquilibriumModel(calibration)
    @test model.dirty.ζ == 2
    @test GeneralEquilibriumModel(Calibration(parseparameterarguments(["--abatement-cost", "Inf"]))).dirty isa UnabatedDirtyEnergy
    @test model.dirty.γᵈ == model.government.υ == 0.4
    @test model.bank.θ == model.bank.θᶜ == 0.01
    @test options[:source] == "example.jld2"
    @test Calibration(parseparameterarguments(["--preferred-tax", "50"])).τ̄ ≈ 0.05
    @test GeneralEquilibriumModel(Calibration(parseparameterarguments(["--implementation-cost", "0"]))).government isa CostlessGovernment
    @test modelhash(model) == modelhash(GeneralEquilibriumModel(Calibration(options)))
    @test modelhash(model) != modelhash(GeneralEquilibriumModel(original))
    @test basename(committedfilename(model)) == "committed-" * modelhash(model) * ".jld2"
end

@testset "Saved model formulations" begin
    mktempdir() do directory
        for calibration in (Calibration(), Calibration(:illustrative), Calibration(; ζ=Inf), Calibration(; ϕ=2., ρᵉ=1., κτ=0., ζ=2.), Calibration{Float32}())
            model = GeneralEquilibriumModel(calibration)
            filename = joinpath(directory, "model.jld2")
            JLD2.jldopen(filename, "w") do file
                for name in fieldnames(typeof(model))
                    component = getfield(model, name)
                    for field in fieldnames(typeof(component))
                        file["parameters/$(name)/$(field)"] = getfield(component, field)
                    end
                end
            end
            restored = loadmodel(filename)
            @test typeof(restored) == typeof(model)
            @test modelhash(restored) == modelhash(model)
        end
    end
end

@testset "Hidden policy continues after the committed horizon" begin
    c = Calibration(:electricity)
    model = GeneralEquilibriumModel(c, EnergyAggregate(c), CumulativeClimate(c))
    s₀ = model.climate.sᶜ₀
    grid = CarbonGrid(range(-8., 8.; length=5), range(0.4, 2.5; length=7), range(s₀, s₀ + 10.; length=5))
    announcement = IssuanceAnnouncement([0., 0.35, 37.], [0.4, 0.45, 0.5])
    tailgrid = CarbonGrid(grid.m, grid.xᶜ, range(s₀, s₀ + 100.; length=5))
    tail = CarbonMarkovTail(tailgrid, Base.Returns(0.2), Base.Returns(0.001), Base.Returns(0.3))
    parameters = CarbonMarkovParameters(model, grid, announcement, Base.Returns(0.2), Base.Returns(0.001), Base.Returns(0.3), 37., tail, Val(:noncommitted))
    state = MarkovState(0., first(grid.xᶜ), 20., 0., 0.)
    @test markovpoint(state, parameters, 30.)[3] ≈ s₀ + state.emissions / (1 + 30. * carbonspeed(model, grid))
    @test markovboundary(state, 30., parameters) > 0.
    before = markovallocation(state, parameters, 36.)
    after = markovallocation(state, parameters, 37.)
    @test before.allocation.e > 0.
    @test after.allocation.e > 0.
    @test after.τᶜ > after.τⁿᶜ
    @test markovdiffusion(state, parameters, 37.).m > 0.
    @test markovstops(parameters) == [0.35, 37.]
end

@testset "Conditional-type simulation and domain exit" begin
    model = GeneralEquilibriumModel(Calibration())
    m, xᶜ, t = range(-6., 6., 5), range(0.05, 3., 7), range(0., 2., 3)
    grid = LogitGrid(m, xᶜ)
    dimensions = (length(m), length(xᶜ), length(t))
    aᶜ = FI.linear_interp(t, fill(0.1, length(t)))
    q = FI.linear_interp((m, xᶜ, t), fill(5., dimensions); extrap=FI.ClampExtrap())
    vᵈ = FI.linear_interp((m, xᶜ, t), fill(3., dimensions); extrap=FI.ClampExtrap())
    vᶜ = FI.linear_interp((m, xᶜ, t), fill(6., dimensions); extrap=FI.ClampExtrap())
    ratio = FI.linear_interp((m, xᶜ, t), fill(0.3, dimensions); extrap=FI.ClampExtrap())
    nc = MarkovParameters(model, grid, aᶜ, q, vᵈ, vᶜ, ratio, Val(:noncommitted))
    c = MarkovParameters(model, grid, aᶜ, q, vᵈ, vᶜ, ratio, Val(:committed))
    state = MarkovState(0., 0.4, 0., 0., 0.)
    @test markovpoint(state, grid, 0.) == (0., 0.4, 0.)
    @test markovpoint(state, NonCommittedGrid(range(0., 1., 5), xᶜ), 0.) == (0.5, 0.4, 0.)
    allocation = markovallocation(state, nc, 0.)
    drift = markovdrift(state, nc, 0.)
    diffusion = markovdiffusion(state, nc, 0.)
    @test q((m[2], xᶜ[3], t[2])) == 5
    @test drift.m < 0 < markovdrift(state, c, 0.).m
    @test drift.m == -markovdrift(state, c, 0.).m
    @test drift.xᶜ == allocation.allocation.investment
    @test drift.emissions == allocation.allocation.e
    @test all(iszero, diffusion[2:end])
    @test drift.payoff == governmentpayoff(allocation.allocation.welfare, allocation.τⁿᶜ, model.government)
    for m₀ in (-2., 0., 2.)
        initial = MarkovState(m₀, 0.4, 0., 0., 0.)
        φ = logistic(m₀)
        drift = markovdrift(initial, nc, 0.).m
        σm = markovdiffusion(initial, nc, 0.).m
        @test φ * (1 - φ) * (drift + (1 - 2φ) * σm^2 / 2) ≈ markovallocation(initial, nc, 0.).bφ
    end
    callback = DE.ContinuousCallback(markovboundary, DE.terminate!; save_positions=(false, true))
    problem = DE.SDEProblem(markovdrift, markovdiffusion, state, (0., 2.), nc)
    ensemble = DE.EnsembleProblem(problem; prob_func=(problem, context) -> DE.remake(problem; u0=MarkovState(isodd(context.sim_id) ? -0.5 : 0.5, 0.4, 0., 0., 0.)), safetycopy=false)
    serial = DE.solve(ensemble, SDE.EM(), DE.EnsembleSerial(); trajectories=4, seed=UInt64(123), dt=0.1, adaptive=false, saveat=0.:0.5:2., save_everystep=false, callback)
    threaded = DE.solve(ensemble, SDE.EM(), DE.EnsembleThreads(); trajectories=4, seed=UInt64(123), dt=0.1, adaptive=false, saveat=0.:0.5:2., save_everystep=false, callback)
    @test all(path -> SciMLBase.successful_retcode(path), threaded.u)
    @test all(i -> Array(serial.u[i]) == Array(threaded.u[i]), eachindex(serial.u))
    @test all(path -> path.u[end] isa MarkovState && path.u[end].xᶜ > state.xᶜ && path.u[end].emissions > 0, threaded.u)
    narrow = LogitGrid(m, range(0.05, 0.4001, 3))
    parameters = MarkovParameters(model, narrow, aᶜ, q, vᵈ, vᶜ, ratio, Val(:noncommitted))
    stopped = DE.solve(DE.remake(problem; p=parameters), SDE.EM(); seed=UInt64(123), dt=0.1, adaptive=false, callback)
    @test stopped.retcode == SciMLBase.ReturnCode.Terminated
    @test last(stopped.t) ≈ (last(narrow.xᶜ) - state.xᶜ) / markovdrift(state, parameters, 0.).xᶜ
    @test last(stopped.u).xᶜ ≈ last(narrow.xᶜ)
    mktempdir() do directory
        filename = joinpath(directory, "simulation.jld2")
        savesimulations(filename, "example.jld2", (threaded,), ("noncommitted",), UInt64(123), 0.1)
        JLD2.jldopen(filename, "r") do file
            @test file["problem/parameterhash"] == modelhash(model)
            @test file["solution/noncommitted/1/states"] == Array(first(threaded.u))
            @test file["solution/order"] == ["m", "xᶜ", "emissions", "welfare", "payoff"]
        end
        @test_throws ErrorException savesimulations(filename, "example.jld2", (threaded,), ("noncommitted",), UInt64(123), 0.1)
    end
end
