## Normalised states and solver time

struct ScaledCommittedParameters{P <: CommittedParameters, T}
    parameters::P
    horizon::T
    scale::SA.SVector{8, T}
end

"Retain an unsuccessful collocation path for diagnostics and a supplied warm start."
struct CommittedSolveFailure{S, T} <: Exception
    solution::S
    scale::T
end

Base.showerror(io::IO, failure::CommittedSolveFailure) = print(io, "Committed BVP failed: ", failure.solution.retcode, ", residual=", maximum(abs, failure.solution.resid), ". The candidate is available in exception.solution and exception.scale.")

struct CommittedRegimeFailure{S, T, R} <: Exception
    solution::S
    scale::T
    residual::R
end

Base.showerror(io::IO, failure::CommittedRegimeFailure) = print(io, "Committed boundary regime violates the original KKT conditions: residual=", failure.residual, ". The candidate is available in exception.solution and exception.scale.")

function dynamics(u::SA.StaticVector{8}, p::ScaledCommittedParameters, s)
    p.horizon .* dynamics(u .* p.scale, p.parameters, p.horizon * s) ./ p.scale
end

function dynamics!(du::AbstractVector, u::AbstractVector, p::Union{CommittedParameters, ScaledCommittedParameters}, t)
    copyto!(du, dynamics(SA.SVector{8}(u), p, t))
    nothing
end

function initialboundary(u::SA.StaticVector{8}, p::ScaledCommittedParameters)
    SA.SVector(u[1] - p.parameters.xᶜ₀ / p.scale[1], u[6], initialvaluation(u, p.parameters.boundary), u[8])
end

function initialboundary!(residual::AbstractVector, u::AbstractVector, p::Union{CommittedParameters, ScaledCommittedParameters})
    copyto!(residual, initialboundary(SA.SVector{8}(u), p))
    nothing
end

function terminalboundary(u::SA.StaticVector{8}, p::ScaledCommittedParameters)
    model = p.parameters.model
    scale = p.scale
    physical = u .* scale
    a, issuancemultiplier, investmentmultiplier, issuancegap = committedterminal(physical, p.parameters)
    taxscale = model.household.r * scale[2] / model.dirty.η
    welfarescale = scale[1] * scale[5]
    issuancescale = taxgap(taxscale, model.dirty)
    boundary = p.parameters.boundary
    issuancecondition = scaledissuanceboundary(a, issuancemultiplier, issuancegap, welfarescale / issuancescale, issuancescale, boundary)
    investmentcondition = scaledinvestmentboundary(physical[2], model.clean.c, investmentmultiplier, scale[6], scale[2], boundary)

    SA.SVector((physical[3] - a.profit / model.household.r) / scale[3], (physical[4] - physical[2] * physical[1]) / scale[4], issuancecondition, investmentcondition)
end

scaledissuanceboundary(a, ψ, gap, ψscale, gapscale, ::ComplementarityBoundary) = committedcomplementarity(ψ / ψscale, gap / gapscale)
scaledissuanceboundary(a, ψ, gap, ψscale, gapscale, b::CommittedBoundary) = scaledissuanceboundary(a, ψ, gap, ψscale, gapscale, b.abatement)
scaledissuanceboundary(a, ψ, gap, ψscale, gapscale, ::FullAbatement) = a.a / gapscale
scaledissuanceboundary(a, ψ, gap, ψscale, gapscale, ::PartialAbatement) = ψ / ψscale
scaledissuanceboundary(a, ψ, gap, ψscale, gapscale, ::NoAbatement) = gap / gapscale

scaledinvestmentboundary(q, c, ψ, ψscale, qscale, ::ComplementarityBoundary) = committedcomplementarity(ψ / ψscale, (c - q) / qscale)
scaledinvestmentboundary(q, c, ψ, ψscale, qscale, b::CommittedBoundary) = scaledinvestmentboundary(q, c, ψ, ψscale, qscale, b.investment)
scaledinvestmentboundary(q, c, ψ, ψscale, qscale, ::InvestmentBoundary) = (c - q) / qscale
scaledinvestmentboundary(q, c, ψ, ψscale, qscale, ::ExcessCapacity) = ψ / ψscale

"Check the original complementarity and feasibility conditions after fixing a boundary regime."
function committedboundarygap(solution, scale)
    p = solution.prob.p
    initial, terminal = SA.SVector{8}(first(solution.u)), SA.SVector{8}(last(solution.u))
    midpoints = (solution((solution.t[j] + solution.t[j + 1]) / 2) for j in 1:(length(solution.t) - 1))
    max(committedboundarygap(initial, terminal, p), committedinvestmentgap(solution.u, p), committedinvestmentgap(midpoints, p))
end

committedinvestmentgap(states, p::ScaledCommittedParameters) = committedinvestmentgap(states, p, p.parameters.boundary)
committedinvestmentgap(states, p, ::ComplementarityBoundary) = zero(p.horizon)
committedinvestmentgap(states, p, b::CommittedBoundary) = committedinvestmentgap(states, p, b.path)
committedinvestmentgap(states, p, ::SwitchingInvestment) = zero(p.horizon)
committedinvestmentgap(states, p, ::InvestingPath) = max(p.parameters.model.clean.c / p.scale[2] - minimum(u -> u[2], states), zero(p.horizon))

function committedboundarygap(initial, terminal, p::ScaledCommittedParameters)
    model, scale = p.parameters.model, p.scale
    a, ψ, ψI, gap = committedterminal(terminal .* scale, p.parameters)
    issuancescale = taxgap(model.household.r * scale[2] / model.dirty.η, model.dirty)
    ψscale = scale[1] * scale[5] / issuancescale
    issuance = committedcomplementarity(ψ / ψscale, gap / issuancescale)
    investment = committedcomplementarity(ψI / scale[6], model.clean.c / scale[2] - terminal[2])
    max(abs(committedcomplementarity(-initial[7], initial[3])), abs(issuance), abs(investment), -min(a.a, taxgap(a.τ, model.dirty)) / issuancescale, -initial[3], -terminal[3])
end

function terminalboundary!(residual::AbstractVector, u::AbstractVector, p::Union{CommittedParameters, ScaledCommittedParameters})
    copyto!(residual, terminalboundary(SA.SVector{8}(u), p))
    nothing
end

const defjac_alg = BVD.BVPJacobianAlgorithm(ADTypes.AutoSparse(ADTypes.AutoFiniteDiff()))
const defnlsolve = NonlinearSolve.TrustRegion()
const committedboundaries = Tuple(CommittedBoundary(abatement, investment, path) for path in (InvestingPath(), SwitchingInvestment()) for abatement in (FullAbatement(), PartialAbatement(), NoAbatement()) for investment in (InvestmentBoundary(), ExcessCapacity()))
defaultboundaries(::DirtyEnergy) = committedboundaries
defaultboundaries(::UnabatedDirtyEnergy) = Tuple(CommittedBoundary(abatement, investment, path) for path in (SwitchingInvestment(), InvestingPath()) for abatement in (PartialAbatement(), NoAbatement()) for investment in (ExcessCapacity(), InvestmentBoundary()))

"Constant-policy reference at an inherited clean stock, allowing excess capacity."
function committedreference(model::AbstractModel, xᶜ, τ, reference::CommittedAllocation)
    r = model.household.r
    residual = (u, p) -> begin
        q, vᵈ = u
        a = committedtaxallocation(model, xᶜ, vᵈ, q * xᶜ, q, τ)
        SA.SVector(q - a.pᶜ / r, vᵈ - a.profit / r)
    end
    problem = SciMLBase.NonlinearProblem(residual, SA.SVector(reference.q, reference.vᵈ))
    solution = NonlinearSolve.solve(problem, NonlinearSolve.TrustRegion(; autodiff=ADTypes.AutoFiniteDiff()); abstol=1e-10, reltol=1e-10, maxiters=50)
    if !SciMLBase.successful_retcode(solution)
        error("Fixed-capacity committed reference failed: $(solution.retcode), residual=$(maximum(abs, solution.resid)).")
    end
    q, vᵈ = solution.u
    committedtaxallocation(model, xᶜ, vᵈ, q * xᶜ, q, τ)
end

function committedguess(model::AbstractModel, xᶜ₀, initialtax, horizon)
    r, clean = model.household.r, model.clean
    reference = committedstationary(model, initialtax)
    if xᶜ₀ > reference.xᶜ
        reference = committedreference(model, xᶜ₀, initialtax, reference)
    end
    initial = committedtaxallocation(model, xᶜ₀, reference.vᵈ, reference.vᶜ, reference.q, initialtax)
    terminalx = max(xᶜ₀, reference.xᶜ)
    tail, ∂f, ∂g, ∂τ = committedtail(model, terminalx, reference.vᵈ, reference.q)
    terminalq = reference.q + (reference.q >= clean.c ? clean.c * cbrt(eps(one(r))) : zero(r))
    @closure s -> begin
        # A decaying numerical seed avoids a linear drift across a long stationary tail.
        weight = -expm1(-r * horizon * s / 2) / -expm1(-r * horizon / 2)
        xᶜ = (1 - weight) * xᶜ₀ + weight * terminalx
        q = (1 - weight) * initial.pᶜ / r + weight * terminalq
        SA.SVector(xᶜ, q, (1 - weight) * initial.profit / r + weight * reference.vᵈ, q * xᶜ, ∂g[1], weight * ∂g[3], weight * ∂g[2], zero(r))
    end
end

function solvecommitted(model::AbstractModel, xᶜ₀; horizon=150.0, initialtax=0.03, kwargs...)
    solvecommitted(model, xᶜ₀, committedguess(model, xᶜ₀, initialtax, horizon); horizon, initialtax, kwargs...)
end

function solvecommitted(model::AbstractModel, xᶜ₀, previous, previousscale::AbstractVector; kwargs...)
    guess = @closure s -> previous(s) .* previousscale
    solvecommitted(model, xᶜ₀, guess; kwargs...)
end

function solvecommitted(model::AbstractModel, xᶜ₀, boundary::AbstractCommittedBoundary; horizon=150.0, initialtax=0.03, kwargs...)
    solvecommitted(model, xᶜ₀, committedguess(model, xᶜ₀, initialtax, horizon), boundary; horizon, initialtax, kwargs...)
end

"Try terminal active sets in economic order; retain only a candidate satisfying the original KKT conditions."
function solvecommitted(model::AbstractModel, xᶜ₀, guess; kwargs...)
    if guess(0)[2] < model.clean.c
        boundary = CommittedBoundary(PartialAbatement(), ExcessCapacity(), SwitchingInvestment())
        boundaries = (boundary, filter(b -> b != boundary, defaultboundaries(model.dirty))...)
        return solvecommitted(model, xᶜ₀, guess, boundaries; kwargs...)
    end
    solvecommitted(model, xᶜ₀, guess, defaultboundaries(model.dirty); kwargs...)
end

function solvecommitted(model::AbstractModel, xᶜ₀, guess, boundaries::Tuple; verbose=true, kwargs...)
    failures = Exception[]
    for boundary in boundaries
        try
            return solvecommitted(model, xᶜ₀, guess, boundary; verbose, kwargs...)
        catch failure
            failure isa Union{CommittedSolveFailure, CommittedRegimeFailure} || rethrow()
            push!(failures, failure)
            if verbose
                @info "Rejected committed boundary regime" boundary exception=sprint(showerror, failure)
            end
        end
    end
    throw(last(failures))
end

"Maximise welfare from a physical-state initial path; return (solution, scale), with s=t/horizon."
function solvecommitted(model::AbstractModel, xᶜ₀, guess, boundary::AbstractCommittedBoundary; horizon=150.0, nodes=151, tolerance=1e-8, initialtax=0.03, adaptive=false, maxiters=200, verbose=true, jac_alg = defjac_alg, nlsolve = defnlsolve)
    @unpack household, firm, dirty, clean = model

    started = time_ns()
    r = household.r
    reference = committedstationary(model, initialtax)
    xscale, qscale = max(xᶜ₀, dirty.kᵈ), clean.c
    vscale = dirty.γᵈ * dirty.kᵈ^2 / 2r
    welfarescale = reference.y / r
    vcscale = qscale * xscale
    # Order: xᶜ, q, vᵈ, vᶜ, λxᶜ, λq, λvᵈ, λvᶜ.
    scale = SA.SVector(xscale, qscale, vscale, vcscale, welfarescale / xscale, welfarescale / qscale, welfarescale / vscale, welfarescale / vcscale)
    parameters = CommittedParameters(model, xᶜ₀, reference.z, boundary)
    scaledparameters = ScaledCommittedParameters(parameters, horizon, scale)

    initialguess = @closure (p, s) -> collect(guess(s) ./ scale)

    bvpfunction = SciMLBase.BVPFunction{true}(dynamics!, (initialboundary!, terminalboundary!); bcresid_prototype=(zeros(eltype(scale), 4), zeros(eltype(scale), 4)), twopoint=Val(true))
    bvp = SciMLBase.TwoPointBVProblem(bvpfunction, initialguess, (zero(r), one(r)), scaledparameters; nlls=Val(false))

    if verbose
        @info "Maximising committed welfare" boundary horizon nodes tolerance adaptive maxiters
    end

    dt = inv(nodes - 1)
    nlsolve_kwargs=(; abstol=tolerance, reltol=tolerance, maxiters, show_trace=Val(verbose))
    solution = BVD.solve(bvp, BVD.MIRK4(; jac_alg=jac_alg, nlsolve); dt, adaptive, abstol=tolerance, reltol=tolerance, nlsolve_kwargs, verbose)
    gap = maximum(abs, solution.resid)

    if verbose
        @info "Committed BVP finished" retcode=solution.retcode residual=gap meshpoints=length(solution.t) elapsed=(time_ns() - started) / 1e9
        @info "Committed boundary residuals" initial=initialboundary(SA.SVector{8}(first(solution.u)), scaledparameters) terminal=terminalboundary(SA.SVector{8}(last(solution.u)), scaledparameters)
    end

    if !adaptive
        BVD.BoundaryValueDiffEqMIRK.interp_setup!(solution.interp.cache) # This MIRK version prepares dense-output stages only during adaptive error estimation.
    end

    if !SciMLBase.successful_retcode(solution) || gap > tolerance
        throw(CommittedSolveFailure(solution, scale))
    end

    boundarygap = committedboundarygap(solution, scale)
    if boundarygap > tolerance
        throw(CommittedRegimeFailure(solution, scale, boundarygap))
    end

    states = map(u -> u .* scale, solution.u)
    if !(minimum(u -> min(u[1] / scale[1], u[2] / scale[2], u[3] / scale[3], u[4] / scale[4]), states) >= -tolerance)
        error("Committed solution has negative private states.")
    end
    terminal = last(states)
    if abs(terminal[4] - terminal[2] * terminal[1]) > tolerance * scale[4]
        error("Terminal green equity is inconsistent with its stationary cash flows.")
    end
    if !(terminal[3] > 0)
        error("The interior tail requires positive dirty value; a shutdown tail needs separate corner conditions.")
    end
    tail, ∂f, ∂g, ∂τ = committedtail(model, terminal[1], terminal[3], min(terminal[2], clean.c))
    if tail.a > tail.h && abs(∂τ[1] * scale[1] * dirty.η / (r * scale[2])) <= sqrt(eps(one(r)))
        error("The stationary endpoint chart is singular; change the terminal parametrisation at this fold.")
    end
    if !(0 < tail.xᵈ < dirty.kᵈ)
        error("The stationary reduction requires interior dirty output; recovered output=$(tail.xᵈ).")
    end
    if min(tail.a, taxgap(tail.τ, dirty)) < -tolerance * taxgap(r * scale[2] / dirty.η, dirty)
        error("The stationary tail violates bounded issuance: issuance=$(tail.a), abatement=$(tail.h).")
    end
    taxtolerance = tolerance * r * scale[2] / dirty.η
    if !(tail.τ ≥ -taxtolerance)
        error("The tail violates the non-negative tax bound: tax=$(tail.τ), feasibility tolerance=$(taxtolerance).")
    end
    if tail.τ < 0
        @warn "Tail tax is slightly negative within the requested feasibility tolerance; reduce tolerance to resolve the zero-tax boundary more precisely." tax=tail.τ feasibilitytolerance=taxtolerance
    end
    if !(terminal[2] <= clean.c + tolerance * scale[2])
        error("Terminal investment remains positive.")
    end

    marketgap, policygap, permitgap = zero(r), zero(r), zero(r)
    for u in states
        a, ∂w, ∂p, ∂π = committedpolicy(model, u[1], u[3], u[4], u[2], u[6], u[7], u[8]; zguess=reference.z)
        marketgap = max(marketgap, abs(a.x - energyaggregate(a.xᵈ, a.xᶜ, model.energy)))
        slope = ∂w[4] - (u[6] + u[1] * u[8]) * ∂p[4] - u[7] * ∂π[4]
        violation = a.a <= 64eps(one(r)) ? max(slope, zero(r)) : a.a >= dirty.η * dirty.kᵈ - 64eps(one(r)) ? max(-slope, zero(r)) : abs(slope)
        permitgap = max(permitgap, abs(a.τ - permitprice(a.a, a.pᵈ, dirty)), max(a.e - a.a, -a.a, a.a - dirty.η * dirty.kᵈ, zero(r)), abs(a.τ * (a.a - a.e)))
        policygap = max(policygap, violation)
    end
    if verbose
        @info "Committed equilibrium checks" market=marketgap permits=permitgap policy=policygap tailissuance=tail.a tailtax=tail.τ tailabatement=tail.h tailemissions=tail.e greenvalue=terminal[4]
    end
    if policygap > tolerance
        @warn "The selected policy branch has a nonzero Hamiltonian KKT residual." residual=policygap
    end
    if permitgap > tolerance
        error("Permit pricing or issuance feasibility residual is $(permitgap), above tolerance=$(tolerance).")
    end
    solution, scale
end
