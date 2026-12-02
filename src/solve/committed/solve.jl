## Normalised states and solver time

include("equilibrium.jl")
include("dynamics.jl")

struct ScaledCommittedParameters{P <: CommittedParameters, T}
    parameters::P
    horizon::T
    scale::SA.SVector{8, T}
end

function dynamics(u::SA.StaticVector{8}, p::ScaledCommittedParameters, s)
    p.horizon .* dynamics(u .* p.scale, p.parameters, p.horizon * s) ./ p.scale
end

function dynamics!(du::AbstractVector, u::AbstractVector, p::Union{CommittedParameters, ScaledCommittedParameters}, t)
    copyto!(du, dynamics(SA.SVector{8}(u), p, t))
    nothing
end

function initialboundary(u::SA.StaticVector{8}, p::ScaledCommittedParameters)
    SA.SVector(u[1] - p.parameters.xᶜ₀ / p.scale[1], u[6], committedcomplementarity(-u[7], u[3]), u[8])
end

function initialboundary!(residual::AbstractVector, u::AbstractVector, p::Union{CommittedParameters, ScaledCommittedParameters})
    copyto!(residual, initialboundary(SA.SVector{8}(u), p))
    nothing
end

function terminalboundary(u::SA.StaticVector{8}, p::ScaledCommittedParameters)
    model = p.parameters.model
    scale = p.scale
    physical = u .* scale
    a, issuancemultiplier, investmentmultiplier = committedterminal(physical, p.parameters)
    taxscale = model.household.r * scale[2] / model.dirty.η
    welfarescale = scale[1] * scale[5]
    issuancecondition = committedcomplementarity(issuancemultiplier * (taxscale / model.dirty.ζ) / welfarescale, (model.dirty.η * a.xᵈ - a.a) / (taxscale / model.dirty.ζ))
    investmentcondition = committedcomplementarity(investmentmultiplier / scale[6], (model.clean.c - physical[2]) / scale[2])

    SA.SVector((physical[3] - a.profit / model.household.r) / scale[3], (physical[4] - physical[2] * physical[1]) / scale[4], issuancecondition, investmentcondition)
end

function terminalboundary!(residual::AbstractVector, u::AbstractVector, p::Union{CommittedParameters, ScaledCommittedParameters})
    copyto!(residual, terminalboundary(SA.SVector{8}(u), p))
    nothing
end

const defjac_alg = BVD.BVPJacobianAlgorithm(ADTypes.AutoSparse(ADTypes.AutoFiniteDiff()))
const defnlsolve = NonlinearSolve.TrustRegion()

function committedguess(model::AbstractModel, xᶜ₀, initialtax)
    r, clean = model.household.r, model.clean
    reference = committedstationary(model, initialtax)
    initial = committedtaxallocation(model, xᶜ₀, reference.vᵈ, reference.vᶜ, clean.c, initialtax)
    terminalx = max(xᶜ₀, reference.xᶜ)
    tail, ∂f, ∂g, ∂τ = committedtail(model, terminalx, reference.vᵈ, clean.c)
    terminalq = tail.pᶜ / r + clean.c * cbrt(eps(one(r)))
    @closure s -> begin
        xᶜ = (1 - s) * xᶜ₀ + s * terminalx
        q = (1 - s) * max(initial.pᶜ / r, clean.c) + s * terminalq
        SA.SVector(xᶜ, q, (1 - s) * initial.profit / r + s * reference.vᵈ, q * xᶜ, ∂g[1], s * ∂g[3], s * ∂g[2], zero(r))
    end
end

function solvecommitted(model::AbstractModel, xᶜ₀; initialtax=0.03, kwargs...)
    solvecommitted(model, xᶜ₀, committedguess(model, xᶜ₀, initialtax); initialtax, kwargs...)
end

function solvecommitted(model::AbstractModel, xᶜ₀, previous, previousscale; kwargs...)
    guess = @closure s -> previous(s) .* previousscale
    solvecommitted(model, xᶜ₀, guess; kwargs...)
end

"Maximise welfare from a physical-state initial path; return (solution, scale), with s=t/horizon."
function solvecommitted(model::AbstractModel, xᶜ₀, guess; horizon=400.0, nodes=81, tolerance=1e-8, initialtax=0.03, adaptive=false, maxiters=200, verbose=true, jac_alg = defjac_alg, nlsolve = defnlsolve)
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
    parameters = CommittedParameters(model, xᶜ₀, reference.z)
    scaledparameters = ScaledCommittedParameters(parameters, horizon, scale)

    initialguess = @closure (p, s) -> collect(guess(s) ./ scale)

    bvpfunction = SciMLBase.BVPFunction{true}(dynamics!, (initialboundary!, terminalboundary!); bcresid_prototype=(zeros(eltype(scale), 4), zeros(eltype(scale), 4)), twopoint=Val(true))
    bvp = SciMLBase.TwoPointBVProblem(bvpfunction, initialguess, (zero(r), one(r)), scaledparameters; nlls=Val(false))

    if verbose
        @info "Maximising committed welfare" horizon nodes tolerance adaptive maxiters
    end

    dt = inv(nodes - 1)
    nlsolve_kwargs=(; abstol=tolerance, reltol=tolerance, maxiters, show_trace=Val(verbose))
    solution = BVD.solve(bvp, BVD.MIRK4(; jac_alg=jac_alg, nlsolve); dt, adaptive, abstol=tolerance, reltol=tolerance, nlsolve_kwargs, verbose)
    gap = maximum(abs, solution.resid)

    if verbose
        @info "Committed BVP finished" retcode=solution.retcode residual=gap meshpoints=length(solution.t) elapsed=(time_ns() - started) / 1e9
        @info "Committed boundary residuals" initial=initialboundary(SA.SVector{8}(first(solution.u)), scaledparameters) terminal=terminalboundary(SA.SVector{8}(last(solution.u)), scaledparameters)
    end

    if !SciMLBase.successful_retcode(solution)
        error("Committed BVP failed: $(solution.retcode), residual=$(gap).")
    end

    if !adaptive
        BVD.BoundaryValueDiffEqMIRK.interp_setup!(solution.interp.cache) # This MIRK version prepares dense-output stages only during adaptive error estimation.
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
    tail, ∂f, ∂g, ∂τ = committedtail(model, terminal[1], terminal[3], terminal[2])
    if abs(∂τ[1] * scale[1] * dirty.η / (r * scale[2])) <= sqrt(eps(one(r)))
        error("The stationary endpoint chart is singular; change the terminal parametrisation at this fold.")
    end
    if !(0 < tail.xᵈ < dirty.kᵈ)
        error("The stationary reduction requires interior dirty output; recovered output=$(tail.xᵈ).")
    end
    if !(tail.e > 0)
        error("The stationary tail requires partial compliance; emissions=$(tail.e). A zero-emission tail needs its own endpoint KKT conditions.")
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
