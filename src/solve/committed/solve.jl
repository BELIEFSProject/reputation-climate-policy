"Normalised solver time s=t/horizon and physical state scales."
struct ScaledCommittedParameters{P, T, S}
    parameters::P
    horizon::T
    scale::S
end

struct CommittedSolveFailure{S, T} <: Exception
    solution::S
    scale::T
end

Base.showerror(io::IO, failure::CommittedSolveFailure) = print(io, "Committed BVP failed: ", failure.solution.retcode, ", residual=", maximum(abs, failure.solution.resid), ". The candidate is available in exception.solution and exception.scale.")

function dynamics(u::SA.StaticVector{8}, parameters::ScaledCommittedParameters, s)
    parameters.horizon .* dynamics(u .* parameters.scale, parameters.parameters, parameters.horizon * s) ./ parameters.scale
end

function dynamics!(du, u, parameters::Union{CommittedParameters, ScaledCommittedParameters}, t)
    copyto!(du, dynamics(SA.SVector{8}(u), parameters, t))
    nothing
end

function initialboundary(u::SA.StaticVector{8}, parameters::ScaledCommittedParameters)
    scale = parameters.scale
    initialboundary(u .* scale, parameters.parameters) ./ SA.SVector(scale[1], scale[6], scale[7], scale[8])
end

function terminalboundary(u::SA.StaticVector{8}, parameters::ScaledCommittedParameters)
    scale = parameters.scale
    terminalboundary(u .* scale, parameters.parameters) ./ SA.SVector(scale[2], scale[3], scale[4], scale[5])
end

function initialboundary!(residual, u, parameters::Union{CommittedParameters, ScaledCommittedParameters})
    copyto!(residual, initialboundary(SA.SVector{8}(u), parameters))
    nothing
end

function terminalboundary!(residual, u, parameters::Union{CommittedParameters, ScaledCommittedParameters})
    copyto!(residual, terminalboundary(SA.SVector{8}(u), parameters))
    nothing
end

function committedscale(model, xᶜ₀, reference::CommittedAllocation)
    r, dirty, clean = model.household.r, model.dirty, model.clean
    xscale, qscale = max(xᶜ₀, dirty.kᵈ), clean.c
    vscale, vcscale = dirty.γᵈ * dirty.kᵈ^2 / (2r), qscale * xscale
    welfarescale = reference.y / r
    SA.SVector(xscale, qscale, vscale, vcscale, welfarescale / xscale, welfarescale / qscale, welfarescale / vscale, welfarescale / vcscale)
end

"An explicit reference allocation supplies the initial path, including its terminal-value derivatives."
function committedguess(model, xᶜ₀, reference::CommittedAllocation, horizon)
    allocation, ∂f, ∂g = committedtail(model, reference.xᶜ, reference.vᵈ, reference.q)
    @closure s -> begin
        xᶜ = (1 - s) * xᶜ₀ + s * reference.xᶜ
        q = model.clean.c + model.clean.ξ * (reference.xᶜ - xᶜ₀) * (1 - s) / horizon
        SA.SVector(xᶜ, q, reference.vᵈ, q * xᶜ, ∂g[1], s * ∂g[3], s * ∂g[2], 0.)
    end
end

function solvecommitted(model, xᶜ₀, reference::CommittedAllocation, horizon; kwargs...)
    guess = committedguess(model, xᶜ₀, reference, horizon)
    scale = committedscale(model, xᶜ₀, reference)
    solvecommitted(model, xᶜ₀, guess, scale, horizon; kwargs...)
end

"Interior committed BVP: four initial conditions and four terminal conditions from stationary welfare."
function solvecommitted(model, xᶜ₀, guess, scale::AbstractVector, horizon; nodes=151, tolerance=1e-8, maxiters=80, verbose=true)
    parameters = ScaledCommittedParameters(CommittedParameters(model, xᶜ₀), horizon, scale)
    initialguess = (p, s) -> collect(guess(s) ./ scale)
    equations = SciMLBase.BVPFunction{true}(dynamics!, (initialboundary!, terminalboundary!); bcresid_prototype=(zeros(4), zeros(4)), twopoint=Val(true))
    problem = SciMLBase.TwoPointBVProblem(equations, initialguess, (0., 1.), parameters; nlls=Val(false))
    jacobian = BVD.BVPJacobianAlgorithm(ADTypes.AutoSparse(ADTypes.AutoFiniteDiff()))
    nonlinear = NonlinearSolve.TrustRegion()
    verbose && @info "Solving the interior committed BVP" horizon nodes tolerance maxiters
    solution = BVD.solve(problem, BVD.MIRK4(; jac_alg=jacobian, nlsolve=nonlinear); dt=1 / (nodes - 1), adaptive=false, abstol=tolerance, reltol=tolerance, nlsolve_kwargs=(; abstol=tolerance, reltol=tolerance, maxiters, show_trace=Val(verbose)), verbose)
    # This MIRK version initialises dense-output stages separately for a fixed mesh.
    BVD.BoundaryValueDiffEqMIRK.interp_setup!(solution.interp.cache)
    if !SciMLBase.successful_retcode(solution) || maximum(abs, solution.resid) > tolerance
        throw(CommittedSolveFailure(solution, scale))
    end
    solution, scale
end

function committedtailallocation(terminal, parameters::CommittedParameters)
    first(committedtail(parameters.model, terminal[1], terminal[3], terminal[2]))
end
