"Private valuations and welfare on the zero-issuance transition, indexed by inherited clean capacity."
struct NetZeroContinuation{S, P}
    steady::S
    path::P
end

struct NetZeroCommittedParameters{M,T,E} <: AbstractCollateralCommittedParameters
    model::M
    xᶜ₀::T
    tail::E
end

function NetZeroContinuation(steady, capacities, values, slopes)
    path = ntuple(j -> FI.hermite_interp(capacities, view(values, j, :), view(slopes, j, :); extrap=FI.ExtendExtrap()), 4)
    NetZeroContinuation(steady, path)
end

function netzeroallocation(model, xᶜ, q, b, sᶜ)
    production, xᵈ, τ = clearenergy(model, xᶜ, b, pᵈ -> permitprice(0., pᵈ, model.dirty))
    collateralallocationat(model, xᶜ, b, q, production, xᵈ, τ, 0., cleaninvestment(q, model.clean), model.dirty.η * xᵈ, sᶜ)
end

"Order: (xᶜ,q,b,discounted output,discounted government payoff at sᶜ=0)."
function netzerodynamics(u, model, t)
    xᶜ, q, b, Y, V = u
    a = netzeroallocation(model, xᶜ, q, b, 0.)
    r = model.household.r
    SA.SVector(collateraldrift(model, a)..., r * Y - a.y, r * V - a.payoff)
end

function solvenetzero(model::GeneralEquilibriumModel{H,F,E,D}, xᶜ₀, displacement; tolerance=1e-10) where {H,F,E,D<:DirtyEnergy}
    reference = committedstationary(model, pᵈ -> permitprice(0., pᵈ, model.dirty), 0.)
    r, ξ, c = model.household.r, model.clean.ξ, model.clean.c
    xᶜ, b = reference.xᶜ, collateral(model.bank, reference.vᵈ, reference.vᶜ)
    steady = SA.SVector(xᶜ, c, b)
    a = netzeroallocation(model, xᶜ, c, b, 0.)
    _, ∂p, ∂π, _ = collateralderivatives(model, a, 0.)
    ∂Π = collateralprofitgradient(model, a, ∂p, ∂π)
    _, wc = collateralweights(model.bank)
    jacobian = SA.@SMatrix [0. inv(ξ) 0.; -∂p[1] r -∂p[2]; -∂Π[1] wc*c/ξ r-∂Π[2]]
    eigen = LA.eigen(jacobian)
    stable = findall(λ -> isreal(λ) && real(λ) < 0., eigen.values)
    length(stable) == 1 || error("The zero-issuance continuation requires one real stable direction. Eigenvalues: $(eigen.values).")
    j = only(stable)
    direction = real.(eigen.vectors[:, j]) / real(eigen.vectors[1, j])
    step = displacement * xᶜ
    seed = steady - step * direction
    shifted = netzeroallocation(model, seed..., 0.)
    flows = SA.SVector(a.y, a.payoff)
    ∂values = (flows - SA.SVector(shifted.y, shifted.payoff)) / (step * (r - real(eigen.values[j])))
    endpoint = SA.SVector(steady..., (flows / r)...)
    initial = SA.SVector(seed..., (flows / r - step * ∂values)...)
    lower = min(xᶜ₀, xᶜ) / 2
    condition = (u, t, integrator) -> u[1] - lower
    callback = SciMLBase.ContinuousCallback(condition, SciMLBase.terminate!, SciMLBase.terminate!; abstol=0., save_positions=(true, false))
    problem = SciMLBase.ODEProblem(netzerodynamics, initial, (0., -10_000.), model)
    trace = ODE.solve(problem, ODE.Tsit5(); callback, abstol=tolerance, reltol=tolerance)
    SciMLBase.successful_retcode(trace) && abs(last(trace.u)[1] - lower) <= tolerance || error("Zero-issuance transition did not reach capacity $(lower). Return code: $(trace.retcode).")

    points = reverse(unique(u -> u[1], trace.u))
    slopes = threadedmap(points) do u
        drift = netzerodynamics(u, model, 0.)
        drift[1] > 0. || error("The zero-issuance investing branch stopped before reaching inherited capacity.")
        SA.SVector(drift[2], drift[3], drift[4], drift[5]) / drift[1]
    end
    push!(slopes, SA.SVector(direction[2], direction[3], ∂values...))
    push!(points, endpoint)
    capacities = map(first, points)
    values = reduce(hcat, map(u -> SA.SVector(u[2], u[3], u[4], u[5]), points))
    steady, capacities, values, reduce(hcat, slopes)
end

solvenetzero(model, xᶜ₀, displacement; kwargs...) = error("The net-zero continuation requires finite direct abatement costs.")

function stationarynetzerotail(model, xᶜ, sᶜ, b)
    r = model.household.r
    residual = b -> r * b - collateralprofit(model, netzeroallocation(model, xᶜ, 0., b, sᶜ))
    b = iszero(b) ? b : committedroot(residual, b)
    a = netzeroallocation(model, xᶜ, 0., b, sᶜ)
    q, c = a.pᶜ / r, model.clean.c
    q <= c + 1e-8 * max(c, 1.) || error("The stationary zero-issuance allocation at capacity $(xᶜ) still calls for investment.")
    ∂g, ∂p, ∂π, _ = collateralderivatives(model, a, sᶜ)
    ∂Π = collateralprofitgradient(model, a, ∂p, ∂π)
    ∂b = ∂Π[1] / (r - ∂Π[2])
    ∂q = (∂p[1] + ∂p[2] * ∂b) / r
    ∂V = (∂g[1] + ∂g[2] * ∂b) / r
    ∂sᶜ = -last(damages(0., sᶜ, model.climate)) * a.y / r
    SA.SVector(q, b, a.payoff / r), SA.SVector(∂q, ∂b, ∂V), ∂sᶜ
end

"Return (Q,B,V), their capacity derivatives and the carbon derivative of V."
function netzeroterminal(model, tail::NetZeroContinuation, xᶜ, sᶜ)
    xᶜ >= tail.steady[1] && return stationarynetzerotail(model, xᶜ, sᶜ, tail.steady[3])
    q, b, y, v = map(itp -> itp(xᶜ), tail.path)
    ∂q, ∂b, ∂y, ∂v = map(itp -> itp(xᶜ; deriv=FI.DerivOp(1)), tail.path)
    damage, _, ∂damage = damages(0., sᶜ, model.climate)
    SA.SVector(q, b, v - damage * y), SA.SVector(∂q, ∂b, ∂v - damage * ∂y), -∂damage * y
end

function terminalboundary(u::CollateralState, parameters::NetZeroCommittedParameters, scale)
    xᶜ, q, b, sᶜ, λxᶜ, λq, λb, λsᶜ = u
    (Q, B, _), (∂q, ∂b, ∂V), ∂sᶜ = netzeroterminal(parameters.model, parameters.tail, xᶜ, sᶜ)
    SA.SVector((q - Q) / scale[2], (b - B) / scale[3], (λxᶜ + λq * ∂q + λb * ∂b - ∂V) / scale[5], (λsᶜ - ∂sᶜ) / scale[8])
end

function collateraltail(parameters::NetZeroCommittedParameters, u::CollateralState)
    xᶜ, _, _, sᶜ = u
    values, _, _ = netzeroterminal(parameters.model, parameters.tail, xᶜ, sᶜ)
    netzeroallocation(parameters.model, xᶜ, values[1], values[2], sᶜ), values[3]
end

function committedterminalvaluations(terminal, parameters::NetZeroCommittedParameters)
    values, _, _ = netzeroterminal(parameters.model, parameters.tail, terminal[1], terminal[4])
    values
end

taillabel(::NetZeroContinuation) = "Zero issuance from a fixed date with endogenous clean investment"
terminalinvestmentgap(q, c, ::NetZeroContinuation) = zero(q)
savecommittedtail!(file, terminal, parameters::NetZeroCommittedParameters) = savecollateraltail!(file, terminal, parameters)
committedguess(s, (solution, scale, _), ::NetZeroCommittedParameters) = SA.SVector{8}(solution(s)) .* scale

function netzerocapacity(model, tail, xᶜ, horizon)
    xᶜ >= tail.steady[1] && return Base.Returns(xᶜ)
    drift = (x, p, t) -> x < tail.steady[1] ? cleaninvestment(tail.path[1](x), model.clean) : zero(x)
    problem = SciMLBase.ODEProblem(drift, xᶜ, (0., horizon))
    path = ODE.solve(problem, ODE.Tsit5(); abstol=1e-9, reltol=1e-9)
    SciMLBase.successful_retcode(path) || error("Zero-issuance capacity path failed. Return code: $(path.retcode).")
    path
end

function committedguess(parameters::NetZeroCommittedParameters, horizon)
    model, tail, xᶜ₀ = parameters.model, parameters.tail, parameters.xᶜ₀
    capacity = netzerocapacity(model, tail, xᶜ₀, horizon)
    sᶜ = model.climate.sᶜ₀
    @closure s -> begin
        xᶜ = capacity(s * horizon)
        (q, b, _), (_, _, ∂V), ∂sᶜ = netzeroterminal(model, tail, xᶜ, sᶜ)
        SA.SVector(xᶜ, q, b, sᶜ, ∂V, 0., 0., ∂sᶜ)
    end
end

function solvecommitment(parameters::NetZeroCommittedParameters, guess, scale, T, meshes; tolerance=1e-8, meshtolerance=1e-4, maxiters=120)
    solution, _ = solvecommitted(parameters, guess, scale, T; nodes=first(meshes), tolerance, maxiters, verbose=false)
    @info "Committed collocation" nodes=first(meshes) residual=maximum(abs, solution.resid) threads=Threads.nthreads()
    meshchanges = eltype(scale)[]
    for nodes in Iterators.drop(meshes, 1)
        refinementguess = Base.Fix2(committedguess, (solution, scale, T))
        refined, _ = solvecommitted(parameters, refinementguess, scale, T; nodes, tolerance, maxiters, verbose=false)
        change = committedchange(solution, refined, scale, 1.)
        push!(meshchanges, change)
        @info "Committed mesh refinement" nodes change residual=maximum(abs, refined.resid)
        change <= meshtolerance && return refined, meshchanges
        solution = refined
    end
    error("Committed path remains sensitive to mesh refinement at year $(T): $(last(meshchanges)).")
end
