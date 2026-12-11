"Find a positive scalar zero by solving in log coordinates."
function positivezero(residual, initial)
    problem = Roots.ZeroProblem(z -> residual(exp(z)), log(initial))
    exp(Roots.solve!(Roots.init(problem, Roots.Order1(), Roots.Bisection())))
end

"Expand both ends of a bracket until the residual changes sign or the search is exhausted."
function expandingbracket(residual, lower, upper, step, iterations)
    for _ in 1:iterations
        if signbit(residual(lower)) != signbit(residual(upper))
            return lower, upper
        end

        lower -= step
        upper += step
    end
    nothing
end

"Find a stationary point for a decreasing derivative, allowing either endpoint."
function boundedstationarypoint(derivative, lower, upper)
    if derivative(lower) <= zero(upper)
        return lower
    end
    upperinterior = upper * (1 - sqrt(eps(one(upper))))
    if derivative(upperinterior) >= zero(upper)
        return upper
    end
    Roots.find_zero(derivative, (lower, upperinterior), Roots.A42(); xtol = 1e-12)
end

"Apply Newton corrections to free coordinates using a transposed constraint Jacobian."
function newtoncoordinates!(linearise!, point, free, tolerance, iterations)
    for _ in 1:iterations
        evaluation = linearise!(point)
        if maximum(abs, evaluation.residual) <= tolerance
            return true
        end

        step = transpose(evaluation.jacobian[free, :]) \ evaluation.residual
        point[free] .-= step
    end
    false
end

const defaultquadrature = FastGaussQuadrature.gausslaguerre(48)

struct BoundedColouredJacobian{F,C,V,R}
    equations!::F
    cache::C
    offset::V
    trial::V
    direction::V
    controls::R
end

function BoundedColouredJacobian(equations!, state, colours, controls, prototype)
    offset = zero(state)
    cache = FiniteDiff.JacobianCache(offset; colorvec=colours, sparsity=prototype)
    direction = fill!(similar(offset), 1.)
    BoundedColouredJacobian(equations!, cache, offset, similar(offset), direction, controls)
end

"Colour the finite differences and perturb unit-interval coordinates towards the interior."
function (differentiate!::BoundedColouredJacobian)(jacobian, state, parameters, base...)
    equations! = differentiate!.equations!
    direction, trial = differentiate!.direction, differentiate!.trial
    for j in differentiate!.controls
        direction[j] = ifelse(state[j] > 0.5, -1., 1.)
    end
    shifted! = (residual, offset) -> begin
        trial .= state .+ direction .* offset
        equations!(residual, trial, parameters)
    end
    FiniteDiff.finite_difference_jacobian!(jacobian, shifted!, differentiate!.offset, differentiate!.cache, base...; sparsity=jacobian)
    for column in axes(jacobian, 2), index in SparseArrays.nzrange(jacobian, column)
        SparseArrays.nonzeros(jacobian)[index] *= direction[column]
    end
    nothing
end

function boundedcolouredjacobian!(equations!, jacobian, state, parameters, colours, controls)
    differentiate! = BoundedColouredJacobian(equations!, state, colours, controls, jacobian)
    differentiate!(jacobian, state, parameters)
end
