"Evaluate independent points in parallel while preserving their order."
function threadedmap(f, points::AbstractVector)
    if Threads.nthreads() == 1 || isempty(points)
        return map(f, points)
    end

    j = firstindex(points)
    value = f(points[j])
    results = similar(points, typeof(value))
    results[j] = value
    Threads.@threads for k in (j + 1):lastindex(points)
        results[k] = f(points[k])
    end
    results
end
