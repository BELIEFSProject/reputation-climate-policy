function parameterargumentsettings()
    settings = ArgParse.ArgParseSettings(description = "Model parameter overrides.")

    ArgParse.@add_arg_table! settings begin
        "--nu", "--ν"
            arg_type = Float64
            dest_name = "ν"
            default = nothing
            help = "Scale of labour disutility."
        "--inverse-frisch", "--varphi-L", "--φᴸ"
            arg_type = Float64
            dest_name = "ϕ"
            default = nothing
            help = "Inverse Frisch elasticity of labour supply."
        "--productivity", "--A"
            arg_type = Float64
            dest_name = "A"
            default = nothing
            help = "Total factor productivity."
        "--energy-share", "--alpha", "--α"
            arg_type = Float64
            dest_name = "α"
            default = nothing
            help = "CES energy share."
        "--substitution", "--rho", "--ρ"
            arg_type = Float64
            dest_name = "ρ"
            default = nothing
            help = "CES substitution parameter."
        "--discount", "--r"
            arg_type = Float64
            dest_name = "r"
            default = nothing
            help = "Discount rate."
        "--epsilon", "--eps", "--ϵ", "--ε"
            arg_type = Float64
            dest_name = "ϵ"
            default = nothing
            help = "Signal drift sensitivity."
        "--sigma", "--σ"
            arg_type = Float64
            dest_name = "σ"
            default = nothing
            help = "Signal volatility."
        "--gamma", "--γ"
            arg_type = Float64
            dest_name = "γ"
            default = nothing
            help = "Damage coefficient."
        "--preferred-tax"
            arg_type = Float64
            dest_name = "τ̄"
            default = nothing
            help = "Behaviourally preferred tax in USD/tCO2e."
        "--behavioural-curvature", "--kappa-b"
            arg_type = Float64
            dest_name = "κᵇ"
            default = nothing
            help = "Behavioural curvature in model tax and annual cost units."
    end

    return settings
end

function parseparameterarguments(args)
    ArgParse.parse_args(args, parameterargumentsettings(); as_symbols = true)
end

parameter(parsed, field, default) = something(get(parsed, field, nothing), default)

initmodels(args::AbstractVector, calibration::Calibration) = initmodels(parseparameterarguments(args), calibration)
initmodels(calibration::Calibration) = initmodels(String[], calibration)

function initmodels(parsed::AbstractDict, calibration::Calibration)
    firm = Firm(parameter(parsed, :A, calibration.A), parameter(parsed, :α, calibration.α), parameter(parsed, :ρ, calibration.ρ))
    household = Household(parameter(parsed, :ν, calibration.ν), parameter(parsed, :ϕ, calibration.ϕ), parameter(parsed, :r, calibration.r))
    κᵇ = parameter(parsed, :κᵇ, calibration.κᵇ)
    τ̄ = parameter(parsed, :τ̄, calibration.τ̄ / calibration.taxfactor) * calibration.taxfactor
    government = iszero(calibration.κτ) ? CostlessGovernment(κᵇ, τ̄, calibration.υ) : Government(κᵇ, τ̄, calibration.υ, calibration.κτ)

    signal = Signal(parameter(parsed, :ϵ, calibration.ϵ), parameter(parsed, :σ, calibration.σ))
    climate = Climate(parameter(parsed, :γ, calibration.γ))

    return household, firm, government, signal, climate
end
