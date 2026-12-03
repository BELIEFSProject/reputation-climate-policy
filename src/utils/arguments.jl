function parameterargumentsettings()
    settings = ArgParse.ArgParseSettings(description="Calibration overrides; omitted parameters use Calibration defaults.")
    aliases = Dict(
        :taxfactor => ["--taxfactor"],
        :ν => ["--nu", "--ν"],
        :ϕ => ["--inverse-frisch", "--varphi-L", "--φᴸ"],
        :A => ["--productivity", "--A"],
        :α => ["--energy-share", "--alpha", "--α"],
        :ρ => ["--substitution", "--rho", "--ρ"],
        :αᵉ => ["--energy-weight", "--αᵉ"],
        :ρᵉ => ["--energy-substitution", "--ρᵉ"],
        :r => ["--discount", "--r"],
        :ϵ => ["--epsilon", "--eps", "--ϵ", "--ε"],
        :σ => ["--sigma", "--σ"],
        :γ => ["--gamma", "--γ"],
        :κτ => ["--implementation-cost", "--κτ"],
        :τ̄ => ["--tax-target", "--τ̄"],
        :κᵇ => ["--behavioural-curvature", "--kappa-b", "--κᵇ"],
        :kᵈ => ["--dirty-capacity", "--kᵈ"],
        :γᵈ => ["--dirty-cost", "--γᵈ"],
        :η => ["--emissions-intensity", "--η"],
        :ζ => ["--abatement-cost", "--zeta", "--ζ"],
        :cˣ => ["--clean-cost", "--cˣ"],
        :ξˣ => ["--adjustment-cost", "--ξˣ"],
        :υ => ["--dirty-weight", "--υ"],
        :δᴸ => ["--working-capital", "--δᴸ"],
        :κₗ => ["--loan-requirement", "--κₗ"],
        :κᵈᵇ => ["--dirty-requirement", "--κᵈᵇ"],
        :κᶜᵇ => ["--clean-requirement", "--κᶜᵇ"],
        :θ => ["--dirty-ownership", "--θ"],
        :θᶜ => ["--clean-ownership", "--θᶜ"],
        :k̄ => ["--bank-equity", "--k̄"])
    for field in fieldnames(Calibration)
        ArgParse.add_arg_table!(settings, aliases[field], Dict(:arg_type => Float64, :dest_name => string(field), :help => "Override $(field) in model units."))
    end
    ArgParse.@add_arg_table! settings begin
        "--preferred-tax"
            arg_type = Float64
            dest_name = "preferredtax"
            help = "Tax target in USD/tCO2e; --tax-target instead uses model units."
        "--source"
            arg_type = String
            help = "Saved input and its calibration (initial guess only for committed solves); otherwise use the exact parameter-hash filename."
        "--horizon"
            arg_type = Float64
            help = "Calendar horizon for committed solves or simulations; non-committed solves retain the saved announcement horizon."
        "--trajectories"
            arg_type = Int
            help = "Simulation paths per government type or initial reputation."
        "--dt"
            arg_type = Float64
            help = "Simulation time step in years."
        "--seed"
            arg_type = UInt64
            help = "Simulation random seed."
    end
    settings
end

function parseparameterarguments(args)
    parsed = ArgParse.parse_args(args, parameterargumentsettings(); as_symbols=true)
    filter!(pair -> last(pair) !== nothing, parsed)
end

"Apply only supplied overrides, retaining the dependent defaults in Calibration."
function Calibration(parsed::AbstractDict)
    overrides = Dict(field => parsed[field] for field in fieldnames(Calibration) if haskey(parsed, field))
    calibration = Calibration(; overrides...)
    if haskey(parsed, :preferredtax)
        overrides[:τ̄] = parsed[:preferredtax] * calibration.taxfactor
        return Calibration(; overrides...)
    end
    calibration
end
