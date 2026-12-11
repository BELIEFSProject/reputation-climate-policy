function calibrationargumentsettings()
    settings = ArgParse.ArgParseSettings(description="Select a calibration and override individual parameters.")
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
        :γᵀ => ["--temperature-damage", "--γᵀ"],
        :β => ["--carbon-response", "--β"],
        :m₀ => ["--initial-carbon", "--m₀"],
        :κτ => ["--implementation-cost", "--κτ"],
        :τ̄ => ["--tax-target", "--τ̄"],
        :κᵇ => ["--behavioural-curvature", "--kappa-b", "--κᵇ"],
        :kᵈ => ["--dirty-capacity", "--kᵈ"],
        :initialcleanratio => ["--initial-clean-ratio"],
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
        "--calibration"
            arg_type = String
            default = "baldwin"
            help = "Calibration preset: baldwin, illustrative or electricity; individual parameter overrides take precedence."
        "--verbose"
            arg_type = Int
            help = "Solver output level (default 1): 0 quiet, 1 summaries, 2 progress, 3 detailed progress, 4 numerical traces where available."
        "--preferred-tax"
            arg_type = Float64
            dest_name = "preferredtax"
            help = "Tax target in USD/tCO2e; --tax-target instead uses model units."
    end
    settings
end

function parameterargumentsettings()
    settings = calibrationargumentsettings()
    ArgParse.@add_arg_table! settings begin
        "--source"
            arg_type = String
            help = "Saved input and its calibration (initial guess only for committed solves); otherwise use the exact parameter-hash filename."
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

parseparameterarguments(args) = parseparameterarguments(args, parameterargumentsettings())

function parseparameterarguments(args, settings)
    parsed = ArgParse.parse_args(args, settings; as_symbols=true)
    filter!(pair -> last(pair) !== nothing, parsed)
end

"Apply supplied overrides to the selected preset, retaining dependent defaults in Calibration."
function Calibration(parsed::AbstractDict)
    overrides = Dict(field => parsed[field] for field in fieldnames(Calibration) if haskey(parsed, field))
    name = Symbol(get(parsed, :calibration, "baldwin"))
    calibration = Calibration(name; overrides...)
    if haskey(parsed, :preferredtax)
        overrides[:τ̄] = parsed[:preferredtax] * calibration.taxfactor
        return Calibration(name; overrides...)
    end
    calibration
end
