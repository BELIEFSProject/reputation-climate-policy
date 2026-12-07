All scripts use a 150-year horizon. To solve the model, run

```bash
julia --project=. scripts/solve/committed.jl
julia --project=. --threads=auto scripts/solve/noncommitted.jl
```

The committed script solves the interior state–costate BVP with four initial and four terminal conditions. The terminal continuation has zero investment, stationary private valuations and government value equal to its stationary payoff divided by the discount rate. The four terminal equations impose `q=c`, stationary dirty equity, `vᶜ=q*xᶜ`, and matching of terminal-value derivatives along the stationary family. Policy is obtained from its interior first-order condition. This assumes positive investment before the terminal date, interior dirty utilisation and interior abatement; policy corners are outside this solver. The reference allocation and supplied path guess are explicit in the script. The levy `0.10` only constructs the initial reference; it does not fix the solved policy.

To generate the figures, run

```bash
julia --project=. --threads=auto scripts/simulations/government.jl
julia --project=. --threads=auto scripts/simulations/reputation.jl
```

Use the same economic parameter overrides in every command, for example `--abatement-cost 1`. Get all the options by running

```bash
julia --project=. scripts/solve/committed.jl --help
```

For the test without direct abatement in dirty production (`h=0`, the limit `ζ→∞`), run

```bash
julia --project=. scripts/solve/committed.jl --abatement-cost Inf
julia --project=. --threads=auto scripts/solve/noncommitted.jl --abatement-cost Inf
```

Use `--abatement-cost Inf` for the simulation scripts as well. This selects `UnabatedDirtyEnergy`; the finite-cost baseline remains available through the usual calibration. Emissions fall only through lower dirty output in this test.
