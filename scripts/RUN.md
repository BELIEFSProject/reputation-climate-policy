All scripts use a 150-year horizon. To solve the model, run

```bash
julia --project=. scripts/solve/committed.jl
julia --project=. --threads=auto scripts/solve/noncommitted.jl
```

and to generate the figures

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
