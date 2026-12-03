To solve the model, run

```bash
julia --project scripts/solve/committed.jl --abatement-cost 2 --horizon 400
julia --project --threads=auto scripts/solve/noncommitted.jl --abatement-cost 0.1
```

and to generate the figures

```bash
julia --project=. --threads=auto scripts/simulations/government.jl --abatement-cost 0.1
julia --project=. --threads=auto scripts/simulations/reputation.jl --abatement-cost 0.1
```

Get all the options by running

```bash
julia --project scripts/solve/committed.jl --help
```