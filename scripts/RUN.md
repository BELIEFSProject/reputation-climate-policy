Run from the project root using the same calibration and economic parameter overrides throughout.

```bash
julia --project --threads=12 scripts/solve/committed.jl --calibration illustrative
julia --project --threads=12 scripts/solve/noncommitted.jl --calibration illustrative
julia --project --threads=12 scripts/solve/nopolicy.jl --calibration illustrative
julia --project --threads=12 scripts/simulations/government.jl --calibration illustrative
julia --project --threads=12 scripts/simulations/reputation.jl --calibration illustrative
julia --project --threads=12 scripts/plotting/committed.jl --calibration illustrative
```

The committed solver chooses an issuance path and a constant continuation rate. Its numerical horizon is selected by comparing successive horizons over 2023–2060. Mesh refinement concentrates on that window and extends one coarse interval beyond it. The solver checks the laws of motion, feasibility and sampled Hamiltonian gains over the entire path. The saved file contains state nodes, time-average allocations and a sampled continuation under `solution/tail/path`.

The solver prints `Saved committed solution` after the horizon, mesh and equilibrium checks pass. Use the reported JLD2 file to plot just that solution.

Hamiltonian ties favour lower issuance. The saved continuation removes surplus permits when the terminal values are equivalent, so a zero-levy continuation supplies just enough permits for its emissions.

```bash
julia --project=. scripts/plotting/committedpath.jl "data/committed/committed-<hash>.jld2"
```

The non-committed solver reads that file by its parameter hash or from `--source`. When a committed interval uses two issuance rates, the announcement applies the lower rate and then the higher rate for their saved durations. The committed levy is recovered from issuance at the prevailing dirty price. The non-committed government chooses its levy while firms act on the public expected levy. The solver advances the private valuations and government payoff backwards on a log-odds, capacity and carbon grid. Its terminal values come from the stationary equations in those three states under constant committed issuance. Investment, emissions and learning can continue in that solution. The script compares two upper carbon boundaries to check the continuation.

The no-policy script solves the private saddle path at zero levy and accumulates its emissions using the same carbon law. The simulation scripts read the saved non-committed policies and use both policy regimes. The comparison includes pointwise 95% Student-t confidence intervals for the simulated means at initial beliefs 0.9 and 0.5. It saves PNG and PDF versions under `figures/committed`. The two simulation scripts print the filenames required by `scripts/plotting/reputation.jl`, which takes the government file, the reputation file and the start year 2023.

The `illustrative` preset restores the earlier energy and cost parameters. The `electricity` preset is described below. `scripts/solve/carbon.jl` retains the full ten-variable cumulative-carbon formulation for cross-checking.

## Global electricity reference

`--calibration electricity` anchors the baseline to [Ember's 2023 global generation](https://ember-energy.org/app/uploads/2025/04/Report-Global-Electricity-Review-2025.pdf#page=62), with 18,002 TWh fossil and 11,683 TWh clean. It uses approximately 14.4 Gt CO₂ for annual reference power-sector emissions and [World Bank 2023 GDP](https://fred.stlouisfed.org/series/NYGDPMKTPCDWLD) of about 107.35 trillion USD. With dirty utilisation set to 65%, one energy unit is approximately 27,695 TWh and initial clean effective capacity is 0.422. A common assumed busbar price of 70 USD/MWh and these generation levels pin down the energy nest and its baseline expenditure share. The energy substitution elasticity is 4, informed by the [bottom-up electricity sensitivity](https://www.journals.uchicago.edu/doi/10.1086/722612). The preset recalculates the energy weight when varying the elasticity.

One model emission unit is 14.4 Gt CO₂, with the corresponding levy conversion `taxfactor=0.001*14.4/107.35`. The welfare damage coefficient is `γᵀ=0.01` and the response is `β=0.000480*14.4`, following [Dietz–Venmans, Table 1 and Appendix D](https://www.lse.ac.uk/granthaminstitute/wp-content/uploads/2017/11/working-paper-283-Dietz-Venmans-Dec2018.pdf). The assumed initial warming is 1.2°C. The model accumulates the emissions of the modelled sector from that inherited warming. Post-baseline emissions outside electricity would require a separate path.

The illustrative installation cost converts 1,400 USD/kW and a 35% capacity factor into model units, using costs and performance on the scale documented in the [2024 Electricity Annual Technology Baseline](https://research-hub.nlr.gov/en/publications/annual-technology-baseline-the-2024-electricity-update/). The adjustment cost `ξˣ=4.58419` matches first-year clean expansion in the no-policy transition to the 927 TWh increase in clean generation reported by Ember. The comparison uses generation growth as a proxy for additions to effective capacity. The abatement cost targets a marginal cost of 100 USD/t at half of reference emissions. Bank exposure and reputation parameters remain illustrative. The financing intercept gives 3% loan slack using the stationary reference cash flows, before valuing future clean expansion.

`--energy-substitution` sets the CES exponent `ρᵉ`. The override `--energy-substitution 0.4444444444` gives an elasticity of approximately 1.8. Pass it to each command and use `--help` for the other options.
