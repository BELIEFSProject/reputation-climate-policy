Run the fixed 2060 net-zero comparison from the project root. Supply the same calibration and any parameter overrides to all four scripts.

```bash
julia --project=. --threads=auto scripts/solve/netzero.jl --calibration electricity
julia --project=. --threads=auto scripts/solve/committed.jl --calibration electricity
julia --project=. --threads=auto scripts/solve/nopolicy.jl --calibration electricity
julia --project=. scripts/plotting/committed.jl --calibration electricity
```

The first script saves the zero-issuance private transition indexed by inherited capacity. The continuation allows investment after 2060. It stores the private valuations, discounted output, discounted payoff at zero inherited carbon and their capacity derivatives. The committed script uses the inherited carbon at the deadline to evaluate the continuation's government payoff and match the terminal costates.

The eight variables are `(xᶜ,q,b,sᶜ,λxᶜ,λq,λb,λsᶜ)`. The initial conditions fix clean capacity and carbon and set `λq=λb=0`. Issuance is chosen over the 37 years from 2023 to 2060. Mesh refinement holds this deadline fixed. Collocation, feasibility, cash-flow, carbon and sampled Hamiltonian checks guard saving. Saved filenames hash the model parameters, inherited capacity and dates. The optional `--source` supplies a saved committed path as an initial guess.

The no-policy script solves the private equilibrium at zero levy and accumulates its emissions using the same carbon model. Both paths are saved through 2173. The plotting script reads the saved allocation series and writes PNG and PDF figures to `figures/committed`, with the 2060 deadline marked and separate lines on either side of the committed policy change. The scripts protect existing results from overwrites.

The solver scripts use the available Julia threads for independent evaluations, including the 2060 continuation slopes, collocation stages, Hamiltonian checks and sampled allocations. The ODE time steps remain sequential. Run `julia --project=. --threads=auto test/convergence.jl --calibration electricity` for the fixed-date convergence check.

The `illustrative` preset restores the earlier energy and cost parameters. The `baldwin` preset retains the usual defaults. `scripts/solve/carbon.jl` retains the full ten-variable cumulative-carbon formulation for cross-checking. The two-dimensional noncommitted and simulation scripts use saved flow-damage equilibria. They require a separate carbon-state extension to use the new committed announcement.

## Global electricity reference

`--calibration electricity` anchors the baseline to [Ember's 2023 global generation](https://ember-energy.org/app/uploads/2025/04/Report-Global-Electricity-Review-2025.pdf#page=62), with 18,002 TWh fossil and 11,683 TWh clean. It uses approximately 14.4 Gt CO₂ for annual reference power-sector emissions and [World Bank 2023 GDP](https://fred.stlouisfed.org/series/NYGDPMKTPCDWLD) of about 107.35 trillion USD. With dirty utilisation set to 65%, one energy unit is approximately 27,695 TWh and initial clean effective capacity is 0.422. A common assumed busbar price of 70 USD/MWh and these generation levels pin down the energy nest and its baseline expenditure share. The energy substitution elasticity is 4, informed by the [bottom-up electricity sensitivity](https://www.journals.uchicago.edu/doi/10.1086/722612). The preset recalculates the energy weight when varying the elasticity.

One model emission unit is 14.4 Gt CO₂, with the corresponding levy conversion `taxfactor=0.001*14.4/107.35`. The welfare damage coefficient is `γᵀ=0.01` and the response is `β=0.000480*14.4`, following [Dietz–Venmans, Table 1 and Appendix D](https://www.lse.ac.uk/granthaminstitute/wp-content/uploads/2017/11/working-paper-283-Dietz-Venmans-Dec2018.pdf). The assumed initial warming is 1.2°C. The model accumulates the emissions of the modelled sector from that inherited warming. Post-baseline emissions outside electricity would require a separate path.

The illustrative installation cost converts 1,400 USD/kW and a 35% capacity factor into model units, using costs and performance on the scale documented in the [2024 Electricity Annual Technology Baseline](https://research-hub.nlr.gov/en/publications/annual-technology-baseline-the-2024-electricity-update/). The adjustment cost `ξˣ=4.58419` matches first-year clean expansion in the no-policy transition to the 927 TWh increase in clean generation reported by Ember. The comparison uses generation growth as a proxy for additions to effective capacity. The abatement cost targets a marginal cost of 100 USD/t at half of reference emissions. Bank exposure and reputation parameters remain illustrative. The financing intercept gives 3% loan slack using the stationary reference cash flows, before valuing future clean expansion.

`--energy-substitution` sets the CES exponent `ρᵉ`. Appending `--energy-substitution 0.4444444444` to all four commands gives an elasticity of approximately 1.8. `--help` lists the other options.
