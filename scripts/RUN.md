Run the fixed-date net-zero comparison from the project root. Supply the same deadline, calibration and parameter overrides throughout. If `--deadline-year` is omitted, the deadline defaults to 2190.

```bash
julia --project --threads=auto scripts/solve/netzero.jl --calibration electricity --deadline-year 2199
julia --project --threads=auto scripts/solve/committed.jl --calibration electricity --deadline-year 2199
julia --project --threads=auto scripts/solve/nopolicy.jl --calibration electricity --deadline-year 2199
julia --project --threads=auto scripts/solve/noncommitted.jl --calibration electricity --deadline-year 2199
julia --project --threads=auto scripts/simulations/government.jl --calibration electricity --deadline-year 2199
julia --project --threads=auto scripts/simulations/reputation.jl --calibration electricity --deadline-year 2199
julia --project --threads=auto scripts/plotting/committed.jl --calibration electricity --deadline-year 2199
```

The first script saves the zero-issuance private transition indexed by inherited capacity. The continuation allows investment after the deadline. It stores the private valuations, discounted output, discounted payoff at zero inherited carbon and their capacity derivatives. The committed script uses the inherited carbon at the deadline to evaluate the continuation's government payoff and match the terminal costates.

The eight variables are `(xᶜ,q,b,sᶜ,λxᶜ,λq,λb,λsᶜ)`. The initial conditions fix clean capacity and carbon and set `λq=λb=0`. Issuance is chosen from 2023 to the deadline. Mesh refinement holds this deadline fixed. Collocation, feasibility, cash-flow, carbon and sampled Hamiltonian checks guard saving. Saved filenames hash the model parameters, inherited capacity and dates. The optional `--source` supplies a saved committed path as an initial guess.

The no-policy script solves the private equilibrium at zero levy and accumulates its emissions using the same carbon model. It saves the path through 2223. The comparison plots the non-committed means at initial reputations 0.9 and 0.5 with pointwise 95% Student-t intervals for Monte Carlo uncertainty in the means. The issuance series uses the minimum supply consistent with the non-committed levy. From the deadline the script projects each simulated final state along the common zero-issuance continuation before averaging. It writes PNG and PDF files ending in `-comparison-ci-outlined` and `-comparison-ci-detail` to `figures/committed`. The detail figure centres the intervals on their respective means. Separate line segments preserve policy jumps at the deadline, and existing figures are protected from overwrites.

The solver scripts use the available Julia threads for independent evaluations, including the continuation slopes, collocation stages, Hamiltonian checks and sampled allocations. The ODE time steps remain sequential. Run `julia --project=. --threads=auto test/convergence.jl --calibration electricity --deadline-year 2060` for the fixed-date convergence check.

The `illustrative` preset restores the earlier energy and cost parameters. The `baldwin` preset retains the usual defaults. `scripts/solve/carbon.jl` retains the full ten-variable cumulative-carbon formulation for cross-checking.

## Non-committed response

```bash
julia --project --threads=auto scripts/solve/noncommitted.jl --calibration electricity --deadline-year 2199
```

The committed solution supplies the issuance announcement. The committed levy is recovered from that issuance and the dirty price prevailing at each public state. With positive implementation costs, the non-committed levy is solved jointly with clean and collateral valuations and the government payoff on `(m,xᶜ,sᶜ)`. A hidden levy changes the conditional belief drift and implementation cost. Current production, investment and emissions are fixed during that deviation.

Zero issuance binds both types from the deadline. The terminal slice uses the saved zero-issuance continuation and is independent of belief. Before the deadline, implicit Euler and upwind transport advance the equations backwards. The upper carbon node moves at maximum gross emissions, so the public carbon drift points into the moving domain at each outer node. The solver checks the equation residuals, the hidden-levy gain and investment at the upper capacity boundary. The logit endpoints use the known-type allocations. The saved columns are `(q,b,u,τⁿᶜ/τᶜ)`, and `solution/sᶜ` contains the physical carbon nodes at every date.

The simulation scripts read these policies through the deadline. Both recover the physical carbon stock from each trajectory's accumulated emissions before evaluating the allocation.

```bash
julia --project --threads=auto scripts/simulations/government.jl --calibration electricity --deadline-year 2199
julia --project --threads=auto scripts/simulations/reputation.jl --calibration electricity --deadline-year 2199
```

## Global electricity reference

`--calibration electricity` anchors the baseline to [Ember's 2023 global generation](https://ember-energy.org/app/uploads/2025/04/Report-Global-Electricity-Review-2025.pdf#page=62), with 18,002 TWh fossil and 11,683 TWh clean. It uses approximately 14.4 Gt CO₂ for annual reference power-sector emissions and [World Bank 2023 GDP](https://fred.stlouisfed.org/series/NYGDPMKTPCDWLD) of about 107.35 trillion USD. With dirty utilisation set to 65%, one energy unit is approximately 27,695 TWh and initial clean effective capacity is 0.422. A common assumed busbar price of 70 USD/MWh and these generation levels pin down the energy nest and its baseline expenditure share. The energy substitution elasticity is 4, informed by the [bottom-up electricity sensitivity](https://www.journals.uchicago.edu/doi/10.1086/722612). The preset recalculates the energy weight when varying the elasticity.

One model emission unit is 14.4 Gt CO₂, with the corresponding levy conversion `taxfactor=0.001*14.4/107.35`. The welfare damage coefficient is `γᵀ=0.01` and the response is `β=0.000480*14.4`, following [Dietz–Venmans, Table 1 and Appendix D](https://www.lse.ac.uk/granthaminstitute/wp-content/uploads/2017/11/working-paper-283-Dietz-Venmans-Dec2018.pdf). The assumed initial warming is 1.2°C. The model accumulates the emissions of the modelled sector from that inherited warming. Post-baseline emissions outside electricity would require a separate path.

The illustrative installation cost converts 1,400 USD/kW and a 35% capacity factor into model units, using costs and performance on the scale documented in the [2024 Electricity Annual Technology Baseline](https://research-hub.nlr.gov/en/publications/annual-technology-baseline-the-2024-electricity-update/). The adjustment cost `ξˣ=4.58419` matches first-year clean expansion in the no-policy transition to the 927 TWh increase in clean generation reported by Ember. The comparison uses generation growth as a proxy for additions to effective capacity. The abatement cost targets a marginal cost of 100 USD/t at half of reference emissions. Bank exposure and reputation parameters remain illustrative. The financing intercept gives 3% loan slack using the stationary reference cash flows, before valuing future clean expansion.

`--energy-substitution` sets the CES exponent `ρᵉ`. Appending `--energy-substitution 0.4444444444` to all four commands gives an elasticity of approximately 1.8. `--deadline-year` sets the common upper year bound and must be the same for the four scripts. `--help` lists the other options.
