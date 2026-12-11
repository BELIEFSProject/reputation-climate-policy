# Running the model

## Solve, simulate and plot

Run from the project root. Use the same calibration and economic overrides throughout each run. The available presets are `baldwin` (the default), `illustrative` and `electricity`. Use `--help` on the solve and simulation commands to see their options.

### Regular problem with positive implementation cost

```powershell
julia --project --threads=auto scripts/solve/committed.jl --calibration baldwin --verbose 3
julia --project --threads=auto scripts/solve/noncommitted.jl --calibration baldwin --verbose 3
julia --project --threads=auto scripts/solve/nopolicy.jl --calibration baldwin --verbose 3
julia --project --threads=auto scripts/simulations/government.jl --calibration baldwin --verbose 3
julia --project --threads=auto scripts/simulations/reputation.jl --calibration baldwin --verbose 3
julia --project --threads=auto scripts/plotting/committed.jl --calibration baldwin --verbose 3
```

### Zero-cost problem with possible singular control

```powershell
julia --project --threads=auto scripts/solve/committed.jl --calibration baldwin --implementation-cost 0
julia --project --threads=auto scripts/solve/noncommitted.jl --calibration baldwin --implementation-cost 0
julia --project --threads=auto scripts/solve/nopolicy.jl --calibration baldwin --implementation-cost 0
julia --project --threads=auto scripts/simulations/government.jl --calibration baldwin --implementation-cost 0
julia --project --threads=auto scripts/simulations/reputation.jl --calibration baldwin --implementation-cost 0
julia --project --threads=auto scripts/plotting/committed.jl --calibration baldwin --implementation-cost 0
```

The two cases have different parameter hashes. The no-policy file also uses the full calibration hash. Run that step for each case so the comparison finds the matching file.

The zero-cost non-committed solver first checks full departure. If that check fails, it holds the committed announcement fixed and starts at `0.1 * ϵ^2`. It normally quarters the numerical cost and takes smaller steps if a continuation solve fails. Each verified solution supplies the next initial guess. The last stage solves the exact zero-cost policy conditions jointly with the values. The saved diagnostics report the accepted costs, the policy residual and the number of grid nodes with an interior levy. A zero-cost run can select a boundary policy throughout.

### Trajectory figures

The last command in each block reads the committed, no-policy and simulated paths for that run. It saves `committed-<hash>-comparison-ci-outlined` and `committed-<hash>-comparison-ci-detail` in both PNG and PDF under `figures/committed`. The comparison shows full-information commitment, no policy, and non-committed paths from initial beliefs 0.9 and 0.5, with pointwise 95% confidence intervals for the simulated means. The two simulation commands also save figures under `figures/simulations`.

### Solver settings and saved results

Pass `--verbose N` to the solve scripts, or use `verbose=N` when calling a solver from Julia. Level 0 suppresses routine output, level 1 prints summaries and saved paths, level 2 reports continuation progress, level 3 reports every time slice, and level 4 enables numerical traces where available. Errors and solver checks apply at every level.

- **Committed.** Set `H` and `step` in `scripts/solve/committed.jl`. Both are in years. The solver chooses issuance on `[0,H]` and a constant issuance rate thereafter. It evaluates credit clearing at the right node and discounts each interval's private cash flows exactly. The default `quadrature` uses 48 Gauss-Laguerre nodes. The script prints `Saved committed solution` after checking the laws of motion, feasibility and sampled Hamiltonian gains. The JLD2 file includes state nodes, interval-average allocations and the continuation path.
- **Non-committed.** The script reads the committed announcement and solves backwards on a log-odds, capacity and cumulative-carbon grid. In a mixed interval it clears each issuance regime separately and weights its flows and belief generator by duration. Continuation values come from the stationary equations under constant committed issuance. The script checks residuals, hidden-deviation gains, investment at the upper capacity boundary and sensitivity to the upper carbon boundary. Use `--source` to supply a committed JLD2 file explicitly.
- **No policy.** The script traces the private saddle path at zero levy and accumulates emissions using the same carbon law.

The simulations use the same duration weights for flows and for the variance of log odds. Near the belief limits they extrapolate from the known-type value functions. Regenerate the committed solution, the non-committed solution and both simulation files to update a comparison based on earlier results.

The committed filename depends on the model parameters and inherited clean capacity. The non-committed solution and simulations use the committed solution's hash. Changing `H` or `step` leaves that hash unchanged. The scripts protect existing outputs, so move the previous results and their downstream outputs to an archive before rerunning with the same hash.

Use a fine enough mesh to resolve the onset of the levy. The Baldwin onset comparison used `H = 120.` and `step = 2.` in `scripts/solve/committed.jl`. With `H = 200.` and `step = 50.`, the solver has four intervals. Report the first interval with a positive levy at the resolution of the chosen mesh.

### Plot individual results

Use the paths reported by `Saved committed solution` and the two `Saved simulations` messages in place of the placeholders below.

```powershell
julia --project scripts/plotting/committedpath.jl "data/committed/committed-<hash>.jld2"
julia --project scripts/plotting/reputation.jl "data/simulations/government-noncommitted-<hash>.jld2" "data/simulations/reputation-noncommitted-<hash>.jld2" 2023
```

## Calibration and units

```powershell
julia --project --threads=auto scripts/plotting/calibration.jl --calibration baldwin
```

The calibration script plots inherited and stationary private allocations across constant permit supplies, together with the damage schedule. It saves PNG and PDF figures under `figures/calibration`.

The Baldwin preset uses the paper's 2012 reference values of 3.61 TW of dirty capacity and 0.46 TW as a proxy for effective clean capacity. Its dirty emissions intensity is 0.91 GtC per TW-year, or 3.34 GtCO₂ per TW-year. The final-goods substitution elasticity is 0.46. The energy-nest elasticity of five and finance and abatement coefficients are illustrative. Monetary flows are measured as fractions of Baldwin's reference GDP of 60.11 trillion 2010 USD. The illustrative preset changes the energy and cost parameters in the same units.

The electricity preset uses 18,002 TWh of fossil generation, 11,683 TWh of clean generation and 14.4 GtCO₂ of reference emissions per year. Average generation is annual TWh divided by 8,760 hours. It assumes 65% dirty utilisation and a common busbar price of 70 USD/MWh, with reference GDP of 107.35 trillion USD. The energy-nest elasticity is four. The abatement cost targets 100 USD/t at half of reference emissions and the illustrative installation cost uses 1,400 USD/kW and a 35% capacity factor.

All presets use GtCO₂e for cumulative emissions `m`, GtCO₂e/year for emissions `e`, and `β=0.000480` °C per GtCO₂e. Fossil CO₂ enters at unit CO₂-equivalent weight. In the retained-output convention `d(m)=exp(-γᵀ*(β*m)^2)`, `γᵀ=0.005` reproduces the central curvature of [Dietz and Venmans, equation (4) and Table 1 of the working paper](https://www.lse.ac.uk/granthaminstitute/wp-content/uploads/2017/11/working-paper-283-Dietz-Venmans-Dec2018.pdf). The inherited stock `m₀=1.2/β` represents 1.2°C of historical warming. Subsequent stock additions are the modelled sector's emissions. Prices reported in model units use reference GDP per unit, and the levy conversion from USD/tCO₂e is `0.001/reference GDP` with GDP in trillion USD.

For a financing sensitivity with the same damages, add `--bank-equity 0.04` to every command in a run. The Baldwin default is `0.008`. Compare the first positive levy on the same time mesh.

`--energy-substitution` sets the CES exponent `ρᵉ`. The override `--energy-substitution 0.4444444444` gives an elasticity of approximately 1.8. Pass it to each command and use `--help` for the other options.
