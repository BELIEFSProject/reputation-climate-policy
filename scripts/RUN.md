The committed solver chooses its horizon by continuation; subsequent scripts read that horizon from the saved solution. To solve the model, run

```bash
julia --project=. scripts/solve/committed.jl
julia --project=. --threads=auto scripts/solve/noncommitted.jl
```

Use `--calibration illustrative` to restore the earlier production and cost parameters, or `--calibration baldwin` for the current defaults. The illustrative preset sets `ρ=-0.5`, `αᵉ=0.5`, `ρᵉ=0.5` (energy substitution elasticity 2), `ζ=1`, and `cˣ=4`; other primitives and the current inherited capacity are shared. This restores the earlier primitives, rather than a saved solution or a guarantee of convergence under the current solver.

```bash
julia --project=. scripts/solve/committed.jl --calibration illustrative
julia --project=. --threads=auto scripts/solve/noncommitted.jl --calibration illustrative
julia --project=. --threads=auto scripts/simulations/government.jl --calibration illustrative
julia --project=. --threads=auto scripts/simulations/reputation.jl --calibration illustrative
```

The presets are stored in `calibrations` in `src/primitives/calibration.jl`. In the REPL, use `Calibration(:illustrative)` or, for example, `Calibration(:illustrative; ζ=2.)`. Individual CLI overrides also take precedence, as in `--calibration illustrative --abatement-cost 2`. Use the same preset and overrides throughout the pipeline. Result filenames continue to use only the realised model-parameter hash; preset names do not affect that hash. An explicit `--source` loads its saved model in downstream scripts.

The Baldwin-adapted preset uses the illustrative installation cost `c=3.2`, below the clean marginal value at inherited capacity without policy. This permits investment in both benchmarks. Use `--calibration baldwin --clean-cost 4` to reproduce the recent calibration with inherited excess capacity. The no-policy solver returns a stationary callable path in that case; it traces the stable manifold backwards only when capacity must grow.

The committed script solves the state–costate BVP with four initial and four terminal conditions. Investment is irreversible: it is zero when `q≤c`. The terminal continuation has stationary private valuations, zero investment and government value equal to its stationary payoff divided by the discount rate. Its four equations impose stationary dirty equity, `vᶜ=q*xᶜ`, complementarity between `c-q` and the terminal investment multiplier, and complementarity at the selected policy bound (`a=0` or `τ=0`). A three-by-three linear system recovers terminal multipliers from the continuation-value derivatives and costates. Both policy multipliers vanish for an interior policy. Stationary capacity can have `q<c`. At each evaluation, policy maximises the Hamiltonian using Optim's scalar Brent method and explicit comparisons with full abatement and zero levy. Dirty utilisation in the stationary continuation remains interior; the script checks feasibility before saving.

Continuation starts at 10 years with annual mesh spacing. Each extension uses the previous solution at the same calendar dates and retains mesh resolution. Failed nonlinear solves halve the horizon increment. Successful extensions increase it by a factor of 1.5. The algorithm stops when both the scaled change in capacity, private valuations and issuance over the earlier half of the preceding path, and the scaled private-state drifts over the final fifth, fall below `1e-4`. Nonlinear residuals must remain below `1e-8`. The 600-year limit reports failure if horizon convergence is not achieved; it does not accept a truncated candidate. Continuation diagnostics are saved with the solution. The levy `0.10` constructs the reference guess and does not fix the solved policy.

The BVP uses MIRK3. Its collocation equations avoid the right endpoint, where the investment adjoint can change at `q=c`; MIRK4 samples that endpoint and stalled in the investing calibration. The economic equations and the investment constraint are unchanged.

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

## Cumulative CO₂: committed problem

`scripts/solve/carbon.jl` selects `CumulativeClimate` explicitly and solves the ten-variable committed BVP. The existing `committed.jl` retains flow damages. Both use the same calibration presets and parameter overrides.

```bash
julia --project=. scripts/solve/carbon.jl --calibration illustrative
```

The physical state is cumulative emissions `sᶜ`, with `dsᶜ/dt=e=η*xᵈ-h` and given `sᶜ₀`. Warming is `β*sᶜ`; the retained share of output in welfare is `exp(-γᵀ*(β*sᶜ)^2/2)`, following [Dietz–Venmans (2018), Appendix D](https://www.lse.ac.uk/granthaminstitute/wp-content/uploads/2017/11/working-paper-283-Dietz-Venmans-Dec2018.pdf), without a temperature lag. Damages do not change private productivity. Carbon enters the Hamiltonian as `λsᶜ*e`; its costate satisfies `dλsᶜ/dt=r*λsᶜ+y*γᵀ*β^2*sᶜ*exp(-γᵀ*(β*sᶜ)^2/2)`.

The new defaults are `γᵀ=0.01` per squared degree Celsius, illustrative `β=0.01` degrees Celsius per normalised emissions unit and `sᶜ₀=1.2/β`. The first coefficient follows the reference; the conversion and inherited warming are illustrative inputs, not a physical calibration of model emission units. Override them with `--temperature-damage`, `--carbon-response` and `--initial-carbon`. The existing `--gamma` applies to the flow-damage formulation. The climate type, both damage parameters and initial carbon stock enter the saved model hash.

After the terminal date, private allocations and issuance remain constant while carbon continues accumulating. The continuation value integrates the changing damage fraction over the infinite future. Its derivatives determine the terminal costates, including the carbon costate; zero emissions are not imposed at the terminal date. This is a restriction on policy after the terminal date. Horizon continuation checks its influence on the earlier path; it does not prove global optimality. The stopping rule checks private-state drifts, rather than requiring carbon itself to be stationary.

Gauss–Laguerre quadrature uses 48 precomputed nodes, with a 96-node check before saving. The script also checks cumulative-emissions accounting, the discounted marginal-damage valuation of the carbon costate, private valuations and economic feasibility. These additions have not yet been executed in Julia. Kernel and boundary tests are in `test/carbon.jl`.

The non-committed carbon grid and its simulation policies are not implemented yet. The existing two-dimensional non-committed scripts apply to flow damages; a carbon solution cannot be used as their `--source`. The next step is to add `sᶜ` to the state grid and the transport term `e*∂sᶜ` to all value equations. Under the existing hidden-deviation timing, emissions are frozen during an instantaneous hidden deviation, so carbon transport does not add a direct control term to the hidden policy maximisation.
