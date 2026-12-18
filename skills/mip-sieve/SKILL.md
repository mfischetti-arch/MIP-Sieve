---
name: mip-sieve
description: Design, implement, test or review a MIP-Sieve preprocessing module with recognition, reformulation and recovery for application.run. Use for new modules, refusal cases, correctness audits and incremental comparisons.
---

# Add a module to MIP-Sieve

Start in the source checkout two levels above this directory. Read application.py, portfolio.py and one comparable module under src/mip_sieve. Import modules through mip_sieve. Use the application interface below unless explicitly asked for the small teaching example in sieve.py. Never mix their contracts.

## Define the mathematics before coding

- State the supported model class and a sufficient, checkable acceptance condition. Identify every domain, bound, row, objective term and side constraint on which it depends. Give one near miss that would invalidate the argument.
- Show that every original feasible point admits a compact point of no greater cost and that every compact integer-feasible point lifts to an original feasible point of no greater cost. Explain why compact lower bounds transfer, including constants. For claims of exact projection prove both inclusions. Distinguish preservation of optimal value from preservation of every solution.
- Specify numerical safeguards and a cheap size or work limit. If a necessary check is too expensive or inconclusive, decline. Never treat a nearly integral coefficient as exact without a proof.

## Implement a separate, opt-in module

Keep code, a brief English explanation and tests together under contrib/<module>/. Preserve the driver and published portfolios. Use trusted local code only. Request human review of both proof and implementation before enabling a module in a release.

1. Supply recognize(model). The driver updates a fresh static single-objective minimization model without starts, with default environment and supported settings. Inspect the input read-only. Use no instance names, known optima, LP solves, callbacks or solver tuning. Check unsupported features explicitly, including nonlinearity, general constraints, SOS and lazy rows. Account for all incidences of eliminated variables. Return None on refusal or a plan on acceptance. Recognition exceptions propagate.
2. Implement plan.compact(env) returning a new context-managed Gurobi model in env. Preserve the objective scale and offset. Leave optimization, timing and parameter transfer to the driver. Clean up on construction errors.
3. Implement plan.recover(model, small) returning only a finite NumPy vector of length model.NumVars in original column order. Handle any incumbent, including at a time limit. Check original bounds, integrality, constraints and objective. Raise ValueError on a failed check. The runner recomputes cost but does not check every original row. Never invent a bound or report optimality yourself. Avoid optional proof and packing-specific hooks.
4. Register locally via extended = portfolio.BASE + (("my_module", recognize),) and call application.run(model, extended, env, seconds). First acceptance stops recognition. A caught construction or recovery failure can trigger native solution with the remaining budget. Distinguish refusal, acceptance and actual use via probes, selected, used and reason.

## Try to falsify the module

- Test known positives and minimally perturbed negatives, unsupported data, permutations, extra rows, nonzero objective constants, infeasibility and exhausted budgets. Verify the input stays unchanged during recognition. Exercise the isolated module and its position after BASE. Check that the module actually ran.
- Independently enumerate small cases or use a separate reference formulation. Check lifted points and bounds on the original instance. Include nonoptimal feasible points where possible. Test a forced recovery failure and native fallback.
- Run the kit tests and your own tests. Report commands, versions, outcomes, skipped tests and limitations. Leave a reproducible example. Never present these checks as a proof or a timing study.
- For performance claims compare BASE with extended on identical fresh inputs, settings, seeds and inclusive budgets. Record refusals, overlap with earlier modules, overhead, fallback, bounds and timeouts on the full declared set as well as affected cases. Keep development cases identifiable.
