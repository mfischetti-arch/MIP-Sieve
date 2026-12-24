# MIP-Sieve

MIP-Sieve inspects a mixed-integer optimization instance before solving it. The first module to recognize a supported structure can replace the formulation and map the solution back to the original variables. The driver records which module accepted the instance and which one actually ran.

## Try a small example

Extract the source archive. Open PowerShell in the folder containing pyproject.toml. The reference environment is CPython 3.14.5 on 64-bit Windows.

```powershell
python -m venv .venv
$p = ".\.venv\Scripts\python.exe"
& $p -I -m pip install .
& $p -I -m pip check
& $p -I -m mip_sieve.base_demo
```

All three runs should give objective −2. The example uses HiGHS through SciPy and illustrates the small binary interface in Appendix A.

## Run the application tests

The integrated implementation requires Gurobi and an appropriate license. From the same directory run

```powershell
& $p -I -m pip install ".[gurobi]"
& $p -I -m pip check
& $p -I -B -m unittest discover -s tests
```

With TLS_DATA and TLS_ARCHIVE unset, expect 35 passing tests and two optional data checks skipped. The five examples in tests/test_verify_point.py exercise recognition and recovery on synthetic instances. For an installation using pinned wheel hashes see [Dependencies](DEPENDENCIES.md).

## Use your own instance

Use a fresh static single-objective minimization model without starts and a default environment. The base portfolio S1 tries facility location, allocation groups, bin packing and repeated choices in that order. Append trim loss for S2.

```python
import gurobipy as gp
from mip_sieve import tls_s2
from mip_sieve.application import run
from mip_sieve.portfolio import BASE
from mip_sieve.verify_point import check

modules = BASE + (("tls", tls_s2.recognize),)
with gp.Env() as env, gp.read("input.mps", env=env) as model:
    model.Params.Threads = 1
    model.update()
    with model.copy() as original:
        result = run(model, modules, env, 300)
        print(result.selected, result.used, result.status, result.reason)
        if result.point is not None:
            print("checked cost", check(original, result))
```

A fallback may leave little time for the original instance. Inspect the reason and status even when a solution is returned. The optional verifier was added after the experiments. It checks primal feasibility and cost in floating point outside the solver budget. Unsupported inputs and failed checks raise exceptions. It cannot certify optimality or dual bounds. See src/mip_sieve/verify_point.py for exclusions.

## Scope and extensions

The source archive includes the application modules, teaching interface, synthetic tests and a [guide for adding a module](skills/mip-sieve/SKILL.md). The wheel installs the Python library. Historical benchmark inputs, commercial solver binaries, cluster scripts and raw run archives are excluded. Running these tests does not reproduce the timing tables.

This is a research snapshot. Keep experimental modules in a separate branch and compare against an unchanged baseline. No support schedule or review of external contributions is promised. See CITATION.cff for citation information.

## License and archives

The source code, tests, documentation and module guide (`skills/mip-sieve/SKILL.md`) are released under the MIT License; see [LICENSE](LICENSE).

- Source repository: [https://github.com/mfischetti-arch/MIP-Sieve](https://github.com/mfischetti-arch/MIP-Sieve) (tag `v1.0.0`)
- Software archive (Zenodo): [doi:10.5281/zenodo.25386285](https://doi.org/10.5281/zenodo.25386285)
- Companion preprint (v2), Online Resource 1 and verification archives for Tables 6–9 (Zenodo): [doi:10.5281/zenodo.25598554](https://doi.org/10.5281/zenodo.25598554) (latest version concept DOI: [doi:10.5281/zenodo.25386286](https://doi.org/10.5281/zenodo.25386286); v1: [doi:10.5281/zenodo.25386287](https://doi.org/10.5281/zenodo.25386287); CC BY 4.0 for text and derived records; MIT for verification scripts)
