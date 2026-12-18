# Dependencies

The source archive and library wheel contain project code only. Install dependencies separately. The following licenses refer to the inspected distributions. Their own notices govern bundled components.

| Package | Version | Purpose | License or terms |
|---|---|---|---|
| NumPy | 2.5.1 | Arrays | BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0 |
| SciPy | 1.18.0 | Scientific routines and HiGHS via milp | BSD-3-Clause and bundled notices |
| gurobipy | 13.0.3 | Optional application driver and tests | [Gurobi terms](https://www.gurobi.com/product/pricing-and-licensing/) |
| setuptools | 84.2.1 | Build | MIT |
| wheel | 0.48.0 | Build | MIT |
| packaging | 26.4 | Build dependency | Apache-2.0 or BSD-2-Clause |

Use your own authorized solver installation. A successful small example says nothing about license limits for benchmark instances. The teaching example requires neither gurobipy nor a Gurobi license.

## Reference installation with wheel hashes

These locks cover Windows x86-64, CPython 3.14 with the standard GIL. Other platforms need their own wheel hashes. Run from the extracted source tree in a fresh virtual environment. Omit the gurobi lock for the teaching example.

```powershell
python -m venv .venv
$p = ".\.venv\Scripts\python.exe"
& $p -I -m pip install --only-binary=:all: --require-hashes -r core.lock -r gurobi.lock
& $p -I -m pip install --no-build-isolation --no-deps --no-index .
& $p -I -m pip check
```

The Python version floor in the package metadata follows dependency requirements. Only the reference configuration above was tested.

