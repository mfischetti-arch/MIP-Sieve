# Experiments

This folder contains what is needed to check the tables of the paper *Beyond presolve: Recognizing and reformulating location, packing and trim loss models*, and to repeat its runs. The report [extended_results.pdf](extended_results.pdf) contains further tables and details. The two tasks are independent. Checking the tables takes a few seconds and needs no solver. The runs take days of one core.

## Check the tables

```powershell
python -B experiments/tables/results.py
```

The command prints every number of the tables as LaTeX macros, from the records of the runs in `records`. Each archive is compared with `records/SHA256SUMS` first. The assertions in `tables` state the claims that the paper makes in words, so a claim that does not follow from the records stops the program. `tables/report.py` prints longer tables in Markdown. NumPy is the only package required.

## Rebuild the inputs

The benchmark files belong to their authors and are not redistributed. This command downloads them, about 70 MB, and rebuilds the inputs in `experiments/data`, or in the folder named by the variable `MIP_SIEVE_DATA`:

```powershell
python -B experiments/prepare_data.py
```

| Source | Used for | List |
|---|---|---|
| [UflLib](https://www.algo.rwth-aachen.de/ufllib/) | Location, 30 KG inputs and 40 others | `panels/kg.json`, `panels/ufllib40.json` |
| [MINLPLib](https://www.minlplib.org) | Location, 28 `squfl` models | `panels/panel.json`, `panels/squfl14.json` |
| [FrontierOR](https://huggingface.co/datasets/frontieror/FrontierOR) | Location with side constraints, 8 models | `panels/panel.json` |
| [BPPLIB](https://github.com/mdelorme2/BPPLIB) | Packing, 52 and 40 weight vectors | `panels/panel.json`, `panels/packing20.json`, `panels/bpplib40.json` |
| [CBLIB](https://cblib.zib.de) | Trim loss, 6 `tls` files | `panels/trimloss.json` |

Every downloaded file is checked against the SHA-256 digest of the file used in the paper. The 80 models of `panel.json` come from a generator with fixed seeds, and their digests are checked as well. The step needs gurobipy, which writes the models, and `bsdtar` for the RAR archives of BPPLIB. `bsdtar` is the `tar` of Windows and macOS.

The two scans that only test recognition read whole collections. Set `MIPLIB_DIR` to a folder with the MIPLIB 2017 Collection, and give `cbf_scan.py` and `location_copies.py` a folder with the CBF files of CBLIB.

## Repeat the runs

Install the package with `pip install ".[gurobi]"` and work in this folder. All the runs use one thread, a limit of 300 seconds and seeds 0, 1 and 2, unless the table says otherwise. `--smoke`, where available, is a short trial.

| Program | Content | Records |
|---|---|---|
| `location_kg.py` | KG, side constraints, quadratic `squfl` | `first_campaign.tgz`, `out_exp1` |
| `location_ufllib.py` | Other UflLib inputs, perspective `squfl` | `additional_inputs.tgz`, `out_fup1` |
| `location_options.py` | Gurobi settings and tolerance, seed 0 | `solver_options.tgz` |
| `location_solvers.py`, `location_scip.py` | KG with Xpress and SCIP | `first_campaign.tgz`, `out_exp3b*` |
| `location_copies.py` | Copied variables, the CBLIB files `uflquad-psc` | `copied_variables.tgz` |
| `side_run.py`, `side_analyze.py` | Side constraints on 70 cost matrices | `side_constraints.tgz` |
| `benders_run.py` | Benders decomposition on KG and UflLib | `benders.tgz` |
| `packing_first.py` | Packing, first panel | `first_campaign.tgz`, `out_exp2` |
| `packing_additional.py` | Packing, 40 more vectors | `additional_inputs.tgz`, `out_fup2` |
| `packing_gcg.py` | GCG against SCIP | `additional_inputs.tgz`, `out_fup4_gcg` |
| `trimloss_solvers.py`, `trimloss_scip.py`, `trimloss_xpress.py` | Trim loss with four solvers | `first_campaign.tgz`, `out_exp3a*` |
| `recognition_rewritings.py` | Ten rewritings of small models | `first_campaign.tgz`, `out_exp4` |
| `recognition_miplib.py`, `cbf_scan.py` | Recognition only, MIPLIB 2017 and CBLIB | `additional_inputs.tgz`, `cblib_scan.tgz` |

For instance, the first command runs a quarter of the packing panel and the second a sixteenth of the other UflLib inputs:

```powershell
python -B packing_first.py --blade 0 --n-blades 4 --out-dir out_exp2
python -B location_ufllib.py --slot 0 --n-slots 16 --core 0 --out-dir out_fup1
```

`jobs/slurm_example.sh` shows how one machine with four cores runs four such parts. A program whose name ends in `_scip` or `_xpress` runs each case in a process of its own and collects the results with `--merge`.

The runs of the paper used these versions. A comparison of times needs the same versions and the same machine for all the methods.

| Solver | Version | Runs |
|---|---|---|
| Gurobi | 14.0.0 | Location, packing, trim loss |
| Xpress | 10.0.0 | Location, trim loss |
| SCIP | 10.0.2 | Location, trim loss |
| HiGHS | 1.16.1 | Trim loss |
| GCG with SCIP | 3.6 with 9.1 | Packing |

## Tests

```powershell
python -B -m unittest discover -s tests
```

They compare every formulation with complete enumeration or with the original model on small random inputs, including the Benders code and the side constraints.

## What to know before reading the code

- The programs are the ones that produced the records. Names, paths, comments and the reading of the input were changed for this release. `SOURCES.json` gives the digest of each program as it was run.
- Records keep the method names used during the runs. `Native_Def` is the input as written, `Persp_NoLink` is Drop, `Projected` is Project and `Sieve_v11` is the full packing procedure. Prefixes such as `r305`, `r346`, `fup` and `exp` only label parts of the panels.
- In the records of `recognition_rewritings.py` and `recognition_miplib.py`, v1.0 is the test of the library and v1.1 is an extended test that also accepts scaled and reversed rows. These labels are not versions of this software. The extended tests only answer yes or no and are not part of the library.
- The recovery in `mip_sieve.groups` refuses a point when an allocation outside the groups uses an opening that is almost zero, since rounding the opening would then violate a link. `side_constraints.py` rebuilds such points.
- The packing test of the library declines a model with a constant in its objective. `recognition_miplib.py` accepts one.
- The original Benders code of Fischetti, Ljubić and Sinnl (2017) is not distributed. The archive `benders.tgz` contains its results on our inputs.

## License

The programs are under the MIT License. The records in `records` and the lists in `panels` are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
