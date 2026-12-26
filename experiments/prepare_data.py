"""Download the public benchmark files and rebuild the inputs of the experiments. No solver runs.

python prepare_data.py [--cache FOLDER] [--out FOLDER] [--only NAME ...]

Files come from UflLib, BPPLIB, MINLPLib, CBLIB and FrontierOR, whose own terms apply. Nothing is redistributed here.
Each member is checked against the SHA-256 digest recorded in panels/. The generated models are checked against a
digest of their data, since the text written by the solver may change with its version. A file already in the cache
is not downloaded again. The BPPLIB archives are in RAR format: bsdtar must be on the path (tar on Windows and macOS).
"""
import argparse
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import gurobipy as gp
import numpy as np

HERE = Path(__file__).resolve().parent
UFLLIB = "https://www.algo.rwth-aachen.de/ufllib/data/"
BPPLIB = "https://raw.githubusercontent.com/mdelorme2/BPPLIB/fc3aa784a3b14282fc591d710f056abc1b1451c3/Instances/Benchmarks/"
MINLPLIB = "https://www.minlplib.org/lp/"
CBLIB = "https://cblib.zib.de/download/all/"
FRONTIER = "https://huggingface.co/datasets/frontieror/FrontierOR/resolve/ef42a2eac13595453f986d9df0b62e86e75ab596/tasks/fischetti2017/instance/"
SIDE_CASES = dict(quota250=250, quota500=500, one=0, all=0)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def listing(name):
    return json.loads((HERE / "panels" / name).read_text(encoding="utf-8"))


def fetch(url, cache):
    path = cache / urllib.parse.unquote(url.rsplit("/", 1)[1])
    if not path.exists():
        print("download", url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            blob = r.read()
        path.write_bytes(blob)
    return path


def write_zip(path, blobs):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, blob in blobs.items():
            z.writestr(name, blob)
    print("written", path, len(blobs), flush=True)


class Packing:
    """Weight vectors of BPPLIB by name of the source archive and path inside it."""

    def __init__(self, cache, tmp):
        self.cache, self.tmp = cache, tmp

    def text(self, archive, key):
        folder = self.tmp / archive
        if not folder.exists():
            folder.mkdir()
            tar = shutil.which("bsdtar") or shutil.which("tar")
            subprocess.run([tar, "-xf", str(fetch(BPPLIB + archive + ".rar", self.cache)), "-C", str(folder)], check=True)
        return (folder / key).read_bytes()


def bins(n, cap, weights):
    """Bins used by best fit decreasing."""
    free = []
    for weight in sorted(weights, reverse=True):
        _, j = min(((gap - weight, i) for i, gap in enumerate(free) if gap >= weight), default=(0, len(free)))
        if j == len(free):
            free.append(cap)
        free[j] -= weight
    return len(free)


def packing_model(text, kind, key, path, env):
    """Assignment model. Type plain has permuted rows and columns, L and T have ordered bins."""
    n, cap, *w = map(int, text.split())
    assert n == len(w) <= 300 and 0 < min(w) <= max(w) <= cap
    k = bins(n, cap, w)
    with gp.Model(env=env) as m:
        x = m.addVars(n, k, vtype="B")
        z = m.addVars(k, vtype="B", obj=1)
        m.addConstrs(x.sum(i, "*") == 1 for i in range(n))
        m.addConstrs(gp.quicksum(w[i] * x[i, j] for i in range(n)) <= cap * z[j] for j in range(k))
        m.write(path)
    with gp.read(path, env=env) as m:
        if kind == "plain":
            rng = random.Random("152-" + key)
            rows, cols = list(range(m.NumConstrs)), list(range(m.NumVars))
            rng.shuffle(rows)
            rng.shuffle(cols)
            with gp.Model(env=env) as new:
                v = new.addMVar(len(cols), obj=np.asarray(m.getAttr("Obj"))[cols], vtype="B")
                new.addMConstr(m.getA().tocsr()[rows][:, cols], v, np.asarray(m.getAttr("Sense"))[rows],
                               np.asarray(m.getAttr("RHS"))[rows])
                new.write(path)
            return
        cols = m.getVars()
        z = cols[-k:]
        m.addConstrs(z[j] <= z[j - 1] for j in range(1, k))
        if kind == "L":
            m.addConstrs(cols[i * k + j] <= z[j] for i in range(n) for j in range(k))
        else:
            for i in range(min(n, k)):
                for j in range(i + 1, k):
                    cols[i * k + j].UB = 0
        m.write(path)


def side_model(f, c, case, path, env, seed=282):
    """Location with staff variables and a zone quota or facility capacities, in a random order."""
    n, m = c.shape
    k = SIDE_CASES[case]
    rng = np.random.default_rng(seed)
    with gp.Model(env=env) as model:
        a = rng.permutation(n + 2 * n * m + 2)
        y = a[:n]
        x, z = a[n:n + 2 * n * m].reshape(2, n, m)
        h = a[n + 2 * n * m:]
        v = model.addVars(len(a))
        for i in range(n):
            v[y[i]].VType = "B"
            v[y[i]].UB = 1
            v[y[i]].Obj = f[i]
            for j in range(m):
                v[x[i, j]].UB = 1
                v[z[i, j]].Obj = c[i, j]
        for i in h:
            v[i].VType = "I"
            v[i].Obj = 5
        for idx in rng.permutation((2 * n + 1) * m):
            i, j = divmod(int(idx), m)
            if i == 2 * n:
                model.addConstr(gp.quicksum(v[t] for t in x[:, j]) == 1)
            elif i < n:
                model.addConstr(v[x[i, j]] <= v[y[i]])
            else:
                i -= n
                model.addQConstr(v[x[i, j]] ** 2 <= v[y[i]] * v[z[i, j]])
        for g in range(2):
            model.addConstr(gp.quicksum(v[t] for t in y[g::2]) <= 2 * v[h[g]])
        model.addConstr(v[h[0]] + v[h[1]] <= 2 * n // 5)
        for j in range(k):
            model.addConstr(gp.quicksum(v[t] for t in x[::2, j]) >= .5)
        model.update()
        if not k:
            cols = model.getVars()
            for i in range(1 if case == "one" else n):
                model.addConstr(gp.quicksum(cols[t] for t in x[i]) <= (10 if case == "one" else 100))
        model.write(path)


def digest(path, env):
    """Digest of the data of a model file, in the order of its rows and columns."""
    h = hashlib.sha256()
    with gp.read(path, env=env) as m:
        A = m.getA().tocsr()
        A.sort_indices()
        h.update(repr((m.NumVars, m.NumConstrs, m.NumQConstrs, m.ModelSense, m.ObjCon)).encode())
        h.update("".join(m.getAttr("VType")).encode() + "".join(m.getAttr("Sense")).encode())
        for k in ("LB", "UB", "Obj", "RHS"):
            h.update(np.asarray(m.getAttr(k), dtype="<f8").tobytes())
        h.update(A.indptr.astype("<i8").tobytes() + A.indices.astype("<i8").tobytes() + A.data.astype("<f8").tobytes())
        for q in m.getQConstrs():
            e = m.getQCRow(q)
            line = sorted((min(a, b), max(a, b), t) for a, b, t in
                          ((e.getVar1(i).index, e.getVar2(i).index, e.getCoeff(i)) for i in range(e.size())))
            assert e.getLinExpr().size() == 0
            h.update(repr((q.QCSense, q.QCRHS, line)).encode())
    return h.hexdigest()


def checked(blob, want, name):
    if sha(blob) != want:
        raise SystemExit(f"{name} differs from the file used in the paper")
    return blob


def make_kg(out, cache, tmp, env):
    blobs = {}
    rows = listing("kg.json")
    for tag in ("sym", "asym"):
        with tarfile.open(fetch(f"{UFLLIB}KoerkelGhosh-{tag}.tbz2", cache)) as t:
            for r in rows:
                if r["archive"] == tag:
                    blobs[r["key"]] = checked(t.extractfile(r["member"]).read(), r["sha"], r["key"])
    write_zip(out / "kg.zip", blobs)


def make_ufllib40(out, cache, tmp, env):
    d = listing("ufllib40.json")
    blobs = {}
    for r in d["instances"]:
        with tarfile.open(fetch(UFLLIB + r["archive"], cache)) as t:
            blobs[r["raw_member_in_zip"]] = checked(t.extractfile(r["member"]).read(), r["raw_sha256"], r["id"])
    write_zip(out / d["zip_file"], blobs)


def make_packing(out, cache, tmp, env):
    lib = Packing(cache, tmp)
    d = listing("bpplib40.json")
    write_zip(out / d["zip_file"], {r["zip_member"]: checked(lib.text(r["archive"], r["relpath"]), r["raw_sha256"], r["id"])
                                    for r in d["vectors"]})
    write_zip(out / "packing20.zip", {r["key"]: checked(lib.text(r["group"], r["key"]), r["sha"], r["key"])
                                      for r in listing("packing20.json")})


def make_panel(out, cache, tmp, env):
    lib = Packing(cache, tmp)
    blobs, rows = {}, []
    for r in listing("panel.json"):
        path = str(tmp / r["file"])
        if r["kind"] in ("plain", "L", "T"):
            text = checked(lib.text(r["archive"], r["source"]), r["text_sha"], r["source"]).decode()
            packing_model(text, r["kind"], r["source"], path, env)
        elif r["kind"] in ("persp", "quadratic"):
            Path(path).write_bytes(checked(fetch(MINLPLIB + Path(r["source"]).name, cache).read_bytes(), r["sha"], r["source"]))
        else:
            i, case = r["source"].split("-")
            d = json.loads(checked(fetch(FRONTIER + r["data"], cache).read_bytes(), r["data_sha"], r["data"]))
            side_model(np.array(d["opening_costs"], float), np.array(d["allocation_costs"], float), case, path, env)
        blob = Path(path).read_bytes()
        if sha(blob) != r["sha"] and digest(path, env) != r["digest"]:
            raise SystemExit(f"{r['kind']} {r['source']} differs from the model used in the paper")
        blobs[r["file"]] = blob
        rows.append(dict(kind=r["kind"], source=r["source"], file=r["file"], sha=sha(blob)))
        os.remove(path)
    write_zip(out / "panel.zip", blobs)
    (out / "panel.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def make_trimloss(out, cache, tmp, env):
    for r in listing("trimloss.json"):
        (out / r["file"]).write_bytes(checked(fetch(CBLIB + r["file"], cache).read_bytes(), r["sha"], r["file"]))
    print("written", out, "trim loss files", flush=True)


STEPS = dict(kg=make_kg, ufllib40=make_ufllib40, packing=make_packing, panel=make_panel, trimloss=make_trimloss)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("MIP_SIEVE_DATA", HERE / "data")))
    ap.add_argument("--cache", type=Path, help="downloaded files, by default OUT/downloads")
    ap.add_argument("--only", nargs="+", choices=list(STEPS), default=list(STEPS))
    a = ap.parse_args()
    cache = a.cache or a.out / "downloads"
    a.out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td, gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", 1)
        env.start()
        for name in a.only:
            STEPS[name](a.out, cache, Path(td), env)


if __name__ == "__main__":
    main()
