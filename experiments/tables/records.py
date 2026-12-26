"""Archives with the records of the runs, checked against records/SHA256SUMS before use."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parent / "records"
PANELS = HERE.parent / "panels"
SUMS = dict(reversed(line.split()) for line in (RECORDS / "SHA256SUMS").read_text().splitlines())


def record(name):
    path = RECORDS / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != SUMS[name]:
        raise ValueError(f"{path} was changed")
    return path


FIRST, ADDITIONAL = record("first_campaign.tgz"), record("additional_inputs.tgz")
