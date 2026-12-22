"""Compare the full replay to the compact reference summaries."""
import json
import sys
from pathlib import Path

import pandas as pd


def verify(output):
    folder = Path(__file__).resolve().parent / "reference"
    for check in sorted(folder.iterdir()):
        actual = output / check.name
        if check.suffix == ".csv":
            pd.testing.assert_frame_equal(
                pd.read_csv(actual), pd.read_csv(check),
                check_exact=False, atol=1e-9, rtol=1e-9,
            )
        elif check.suffix == ".json":
            if json.loads(actual.read_text()) != json.loads(check.read_text()):
                raise ValueError(f"Mismatch in {check.name}")
        else:
            continue
        print(f"Verified {check.name}")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
