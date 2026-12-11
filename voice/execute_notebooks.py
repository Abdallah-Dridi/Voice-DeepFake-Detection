"""Execute with this interpreter even when system Jupyter has a different kernel."""

import json
import os
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from .audio import ROOT


def main():
    with tempfile.TemporaryDirectory() as temp:
        kernel = Path(temp) / "kernels" / "voice-local"
        kernel.mkdir(parents=True)
        (kernel / "kernel.json").write_text(
            json.dumps(
                dict(
                    argv=[
                        sys.executable,
                        "-m",
                        "ipykernel_launcher",
                        "-f",
                        "{connection_file}",
                    ],
                    display_name="Voice experiment",
                    language="python",
                )
            )
        )
        os.environ["JUPYTER_PATH"] = (
            temp + os.pathsep + os.environ.get("JUPYTER_PATH", "")
        )
        for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
            nb = nbformat.read(path, as_version=4)
            NotebookClient(
                nb,
                record_timing=False,
                timeout=600,
                kernel_name="voice-local",
                resources={"metadata": {"path": str(ROOT)}},
            ).execute()
            for cell in nb.cells:
                cell.metadata.pop("execution", None)
            nb.metadata.kernelspec = dict(
                name="python3", display_name="Python 3", language="python"
            )
            tmp = path.with_suffix(".partial")
            nbformat.write(nb, tmp)
            tmp.replace(path)
            print("Executed", path.name, flush=True)


if __name__ == "__main__":
    main()
