"""Integration test to ensure all notebooks execute successfully."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import pytest
from jupyter_client.kernelspec import KernelSpecManager
from nbclient.client import NotebookClient


@pytest.mark.integration
def test_all_notebooks_execute_without_errors() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    notebook_dir = repo_root / "notebooks"
    notebook_paths = sorted(notebook_dir.glob("*.ipynb"))

    assert notebook_paths, "No notebooks found under notebooks/"

    kernel_name = "mandorlo-test"
    with TemporaryDirectory() as tmp_dir:
        prefix = Path(tmp_dir)
        kernel_source_dir = prefix / "kernel-source"
        kernel_source_dir.mkdir(parents=True, exist_ok=True)

        kernel_json = {
            "argv": [
                sys.executable,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            "display_name": "Mandorlo Test Kernel",
            "language": "python",
        }
        (kernel_source_dir / "kernel.json").write_text(
            json.dumps(kernel_json),
            encoding="utf-8",
        )

        ksm = KernelSpecManager()
        ksm.install_kernel_spec(
            source_dir=str(kernel_source_dir),
            kernel_name=kernel_name,
            user=False,
            prefix=str(prefix),
        )

        os.environ["JUPYTER_PATH"] = str(prefix / "share" / "jupyter")

        for notebook_path in notebook_paths:
            with notebook_path.open("r", encoding="utf-8") as notebook_file:
                notebook = nbformat.read(notebook_file, as_version=4)

            client = NotebookClient(
                notebook,
                timeout=120,
                kernel_name=kernel_name,
                resources={"metadata": {"path": str(repo_root)}},
            )
            client.execute()
