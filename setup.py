"""Build hook that mirrors RoboDojo source trees into wheel package data."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_SOURCE_TREES = ("env", "env_cfg", "scripts", "src", "task", "utils")
_EXCLUDED_DIRS = {"__pycache__", ".git", ".pytest_cache", ".ruff_cache", "logs"}
_EXCLUDED_SUFFIXES = (".pyc", ".pyo")


class build_py(_build_py):
    """Mirror top-level RoboDojo trees into ``robodojo_runtime/_source`` for wheel builds."""

    def _source_files(self) -> list[tuple[Path, Path]]:
        repo_root = Path(__file__).resolve().parent
        target_root = Path(self.build_lib) / "robodojo_runtime" / "_source"
        pairs: list[tuple[Path, Path]] = []
        for tree in _SOURCE_TREES:
            src_dir = repo_root / tree
            if not src_dir.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(src_dir):
                dirnames[:] = sorted(d for d in dirnames if d not in _EXCLUDED_DIRS)
                rel_dir = Path(dirpath).relative_to(repo_root)
                for filename in sorted(filenames):
                    if filename.endswith(_EXCLUDED_SUFFIXES):
                        continue
                    pairs.append((Path(dirpath) / filename, target_root / rel_dir / filename))
        return pairs

    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        for src, dst in self._source_files():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def get_outputs(self, include_bytecode: bool = True) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        if not getattr(self, "editable_mode", False):
            outputs.extend(str(dst) for _, dst in self._source_files())
        return outputs


setup(cmdclass={"build_py": build_py})
