# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RoboDojo environment runtime for RLinf and RPent.

RoboDojo's Python code is a source tree whose top-level directories (``env``,
``src``, ``task``, ``utils``, ``env_cfg``) rely on being on ``PYTHONPATH`` and
run inside Isaac Sim. This package exposes:

* :data:`VENDORED_SOURCE_ROOT` and :func:`source_root`, resolving to the
  repository root in a checkout / editable install or to the packaged
  ``_source/`` mirror inside a built wheel.
* :mod:`robodojo_runtime.bridge`, the lazy simulator bridge (``NativeEnv``,
  ``CohortEnv``, ``VectorEnv``).
* Simulator dependency pins in ``pyproject.toml`` so downstream frameworks can
  depend on ``rlinf-robodojo-runtime`` directly.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "VENDORED_SOURCE_ROOT",
    "assets_root",
    "env_config_path",
    "source_root",
    "__version__",
]

__version__ = "0.3.0"

_PACKAGE_DIR = Path(__file__).resolve().parent
_WHEEL_SOURCE_ROOT = _PACKAGE_DIR / "_source"
_REPO_SOURCE_ROOT = _PACKAGE_DIR.parent

#: RoboDojo source tree: packaged under ``_source`` inside a built wheel,
#: or the repository root in a source checkout / editable install.
VENDORED_SOURCE_ROOT = (
    _WHEEL_SOURCE_ROOT
    if (_WHEEL_SOURCE_ROOT / "env" / "global_configs.py").is_file()
    else _REPO_SOURCE_ROOT
)


def source_root() -> Path:
    """Return the RoboDojo source root to put on ``PYTHONPATH``.

    ``ROBODOJO_SOURCE_ROOT`` wins when set, so a developer checkout can be used
    without reinstalling. The directory holds ``env/``, ``src/``, ``task/``,
    ``utils/`` and ``env_cfg/``, matching the repository root layout.
    """
    override = os.environ.get("ROBODOJO_SOURCE_ROOT")
    root = Path(override).expanduser() if override else VENDORED_SOURCE_ROOT
    return root.resolve()


def assets_root() -> Path:
    """Return the directory that holds RoboDojo scene data.

    Mirrors ``ROBODOJO_ASSETS_ROOT`` in ``env.global_configs``. RoboDojo reads
    ``<assets root>/Assets``; scene assets are downloaded separately.
    """
    override = os.environ.get("ROBODOJO_ASSETS_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return source_root()


def env_config_path() -> Path:
    """Return the directory holding RoboDojo's ``env_cfg/*.yml`` configurations."""
    return source_root() / "env_cfg"
