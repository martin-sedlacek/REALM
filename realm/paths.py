"""The run log-directory convention and the path variables, read in one place (no simulator imports)."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from realm.config.io import load_yaml

REPO_ENV, ASSET_ROOT_ENV, NUCLEUS_ENV = "REALM_REPO", "REALM_ASSET_ROOT", "REALM_NUCLEUS_DIR"
DEFAULT_ASSET_ROOT = "/data/realm_assets"

REPO_ROOT = Path(__file__).resolve().parents[1]
#: The host's asset root (``realm_assets/``, the container's ``/data/realm_assets``) for host tools and tests:
#: ``$REALM_ASSET_ROOT_HOST``, else ``asset_root`` of :data:`HOST_PATHS`, else the checkout's ``data/realm_assets``
#: (``setup.sh --assets``' default data path).
HOST_ASSET_ROOT_ENV = "REALM_ASSET_ROOT_HOST"
#: The host data roots of the cluster this checkout is developed on (``null``: none); the release cut writes nulls.
HOST_PATHS = REPO_ROOT / "realm/config/host_paths.yaml"
BIMANUAL_ROOT_ENV = "REALM_BIMANUAL_ROOT"
#: The SimReady catalogue's folder under the asset root (``setup.sh --assets``, ``realm.assets.fetch``).
SIMREADY_SUBDIR = "simready"


def asset_root_of(environ: Mapping[str, str]) -> Path:
    "``$REALM_ASSET_ROOT`` in ``environ`` (default :data:`DEFAULT_ASSET_ROOT`), expanded: the catalogue's root."
    root = environ.get(ASSET_ROOT_ENV)
    return Path(os.path.expanduser(DEFAULT_ASSET_ROOT if root is None else root))


def simready_dirs(folder: str, registry_root, environ: Optional[Mapping[str, str]] = None) -> list:
    """Where the installed SimReady package ``folder`` of an object row's source may be, in order: beside the
    registry root (``<root>/../simready/<folder>``), and, only when ``REALM_BIMANUAL_ROOT`` is not set, under the
    catalogue's own root (``$REALM_ASSET_ROOT/simready/<folder>``). ``environ`` defaults to this process's."""
    environ = ENVIRON if environ is None else environ
    out = [Path(registry_root).parent / SIMREADY_SUBDIR / folder]
    if BIMANUAL_ROOT_ENV not in environ:
        out.append(asset_root_of(environ) / SIMREADY_SUBDIR / folder)
    return out


def bimanual_root(environ: Mapping[str, str]) -> Path:
    """The object-list registry's install root (its sources, rooms, HDRIs): ``$REALM_BIMANUAL_ROOT`` when set;
    else ``$REALM_ASSET_ROOT/bimanual`` when that holds ``assets/`` (``setup.sh --assets`` installs it there, and
    ``scripts/run_apptainer.sh`` points the container at it by the same test); else the checkout's
    ``custom_assets/bimanual``. One rule for host tools and the runtime, so ``realm validate --assets`` checks the
    files a scene build loads."""
    if BIMANUAL_ROOT_ENV in environ:
        return Path(environ[BIMANUAL_ROOT_ENV])
    candidate = asset_root_of(environ) / "bimanual"
    if (candidate / "assets").is_dir():
        return candidate
    return REPO_ROOT / "custom_assets/bimanual"


#: This process's environment (live), the one place this module reads it from.
ENVIRON = os.environ
#: :func:`bimanual_root` of this process's environment.
DATA_ROOT = bimanual_root(ENVIRON)


def host_path(name: str) -> Optional[Path]:
    "A host data root of :data:`HOST_PATHS` (``asset_root``, ``simready_mirror``, ``droid_dataset``); None when unset."
    value = (load_yaml(HOST_PATHS.read_text()) or {}).get(name) if HOST_PATHS.is_file() else None
    return None if value is None else Path(value)


def host_asset_root(environ: Mapping[str, str]) -> Path:
    "The host's asset root in ``environ`` (:data:`HOST_ASSET_ROOT_ENV`): the variable as set, else its host default."
    value = environ.get(HOST_ASSET_ROOT_ENV)
    if value is not None:
        return Path(value)
    return host_path("asset_root") or REPO_ROOT / "data/realm_assets"


def run_log_dir(log_root, experiment_name, model_name, run_id=None):
    """``<log_root>/<experiment_name>[/<model_name>][/<run_id>]``, joined as given (None drops a part)."""
    return os.path.join(*(str(part) for part in (log_root, experiment_name, model_name, run_id) if part is not None))


@dataclass(frozen=True)
class Paths:
    "Each variable as set (None: unset); every reader applies its own default."
    repo: Optional[str] = None
    asset_root: Optional[str] = None
    nucleus: Optional[str] = None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> "Paths":
        return cls(environ.get(REPO_ENV), environ.get(ASSET_ROOT_ENV), environ.get(NUCLEUS_ENV))
