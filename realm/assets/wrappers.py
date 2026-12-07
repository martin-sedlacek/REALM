"""The object list and the wrappers built from it, host half (no pxr): one row per source mesh, one builder.

Every registry object is one row of ``realm/config/objects/objects.yaml`` (:data:`REGISTRY_FILE`), keyed by a
neutral name taken from its source: the NVIDIA SimReady folder name, ``palatial_<id>_<name>``, ``forgecad_<name>``,
or ``realm_<name>`` for REALM's own assets and procedural props. A row is data only:

  inputs    ``source`` (package URL or path), ``container`` (it holds things: convex-decomposition colliders and an
            open top), ``joints`` (an articulation: ``openable`` / ``toggle`` / ``lock`` roles, ``limits``,
            ``merge``, ``start_fraction``), ``turn`` (an articulated row's fixed orientation, rows of a rotation),
            ``hollow`` (a vessel's box-collider profile, native units) or ``procedural`` (a REALM prop: its
            ``size`` and primitive ``parts``);
  labels    ``category``, ``noun``, ``package`` (the SimReady package it wraps whole), ``domain`` (VSB-NOBJ:
            ``in_domain`` / ``out_of_domain`` / ``unlisted``), ``vessel``, ``license``, ``note``;
  measured  :data:`MEASURED`, written by ``python -m tooling.assets.record_wrappers`` from a build in source axes.

A row has no size: an object spawns at its task object's ``bounding_box``. ``realm.sim.wrapper_usd`` builds the
wrapper of (row, size, task colour): z up, metres, the source's axes permuted to best match the size
(:func:`axes`, a rule), centred on its bounds, one rigid body (or an articulation), convex colliders and a shared
physics material. The cache key (:func:`input_hash`) covers all three, so one row builds at several sizes.
Objects name a row by its logical path (:func:`logical_path`); ``realm.sim.wrapper_usd.resolve`` maps it to the
built file under ``<DATA_ROOT>/tmp/wrappers/<input hash>/``.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import urllib.parse

from realm.config.io import load_yaml
from realm.paths import DATA_ROOT, REPO_ROOT, simready_dirs

#: The one object list.
REGISTRY_FILE = REPO_ROOT / "realm/config/objects/objects.yaml"
#: Bump when the builder changes its output for unchanged rows (every cached wrapper is rebuilt).
WRAP_VERSION = 2
#: Row fields a wrapper is built from; the labels and the measured fields are not.
INPUTS = ("source", "container", "joints", "turn", "hollow", "procedural")
#: Task-object asset fields the wrapper is built with (its render colour).
TASK_INPUTS = ("rgb",)
#: Measured fields the record tool writes back from a fresh build in source axes (``None`` removes the field).
MEASURED = ("native_extent", "colliders", "approximation", "articulated", "centre_offset")
#: A logical wrapper path, under any root or macro: ``assets/objects/<key>/model.usda``.
LOGICAL = re.compile(r"(?:^|/)assets/objects/([^/]+)/model\.usda$")
HF_DATASETS = "https://huggingface.co/datasets/"
SECONDARY_USD_NAMES = ("payload", "material", "physics", "geometry", "look")
IDENTITY_AXES = (0, 1, 2)
#: :func:`best_axes` margins: a horizontal swap must beat the source's own axes by AXES_MARGIN_XY in summed
#: log scale, a change of the up axis by AXES_MARGIN_UP.
AXES_MARGIN_XY, AXES_MARGIN_UP = 0.1, 0.8


def load_registry(path=REGISTRY_FILE) -> dict:
    return load_yaml(Path(path).read_text())


def logical_path(key: str) -> str:
    "The path objects name row ``key`` by (relative to the REALM asset directory)."
    return f"assets/objects/{key}/model.usda"


def key_of(path: str, registry: dict) -> str | None:
    "Row key of a logical wrapper path (any root or macro prefix), or None."
    match = LOGICAL.search(str(path))
    return match.group(1) if match and match.group(1) in registry else None


def is_built(row: dict) -> bool:
    "Whether the builder makes this row's wrapper (False for a row naming its own file in ``usd``)."
    return "usd" not in row


def best_axes(src, target, margin_xy=AXES_MARGIN_XY, margin_up=AXES_MARGIN_UP) -> tuple:
    """Axis permutation p (new axis i <- source axis p[i]) minimising the per-axis log scale to ``target``.

    Must beat the identity by ``margin_xy`` (horizontal swaps) or ``margin_up`` (changing which axis is up)."""
    def cost(p):
        return sum(abs(math.log(target[i] / max(src[p[i]], 1e-6))) for i in range(3))

    base = cost(IDENTITY_AXES)
    better = [p for p in itertools.permutations(range(3)) if cost(p) < base - (margin_xy if p[2] == 2 else margin_up)]
    return tuple(min(better, key=cost)) if better else IDENTITY_AXES


def axes(row: dict, size=None) -> tuple:
    """How the wrapper of ``row`` at ``size`` permutes the source's axes (the rule): the best match of its native
    extent to ``size``. A procedural prop is authored in its own axes and an articulated row turned by its
    ``turn`` (its joints and links are recorded once), so neither is permuted."""
    native = row.get("native_extent")
    if size is None or not native or row.get("procedural") or row.get("joints") or not is_built(row):
        return IDENTITY_AXES
    size = [float(v) for v in size]
    return best_axes([float(v) for v in native], size) if min(size) > 0 else IDENTITY_AXES


def extent(row: dict, size=None) -> list | None:
    "The wrapper's extent at scale 1 (m) when built for ``size``: the native extent in :func:`axes` order."
    native = row.get("native_extent")
    if native is None:
        return None
    return [float(native[i]) for i in axes(row, size)]


def axes_matrix(perm) -> list:
    """Rows of the proper rotation taking source axis ``perm[i]`` onto axis i (``realm.sim.wrapper_usd.perm_quat``:
    a reflection is mirrored back in x): measured data in source axes times its transpose is in wrapper axes."""
    m = [[1.0 if perm[i] == j else 0.0 for j in range(3)] for i in range(3)]
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    if det < 0:
        m[0] = [-v for v in m[0]]
    return m


def pool_extent(row: dict, max_dim: float) -> list:
    "Size a pool draws ``row`` at (V-SC, VSB-NOBJ): its native extent, shrunk uniformly to at most ``max_dim``."
    native = [float(v) for v in row["native_extent"]]
    factor = min(1.0, max_dim / max(native))
    return native if factor >= 1.0 else [v * factor for v in native]


def build_inputs(row: dict, size=None, asset=None) -> dict:
    "What the wrapper of ``row`` at ``size`` (with the task object's ``asset`` colour) is built from."
    asset = asset or {}
    return {"version": WRAP_VERSION, **{k: row.get(k) for k in INPUTS}, "axes": list(axes(row, size)),
            **{k: asset.get(k) for k in TASK_INPUTS}}


def input_hash(inputs: dict) -> str:
    "Hash of :func:`build_inputs`."
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]


def cache_path(key: str, inputs: dict, root=None) -> Path:
    "Where the builder writes ``key``'s wrapper for ``inputs``: one folder per input hash, so builds never collide."
    return Path(root or DATA_ROOT) / "tmp/wrappers" / input_hash(inputs) / key / "model.usda"


def simready_package(folder, root=None):
    """The installed NVIDIA SimReady package ``folder`` an object row's source resolves to, or None: the first of
    :func:`realm.paths.simready_dirs` that exists (beside the registry root; without ``REALM_ASSET_DIR`` also the
    catalogue's ``$REALM_ASSET_ROOT/simready``). :func:`source_usd` resolves through here for the host check
    (``realm validate --assets``) and for the scene build alike."""
    return next((d for d in simready_dirs(folder, root or DATA_ROOT) if d.is_dir()), None)


def source_usd(url, root=None):
    "The local main USD of a row's ``source`` (fetched under the asset root), or None."
    root = Path(root or DATA_ROOT)
    if url.startswith(HF_DATASETS):
        rest = url[len(HF_DATASETS):]
        repo = "/".join(rest.split("/")[:2])
        folder = urllib.parse.unquote(rest.split("/tree/main/", 1)[1]) if "/tree/main/" in rest else ""
        path = root / "assets/third_party/hf" / repo.replace("/", "__") / folder
        if not path.exists() and repo == "nvidia/simready-assets" and folder:
            path = simready_package(folder, root) or path
    else:
        path = Path(url) if Path(url).is_absolute() else root / url
    if path.is_file():
        return path
    if not path.is_dir():
        return None
    # A package's main layer: the shallowest, shortest-named USD that is not one of its sublayers.
    usds = sorted(path.rglob("*.usd*"), key=lambda x: (len(x.parts), len(str(x))))
    main = [x for x in usds if not any(k in x.name.lower() for k in SECONDARY_USD_NAMES)]
    return (main or usds or [None])[0]


def missing_source(key: str, row: dict, root=None) -> str:
    "The refusal naming ``key``'s source when it is not under the asset root."
    return (f"registry object {key!r}: its source {row['source']} is not under the asset root "
            f"{root or DATA_ROOT}; run ./setup.sh --assets --data-path \"$REALM_DATA_PATH\" (it runs "
            f"python -m realm.assets.registry_fetch)")
