# syntax=docker/dockerfile:1.7
# REALM on Isaac Lab main 85362ac33d (Isaac Sim 6.2, Python 3.12): Newton 1.9.0.dev0 / MuJoCo-Warp 3.17 (kitless) and
# PhysX (Isaac Sim 6.2's Kit), OVRTX 0.7. One image for both engines.
#
# Built on the clean Isaac Sim 6.2.0 image exactly as Isaac Lab main's docker/Dockerfile.base builds Isaac Lab:
#   - Isaac Sim at ${ISAACSIM_ROOT_PATH} (/isaac-sim), symlinked to ${ISAACLAB_PATH}/_isaac_sim
#   - Isaac Lab at ${ISAACLAB_PATH} (/workspace/isaaclab), installed from its uv.lock into the
#     uv venv at ${VIRTUAL_ENV} (/opt/isaaclab-venv), created on Kit's own interpreter
#   - uv on PATH with UV_PYTHON=${VIRTUAL_ENV}/bin/python, so `uv pip install` targets that venv
#   - runtime user `isaaclab` (uid 1000), MUJOCO_GL=disable
#   - the `ov` extra (ovphysx / ovrtx / ovstage: the kitless Newton + OVRTX path) and `test` (pytest)
#   - Kit's prebundled scipy repointed to the venv's (Isaac Lab repoints torch / warp / newton the same way)
# Then REALM itself at /app, the vendored openpi-client, moviepy + imageio-ffmpeg (video encoding; Isaac Lab
# deliberately leaves the FFmpeg binary out), huggingface_hub (asset fetch), pyyaml, pandas, pyarrow.
#
# No patches, no OmniGibson. Apptainer counterpart: .docker/realm.def -- keep the two in sync.
#
#   docker build -t realm:latest -f .docker/realm.Dockerfile .
#   ./scripts/run_docker.sh                    # binds the repo over /app, assets, logs, caches
#
# Python inside the container: `python` on PATH is the venv's interpreter, through
# /app/.docker/realm-entrypoint.sh, which also exports the Isaac Sim Kit variables the way
# `isaaclab.sh -p` does (needed when a preset launches Kit: --sim_preset physx / isaac_rtx).
FROM nvcr.io/nvidia/isaac-sim:6.2.0

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
LABEL description="REALM evaluation container: Isaac Lab main 85362ac33d (Newton 1.9, PhysX via Isaac Sim 6.2) + REALM at /app"

USER root
ARG ISAACLAB_SHA=85362ac33d8b44f4b3eaa3823d30f50854cd0c78
ARG UV_VERSION=0.12.9
ENV ISAACLAB_PATH=/workspace/isaaclab \
    ISAACSIM_ROOT_PATH=/isaac-sim \
    VIRTUAL_ENV=/opt/isaaclab-venv \
    UV_PROJECT_ENVIRONMENT=/opt/isaaclab-venv \
    UV_PYTHON=/opt/isaaclab-venv/bin/python \
    UV_HTTP_RETRIES=12 \
    UV_NO_SYNC=1 \
    PATH=/opt/isaaclab-venv/bin:$PATH \
    MUJOCO_GL=disable \
    HUB__ARGS__DETECT_ONLY=false \
    ACCEPT_EULA=Y \
    OMNI_KIT_ACCEPT_EULA=YES \
    DEBIAN_FRONTEND=noninteractive

# Isaac Lab main, as its docker/Dockerfile.base (uv, the carb shim, the venv on Kit's interpreter, the image extras).
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libglib2.0-0 ncurses-term cmake git curl wget ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && curl -fsSL "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
      | tar -xz -C /tmp \
 && install -m 755 /tmp/uv-x86_64-unknown-linux-gnu/uv /tmp/uv-x86_64-unknown-linux-gnu/uvx /usr/local/bin/ \
 && git clone --filter=blob:none https://github.com/isaac-sim/IsaacLab.git "${ISAACLAB_PATH}" \
 && git -C "${ISAACLAB_PATH}" checkout -q "${ISAACLAB_SHA}" \
 && rm -rf "${ISAACLAB_PATH}/.git" \
 && ln -sfn "${ISAACSIM_ROOT_PATH}" "${ISAACLAB_PATH}/_isaac_sim" \
 && find "${ISAACLAB_PATH}" -type f -name "*.sh" -exec sed -i 's/\r$//' {} + \
 && /bin/bash "${ISAACLAB_PATH}/docker/scripts/install_carb_env_shim.sh" "${ISAACSIM_ROOT_PATH}" \
 && (groupadd --non-unique --gid 1000 isaaclab || true) \
 && (useradd --non-unique --uid 1000 --gid 1000 -M -l -s /bin/bash -d /root isaaclab || true) \
 && UV_PYTHON="${ISAACSIM_ROOT_PATH}/kit/python/bin/python3" UV_PYTHON_PREFERENCE=only-system uv venv --seed "${VIRTUAL_ENV}" \
 && mkdir -p "${ISAACSIM_ROOT_PATH}/kit/cache" /root/.cache/ov /root/.cache/pip /root/.cache/nvidia/GLCache \
      /root/.nv/ComputeCache /root/.nvidia-omniverse/logs /root/.local/share/ov/data /root/Documents
WORKDIR /workspace/isaaclab
RUN --mount=type=cache,target=/root/.cache/uv \
    IMAGE_EXTRAS="--extra sb3 --extra skrl --extra rl-games --extra rsl-rl --extra viser --extra rerun --extra mimic --extra teleop --extra test --extra tetrahedralization --extra ov" \
 && uv sync --frozen --inexact ${IMAGE_EXTRAS} --no-install-workspace --no-install-package imageio-ffmpeg \
 && (uv run --project "${ISAACLAB_PATH}" --no-sync python "${ISAACLAB_PATH}/tools/install_deps.py" apt "${ISAACLAB_PATH}/source" || true) \
 && (apt-get -y autoremove || true) && (apt-get clean || true) && rm -rf /var/lib/apt/lists/* \
 && uv sync --frozen --inexact ${IMAGE_EXTRAS} --no-install-package imageio-ffmpeg \
 && uv run --project "${ISAACLAB_PATH}" --no-sync python -c \
      "from isaaclab.cli.prebundles import repoint_prebundle_packages; repoint_prebundle_packages()"
# Kit's omni.pip.compute prebundles scipy 1.17 ahead of the venv's 1.18 on Kit's sys.path; REALM imports scipy before
# Kit starts, so a PhysX run mixed the two (scipy._cyutility ImportError). Repoint them to the venv. (Kit's own OpenUSD
# 25.11 is the one a Kit run loads, provided no `pxr` is imported before Kit starts: the venv's usd-exchange 3.0.1
# vendors OpenUSD 26.08 for the kitless path.)
RUN SITE=/opt/isaaclab-venv/lib/python3.12/site-packages \
 && for pb in $(find "${ISAACSIM_ROOT_PATH}/exts" "${ISAACSIM_ROOT_PATH}/extscache" -type d -name pip_prebundle); do \
      for pkg in scipy scipy.libs; do \
        if [ -d "$pb/$pkg" ] && [ ! -L "$pb/$pkg" ] && [ -d "$SITE/$pkg" ]; then \
          rm -rf "$pb/$pkg" && ln -s "$SITE/$pkg" "$pb/$pkg" && echo "repointed $pb/$pkg"; fi; \
      done; \
    done

# Mount points. /data/realm_assets is REALM_ASSET_ROOT (SimReady mirrors + nucleus pack), /logs the
# run artifacts. Both are expected to be bind-mounted; they exist here so an unmounted run fails on
# a missing asset rather than a missing directory, and so a bind inherits a sane owner.
RUN mkdir -p /data/realm_assets /logs /app \
 && chown -R isaaclab:isaaclab /data /logs /app

# REALM's Python dependencies, into the Isaac Lab venv. Installed BEFORE the source copy so edits to
# realm/ do not invalidate this layer. `uv pip` resolves against what the venv already holds; the
# version guards in the smoke test below fail the build if torch / numpy ever get moved by this.
COPY --chown=isaaclab:isaaclab packages/openpi-client /opt/openpi-client
COPY .docker/requirements.txt /opt/realm-requirements.txt
COPY .docker/control-requirements.lock /opt/realm-control-requirements.lock
RUN uv venv --python "${VIRTUAL_ENV}/bin/python" /opt/realm-control-venv \
 && uv pip install --no-config --python /opt/realm-control-venv/bin/python -r /opt/realm-control-requirements.lock
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install \
      /opt/openpi-client \
      -r /opt/realm-requirements.txt \
 && find "${VIRTUAL_ENV}" \! -user isaaclab -exec chown isaaclab:isaaclab {} + \
 && chown -R isaaclab:isaaclab "${ISAACLAB_PATH}"

COPY --chown=isaaclab:isaaclab . /app
RUN chmod +x /app/.docker/realm-entrypoint.sh /app/scripts/*.sh

ENV PYTHONPATH=/app \
    REALM_REPO=/app \
    REALM_ASSET_ROOT=/data/realm_assets \
    REALM_LOG_DIR=/logs \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8

# Build-time smoke: the host-importable core and the Isaac Lab stack import, the pins the venv was
# locked with are intact, and every runtime dependency REALM adds is present. No GPU, no Kit.
RUN /app/.docker/realm-entrypoint.sh python - <<'PY'
import importlib.metadata as m
import numpy, torch, yaml, pandas, pyarrow, moviepy, imageio_ffmpeg, huggingface_hub, openpi_client, casadi
import realm_policy_clients.airoa0, realm_policy_clients.unifolm, realm_policy_clients.dreamzero
import isaaclab, isaaclab_newton, isaaclab_physx, isaaclab_ov
import newton, mujoco_warp
import realm.environments.spec, realm.rollout, realm.eval, realm.evaluation_cli
import realm.robots.manipulators, realm.environments.shared_planner
assert torch.__version__.startswith("2.11"), torch.__version__
assert int(numpy.__version__.split(".")[0]) >= 2, numpy.__version__
assert m.version("newton").startswith("1.9"), m.version("newton")
print("isaaclab", m.version("isaaclab"), "| newton", m.version("newton"), "| mujoco-warp", m.version("mujoco-warp"),
      "| torch", torch.__version__, "| numpy", numpy.__version__, "| ffmpeg", imageio_ffmpeg.get_ffmpeg_exe())
PY
RUN /app/.docker/realm-entrypoint.sh python -m pytest -q \
    /app/tests/test_manipulator_usd.py /app/tests/test_yam_usd.py /app/tests/test_unitree_usd.py \
    /app/tests/test_prepared_assets.py /app/tests/test_droid_torch.py /app/tests/test_sim_snapshots.py \
    /app/tests/test_fluid_usd.py \
    /app/tests/test_droid_mujoco.py::test_droid_reference_model_has_seven_joints_and_correct_coriolis_properties \
    /app/tests/test_droid_mujoco.py::test_batched_reference_dynamics_are_bitwise_per_env_and_do_not_leak_state \
    /app/tests/test_droid_mujoco.py::test_batched_dynamics_pipeline_is_bitwise_equal_to_original_full_forward

RUN PYTHONPATH=/app MUJOCO_GL=disable /opt/realm-control-venv/bin/python -m pytest -q --noconftest /app/tests/test_droid_mujoco.py

USER isaaclab
WORKDIR /app
ENTRYPOINT ["/app/.docker/realm-entrypoint.sh"]
CMD ["/bin/bash"]
