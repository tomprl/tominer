#!/usr/bin/env bash
# Rootless Podman/Docker NVIDIA CDI smoke launcher.
set -euo pipefail

RUNTIME="${CONTAINER_RUNTIME:-podman}"
IMAGE="${TOMINER_NVIDIA_IMAGE:-localhost/tominer-nvidia:latest}"

if ! command -v "${RUNTIME}" >/dev/null 2>&1; then
    echo "error: container runtime '${RUNTIME}' not found (set CONTAINER_RUNTIME=docker|podman)" >&2
    exit 1
fi

STATE_DIR="${TOMINER_CONTAINER_STATE_DIR:-/tmp}"
EXTRA_ARGS=("$@")
if [[ ${#EXTRA_ARGS[@]} -eq 0 ]]; then
    EXTRA_ARGS=(--list-devices --json)
fi

HAS_STATE_DIR=0
for arg in "${EXTRA_ARGS[@]}"; do
    if [[ "${arg}" == "--state-dir" || "${arg}" == --state-dir=* ]]; then
        HAS_STATE_DIR=1
        break
    fi
done
case "${EXTRA_ARGS[0]}" in
    init-config|tune|self-test|help|-h|--help|-V|--version) ;;
    *)
        if [[ ${HAS_STATE_DIR} -eq 0 ]]; then
            EXTRA_ARGS=(--state-dir "${STATE_DIR}" "${EXTRA_ARGS[@]}")
        fi
        ;;
esac

exec "${RUNTIME}" run --rm \
    --security-opt=no-new-privileges \
    --cap-drop=ALL \
    --device nvidia.com/gpu=all \
    -e CUDA_MODULE_LOADING=LAZY \
    -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e "TOMINER_STATE_DIR=${STATE_DIR}" \
    --read-only \
    --tmpfs /tmp:rw,noexec,nosuid,size=64m \
    "${IMAGE}" "${EXTRA_ARGS[@]}"
