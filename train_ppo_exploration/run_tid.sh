#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: ./run_tid.sh [shell | train [PPO_ARGS...] | smoke | smoke-cpu | dashboard [LOGDIR] [PORT] | setup]
  shell      Open a Bash shell in the GPU container (default).
  train      Run model/train_ppo.py on CUDA with the supplied arguments.
  smoke      Run two GPU training updates under test_model/.
  smoke-cpu  Run two CPU training updates under test_model/.
  dashboard  Serve TensorBoard on localhost (defaults: model/runs, port 6006).
  setup      Install TensorBoard in the project-local container environment.

Run GPU commands inside a Slurm GPU allocation. Set TID_IMAGE to override
the default Duke OIT PyTorch SIF.
HELP
}

mode=${1:-shell}
if (( $# )); then shift; fi
case "$mode" in
    -h|--help) usage; exit 0 ;;
    train) ;;
    dashboard)
        if (( $# > 2 )); then usage >&2; exit 2; fi ;;
    shell|smoke|smoke-cpu|setup)
        if (( $# )); then usage >&2; exit 2; fi ;;
    *) usage >&2; exit 2 ;;
esac

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
image=${TID_IMAGE:-/opt/apps/containers/oit/jupyter/courses-jupyter-cuda.sif}
if [[ ! -r $image ]]; then
    printf 'Cannot read container image %s. Set TID_IMAGE to a readable SIF.\n' "$image" >&2
    exit 1
fi

container=(apptainer exec --cleanenv --bind "$root:/rl_training" --pwd /rl_training
    --env PYTHONNOUSERSITE=1,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1)
device=cuda
if [[ $mode == smoke-cpu ]]; then
    device=cpu
elif [[ $mode != dashboard && $mode != setup ]]; then
    container+=(--nv)
    if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
        container+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
    fi
fi
container+=("$image")
venv=/rl_training/.tid/tensorboard
python="$venv/bin/python"
if [[ $mode == setup ]]; then
    exec "${container[@]}" bash -ec '
        python3 -m venv --system-site-packages "$1"
        "$1/bin/python" -m pip install tensorboard==2.20.0
        touch "$1/.ready"
    ' bash "$venv"
fi
if [[ ! -f $root/.tid/tensorboard/.ready ]]; then
    printf 'Run ./run_tid.sh setup to install TensorBoard.\n' >&2
    exit 1
fi

case "$mode" in
    shell)
        exec "${container[@]}" bash -ec '
            export PATH="$1/bin:$PATH"
            exec bash --noprofile --norc -i
        ' bash "$venv"
        ;;
    train) exec "${container[@]}" "$python" -u model/train_ppo.py --tensorboard --device cuda "$@" ;;
    dashboard)
        exec "${container[@]}" "$python" -m tensorboard.main --host 127.0.0.1 \
            --logdir "${1:-model/runs}" --port "${2:-6006}"
        ;;
    smoke|smoke-cpu)
        mkdir -p -- "$root/test_model"
        run_dir=$(mktemp -d "$root/test_model/${mode}.XXXXXXXX")
        printf 'Test run output goes to %s\n' "$run_dir"
        exec "${container[@]}" "$python" -u model/train_ppo.py --smoke --tensorboard --device "$device" \
            --out /rl_training/test_model --name "${run_dir##*/}"
        ;;
esac
