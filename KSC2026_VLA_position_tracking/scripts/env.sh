# Source me from the repository root: paths used by training, evaluation and the probe.
#   source scripts/env.sh
# Override any variable by exporting it before sourcing.
export REPO_ROOT=${REPO_ROOT:-$(pwd)}
export MODELS_DIR=${MODELS_DIR:-${REPO_ROOT}/models}                   # Qwen3-VL-2B-Instruct/, vjepa2-vitl-fpc64-256/
export VLA_JEPA_PRETRAIN=${VLA_JEPA_PRETRAIN:-${MODELS_DIR}/VLA-JEPA-pretrain.pt}  # public VLA-JEPA pretrain checkpoint
export LIBERO_DATA=${LIBERO_DATA:-${REPO_ROOT}/data/libero}            # LeRobot-format LIBERO (libero_all mix)
export LIBERO_HOME=${LIBERO_HOME:-${REPO_ROOT}/third_party/LIBERO}     # LIBERO source tree (simulator)
export RUNS_ROOT=${RUNS_ROOT:-${REPO_ROOT}/runs}                       # training outputs and rollout logs
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=${REPO_ROOT}:${LIBERO_HOME}${PYTHONPATH:+:${PYTHONPATH}}
export MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export TOKENIZERS_PARALLELISM=false WANDB_MODE=${WANDB_MODE:-disabled}
