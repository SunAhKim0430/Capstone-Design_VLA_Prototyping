# 프로젝트 전용 환경: source env.sh  (모든 도구·패키지를 이 폴더 안에만 둔다)
export CD_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH=$CD_ROOT/.tools/bin:$PATH
export UV_CACHE_DIR=$CD_ROOT/.cache/uv
export HF_HOME=$CD_ROOT/.cache/huggingface
export UV_NO_MODIFY_PATH=1
export MUJOCO_GL=egl
source $CD_ROOT/lerobot/.venv/bin/activate
