"""lerobot-train with instruction augmentation (see scripts/instr_aug.py).

Launched by scripts/train_real.sh when AUG=1; takes the same arguments as lerobot-train.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from instr_aug import patch_lerobot_dataset  # noqa: E402

patch_lerobot_dataset(med=os.environ.get("INSTR_AUG_MED") == "1", v2=os.environ.get("INSTR_AUG_V2") == "1")  # + medicine names (sim demo)

from lerobot.scripts.lerobot_train import main  # noqa: E402

if __name__ == "__main__":
    main()
