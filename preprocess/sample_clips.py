import random
from huggingface_hub import HfApi

files = HfApi().list_repo_files("bop-benchmark/hot3d", repo_type="dataset")
clips = sorted(f.split("/")[1][:-4] for f in files
               if f.startswith("train_aria/clip-") and f.endswith(".tar"))
print("train_aria 전체 클립 수:", len(clips), "|", clips[0], "~", clips[-1])

exclude = {f"clip-{i:06d}" for i in range(1849, 1899)}   # 이미 처리한 50개 (포함하려면 set()로)
pool = [c for c in clips if c not in exclude]
N = 300
random.seed(2026)
bounds = [int(i * len(pool) / N) for i in range(N + 1)]       # 겹치지 않는 구간 경계
picks = [pool[random.randrange(bounds[i], bounds[i + 1])] for i in range(N)]
assert len(set(picks)) == N
open(r"C:\HOT3D\clips_300.txt", "w").write("\n".join(picks))
print("풀", len(pool), "-> 뽑힌", len(picks), "| 처음 3개:", picks[:3], "마지막 3개:", picks[-3:])