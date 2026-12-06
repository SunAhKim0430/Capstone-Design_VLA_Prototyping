from huggingface_hub import snapshot_download

clips = open(r"C:\HOT3D\clips_300.txt").read().split()
p = snapshot_download(
    repo_id="bop-benchmark/hot3d", repo_type="dataset",
    allow_patterns=[f"train_aria/{c}.tar" for c in clips],
    local_dir=r"C:\HOT3D\dl", max_workers=8)
print("완료:", p)