"""Position probe, step 2: features of the shifted-scene frames (render_shifted.py) for one checkpoint.

Inputs are built as in the evaluation client (cv2 INTER_AREA resize to 224, raw 8-d state, the task instruction).
Stores the mean hidden state over the image tokens and over the embodied-action tokens at the selected layers,
and the predicted first action chunk (normalised).

    python -m scripts.probe.extract_features --ckpt <checkpoint.pt> --tag <policy> --frames <frames_dir> --out <features_dir>

--vlm-from <HF Qwen dir> replaces every Qwen weight of the loaded checkpoint by the original HF weights
(probing the VLM before VLA-JEPA pretraining; use a frozen-VLM checkpoint so no LoRA is attached).
The tokens VLA-JEPA adds to the tokenizer (action / embodied-action tokens) sit in rows of the embedding matrix that
the original model never trained; --keep-added-token-rows keeps those rows from the checkpoint instead.
"""
import argparse
import json
import pathlib

import cv2
import numpy as np
import torch
from PIL import Image

from scripts.probe.features_lib import forward
from starVLA.model.framework.base_framework import baseframework


def swap_in_original_vlm(model, hf_dir, keep_added_token_rows):
    from safetensors import safe_open
    from transformers import AutoTokenizer

    qm = model.qwen_vl_interface.model
    sd = qm.state_dict()      # tensors share storage with the parameters: copy_ writes into the model
    n_orig = len(AutoTokenizer.from_pretrained(hf_dir))
    n_now = len(model.qwen_vl_interface.processor.tokenizer)
    emb_key = "model.language_model.embed_tokens.weight"
    n = 0
    with safe_open(str(pathlib.Path(hf_dir) / "model.safetensors"), "pt") as f:
        for k in f.keys():
            w = f.get_tensor(k).to(sd[k].dtype)
            if k == emb_key and keep_added_token_rows:
                sd[k][:n_orig].copy_(w[:n_orig])
            else:
                sd[k].copy_(w)
            n += 1
    tied = qm.lm_head.weight.data_ptr() == qm.model.language_model.embed_tokens.weight.data_ptr()
    if not tied:
        qm.lm_head.weight.data.copy_(qm.model.language_model.embed_tokens.weight.data)
    print(f"VLM swapped to {hf_dir}: {n} tensors copied (of {len(sd)} in the model), lm_head tied={tied}; "
          f"tokens original {n_orig}, now {n_now}, added-token rows {'kept from the checkpoint' if keep_added_token_rows else 'original (untrained)'}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suites", default="libero_object,libero_spatial")
    ap.add_argument("--layers", default="0,4,8,12,16,20,24,28")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--vlm-from", default="")
    ap.add_argument("--keep-added-token-rows", action="store_true")
    args = ap.parse_args()
    model = baseframework.from_pretrained(args.ckpt)
    if args.vlm_from:
        swap_in_original_vlm(model, args.vlm_from, args.keep_added_token_rows)
    model = model.to(torch.bfloat16).to("cuda").eval()
    layers = [int(x) for x in args.layers.split(",")]
    image_token_id = model.qwen_vl_interface.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    out = pathlib.Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rs = lambda a: Image.fromarray(cv2.resize(a, (224, 224), interpolation=cv2.INTER_AREA))
    for suite in args.suites.split(","):
        f = pathlib.Path(args.frames) / f"{suite}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:      # read every array once (indexing the lazy npz would decompress it per frame)
            D = {k: z[k] for k in ("img", "wrist", "state", "task_id")}
        langs = json.load(open(pathlib.Path(args.frames) / f"{suite}.json"))["languages"]
        n = len(D["img"])
        feats, preds = {}, []
        for s in range(0, n, args.batch):
            idx = range(s, min(n, s + args.batch))
            images = [[rs(D["img"][i]), rs(D["wrist"][i])] for i in idx]
            pred, fe, _, _ = forward(model, images, [langs[str(int(D["task_id"][i]))] for i in idx],
                                     [D["state"][i][None] for i in idx], layers, seed=1000 + s, image_token_id=image_token_id)
            preds.append(pred)
            for k, v in fe.items():
                feats.setdefault(k, []).append(v)
        np.savez(out / f"{suite}_shifted_feat.npz", pred=np.concatenate(preds), **{k: np.concatenate(v) for k, v in feats.items()})
        print(f"{args.tag} {suite}: {n} frames", flush=True)
    print("EXTRACT_DONE", flush=True)


if __name__ == "__main__":
    main()
