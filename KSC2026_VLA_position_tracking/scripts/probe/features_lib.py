"""Forward pass that returns pooled hidden states (image tokens, embodied-action tokens) and the predicted action chunk."""
import numpy as np
import torch


def forward(model, images, instructions, states, layers, seed, image_token_id):
    q = model.qwen_vl_interface
    inputs = q.build_qwenvl_inputs(images=images, instructions=instructions,
                                   prompt_replace_dict={"{actions}": model.replace_prompt,
                                                        "{e_actions}": model.embodied_replace_prompt})
    ids = inputs["input_ids"]
    emb_mask = ids == model.embodied_action_token_id
    img_mask = ids == image_token_id
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = q(**inputs, output_attentions=False, output_hidden_states=True, return_dict=True)
        hs = out.hidden_states
        B, _, H = hs[-1].shape
        emb_tokens = hs[-1][emb_mask].view(B, -1, H)
    state = torch.from_numpy(np.asarray(states)).to(hs[-1].device, dtype=hs[-1].dtype)
    torch.manual_seed(seed)
    with torch.autocast("cuda", dtype=torch.float32):
        pred = model.action_model.predict_action(emb_tokens, state)
    feats = {}
    for l in layers:
        h = hs[l].float()
        feats[f"img_L{l}"] = ((h * img_mask[..., None]).sum(1) / img_mask.sum(1, keepdim=True)).cpu().numpy().astype(np.float16)
        feats[f"emb_L{l}"] = ((h * emb_mask[..., None]).sum(1) / emb_mask.sum(1, keepdim=True)).cpu().numpy().astype(np.float16)
    return pred.float().cpu().numpy(), feats, int(img_mask[0].sum()), int(emb_mask[0].sum())


