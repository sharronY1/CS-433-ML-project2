# coding: utf-8
"""
Make Lance's validation_und_KVcache (modeling/lance/lance.py) accept text-only (t2t) input.
Only this function is modified; behavior with image input is unchanged.
Usage: python patch_t2t_model.py <path to lance.py>
"""

import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
start = src.index("    def validation_und_KVcache(")
nxt = src.find("\n    def ", start + 10)
end = nxt if nxt != -1 else len(src)
func = src[start:end]
if "[t2t patch]" in func:
    sys.exit("Already patched; no need to run again.")

def replace_once(text, old, new):
    assert text.count(old) == 1, f"Code to patch not found (or found more than once): {old[:70]!r}"
    return text.replace(old, new)

func = replace_once(
    func,
    "        vit_sample_len = val_vit_video_grid_thw[:, 0] * val_vit_video_grid_thw[:, 1] * val_vit_video_grid_thw[:, 2]\n",
    "        # [t2t patch] Text-only input has no image: grid_thw may be None or an empty 1-D tensor; normalize it to shape (0, 3)\n"
    "        if val_vit_video_grid_thw is None:\n"
    "            val_vit_video_grid_thw = torch.zeros((0, 3), dtype=torch.long, device=device)\n"
    "        elif val_vit_video_grid_thw.numel() == 0:\n"
    "            val_vit_video_grid_thw = val_vit_video_grid_thw.reshape(0, 3)\n"
    "        if isinstance(val_packed_vit_tokens, (list, tuple)) and len(val_packed_vit_tokens) == 0:\n"
    "            val_packed_vit_tokens = None\n"
    "        elif torch.is_tensor(val_packed_vit_tokens) and val_packed_vit_tokens.numel() == 0:\n"
    "            val_packed_vit_tokens = None\n"
    "        vit_sample_len = val_vit_video_grid_thw[:, 0] * val_vit_video_grid_thw[:, 1] * val_vit_video_grid_thw[:, 2]\n",
)

old_block = (
    "            vit_sample_start_idx = int(cu_vit_sample_lens[curr_vit_split_idx].item())\n"
    "            vit_sample_end_idx = int(cu_vit_sample_lens[curr_vit_split_idx + N_vit_split].item())\n"
    "            current_val_packed_vit_tokens = val_packed_vit_tokens[vit_sample_start_idx:vit_sample_end_idx].to(device=device, dtype=dtype)\n"
    "            current_val_vit_video_grid_thw = val_vit_video_grid_thw[curr_vit_split_idx: curr_vit_split_idx + N_vit_split]\n"
)
new_block = (
    "            if N_vit_split > 0:\n"
    "                vit_sample_start_idx = int(cu_vit_sample_lens[curr_vit_split_idx].item())\n"
    "                vit_sample_end_idx = int(cu_vit_sample_lens[curr_vit_split_idx + N_vit_split].item())\n"
    "                current_val_packed_vit_tokens = val_packed_vit_tokens[vit_sample_start_idx:vit_sample_end_idx].to(device=device, dtype=dtype)\n"
    "                current_val_vit_video_grid_thw = val_vit_video_grid_thw[curr_vit_split_idx: curr_vit_split_idx + N_vit_split]\n"
    "            else:  # [t2t patch] text-only: no image to split\n"
    "                current_val_packed_vit_tokens = None\n"
    "                current_val_vit_video_grid_thw = None\n"
)
func = replace_once(func, old_block, new_block)

open(path, "w", encoding="utf-8").write(src[:start] + func + src[end:])
print("already modified validation_und_KVcache：", path)