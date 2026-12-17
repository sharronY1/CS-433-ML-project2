# coding: utf-8
"""
讓 Lance 的 validation_und_KVcache（modeling/lance/lance.py）支援純文字（t2t）輸入。
只修改這一個函數；有圖片時的行為不變。
用法：python patch_t2t_model.py <lance.py 路徑>
"""
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
start = src.index("    def validation_und_KVcache(")
nxt = src.find("\n    def ", start + 10)
end = nxt if nxt != -1 else len(src)
func = src[start:end]
if "[t2t patch]" in func:
    sys.exit("已經修改過了，不需要再執行")

def replace_once(text, old, new):
    assert text.count(old) == 1, f"找不到（或不只一處）要修改的程式：{old[:70]!r}"
    return text.replace(old, new)

# 1. 沒有圖片時，grid_thw 統一成 (0, 3)，vit tokens 設為 None
func = replace_once(
    func,
    "        vit_sample_len = val_vit_video_grid_thw[:, 0] * val_vit_video_grid_thw[:, 1] * val_vit_video_grid_thw[:, 2]\n",
    "        # [t2t patch] 純文字輸入沒有圖片：grid_thw 可能是 None 或空的一維張量，統一成 (0, 3)\n"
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

# 2. 這筆樣本沒有圖片（N_vit_split == 0）時，不去切 vit tokens，grid 傳 None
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
    "            else:  # [t2t patch] 純文字：沒有圖片可切\n"
    "                current_val_packed_vit_tokens = None\n"
    "                current_val_vit_video_grid_thw = None\n"
)
func = replace_once(func, old_block, new_block)

open(path, "w", encoding="utf-8").write(src[:start] + func + src[end:])
print("已修改 validation_und_KVcache：", path)
