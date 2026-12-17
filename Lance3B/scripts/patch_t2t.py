# coding: utf-8
"""
讓 Lance 的 ValidationDataset.x2t_sample 支援純文字（t2t）輸入。
只修改 x2t_sample 這個函數；圖片 / 影片輸入的行為不變。
用法：python patch_t2t.py <validation_dataset.py 路徑>
"""
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
if "[t2t patch]" in src:
    sys.exit("已經修改過了，不需要再執行")

start = src.index("    def x2t_sample(")
nxt = src.find("\n    def ", start + 10)
end = nxt if nxt != -1 else len(src)
func = src[start:end]

def replace_once(text, old, new):
    assert text.count(old) == 1, f"找不到（或不只一處）要修改的程式：{old[:60]!r}"
    return text.replace(old, new)

# 1. 沒有圖片時，index_video_path_name 預設用 JSON 的 key
func = replace_once(
    func,
    '        data_sample = sample["data"]\n',
    '        data_sample = sample["data"]\n'
    '        # [t2t patch] 純文字輸入沒有圖片 / 影片，名稱預設用 JSON 的 key\n'
    '        index_video_path_name = f"{index:06d}" if isinstance(index, int) else str(index)\n',
)

# 2. visual_path / question / answer 不再假設 interleave_array[0] 是圖片、[1] 是文字
func = replace_once(
    func,
    '        additional_fields = {\n',
    '        # [t2t patch] 依 element_dtype_array 找出圖片與文字元素（純文字時沒有圖片）\n'
    '        _visual_path = next((e for e, d in zip(interleave_array, element_dtype_array) if d in ("image", "video")), None)\n'
    '        _text_el = next((e for e, d in zip(interleave_array, element_dtype_array) if d == "text"), None)\n'
    '        additional_fields = {\n',
)
func = replace_once(
    func,
    '            "visual_path": data_sample["interleave_array"][0],\n',
    '            "visual_path": _visual_path,\n',
)
func = replace_once(
    func,
    '            "question": data_sample["interleave_array"][1][1] if isinstance(data_sample["interleave_array"][1], list) and len(data_sample["interleave_array"][1]) > 1 else None,\n',
    '            "question": _text_el[1] if isinstance(_text_el, list) and len(_text_el) > 1 else None,\n',
)
func = replace_once(
    func,
    '            "answer": data_sample["interleave_array"][1][2] if isinstance(data_sample["interleave_array"][1], list) and len(data_sample["interleave_array"][1]) > 2 else None\n',
    '            "answer": _text_el[2] if isinstance(_text_el, list) and len(_text_el) > 2 else None\n',
)

open(path, "w", encoding="utf-8").write(src[:start] + func + src[end:])
print("已修改 x2t_sample：", path)
