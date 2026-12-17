# coding: utf-8
"""
Make Lance's ValidationDataset.x2t_sample accept text-only (t2t) input.
Only the x2t_sample function is modified; image and video inputs behave as before.
Usage: python patch_t2t.py <path to validation_dataset.py>
"""
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
if "[t2t patch]" in src:
    sys.exit("Already patched; no need to run again.")

start = src.index("    def x2t_sample(")
nxt = src.find("\n    def ", start + 10)
end = nxt if nxt != -1 else len(src)
func = src[start:end]

def replace_once(text, old, new):
    assert text.count(old) == 1, f"Code to patch not found (or found more than once): {old[:60]!r}"
    return text.replace(old, new)

func = replace_once(
    func,
    '        data_sample = sample["data"]\n',
    '        data_sample = sample["data"]\n'
    '        # [t2t patch] Text-only input has no image or video, so the name defaults to the JSON key\n'
    '        index_video_path_name = f"{index:06d}" if isinstance(index, int) else str(index)\n',
)

func = replace_once(
    func,
    '        additional_fields = {\n',
    '        # [t2t patch] Find image and text elements from element_dtype_array (text-only input has no image)\n'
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
print("already modified x2t_sample：", path)
