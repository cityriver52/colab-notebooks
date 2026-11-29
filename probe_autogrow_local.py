import sys
sys.path.insert(0, '/content/ComfyUI')

# 1) Show how the INSTALLED _io.py expands autogrow inputs
src = open('/content/ComfyUI/comfy_api/latest/_io.py').read()
i = src.find('class Autogrow')
j = src.find('_expand_schema_for_dynamic', i)
print('--- installed Autogrow._expand_schema_for_dynamic (head) ---')
print(src[j:j + 1500])

# 2) Run the installed finalize logic against candidate prompt formats
from comfy_api.latest import _io as io_mod
import comfy_extras.nodes_minimax_h3 as m

cls = m.MiniMaxH3ReferenceToVideo
base = {'clip': ['x', 0], 'vae': ['x', 0], 'audio_vae': ['x', 0], 'prompt': 'p',
        'width': 864, 'height': 480, 'length': 124, 'ref_image_size': 'match'}
candidates = {
    'A dotted-0based': dict(base, **{'ref_images.ref_image_0': ['137', 0], 'ref_images.ref_image_1': ['139', 0],
                                     'ref_videos.ref_video_0': ['151', 0], 'ref_videos.ref_video_1': ['153', 0]}),
    'B flat-0based': dict(base, **{'ref_image_0': ['137', 0], 'ref_image_1': ['139', 0],
                                   'ref_video_0': ['151', 0], 'ref_video_1': ['153', 0]}),
    'C nested-dict': dict(base, **{'ref_images': {'ref_image_0': ['137', 0], 'ref_image_1': ['139', 0]},
                                   'ref_videos': {'ref_video_0': ['151', 0], 'ref_video_1': ['153', 0]}}),
}
for name, live in candidates.items():
    try:
        out, hidden, v3 = io_mod.get_finalized_class_inputs(cls.INPUT_TYPES(), live)
        print(name, '=> dynamic_paths:', v3.get('dynamic_paths'))
    except Exception as e:
        print(name, '=> EXC', type(e).__name__, str(e)[:200])
