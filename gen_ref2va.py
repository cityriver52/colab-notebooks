import json, os, time, urllib.request

print('gen_ref2va v4 (dotted autogrow keys)')
BASE = 'http://127.0.0.1:8188'
RAW = 'https://raw.githubusercontent.com/cityriver52/colab-notebooks/main/refs/'
MODELS = '/content/ComfyUI/models'
INPUT = '/content/ComfyUI/input'
os.makedirs(INPUT, exist_ok=True)

# 1) models (skip if already present)
from huggingface_hub import hf_hub_download
import shutil

def get_model(repo, filename, dest_dir):
    dest = os.path.join(dest_dir, os.path.basename(filename))
    if os.path.exists(dest):
        print('skip', dest)
        return
    p = hf_hub_download(repo_id=repo, filename=filename)
    shutil.copy(p, dest)
    print('done', dest)

get_model('Comfy-Org/MiniMax-H3', 'diffusion_models/minimax_h3_ref2va_pruned_w6a8.safetensors', MODELS + '/diffusion_models')
get_model('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_video_vae_int8_convrot.safetensors', MODELS + '/vae')
get_model('Comfy-Org/MiniMax-H3', 'vae/minimax_h3_audio_vae_fp32.safetensors', MODELS + '/vae')
print('models ready')

# 2) reference files from GitHub
for name in ['previs.mp4', 'acting.mp4', 'front.png', 'face.png']:
    dest = os.path.join(INPUT, name)
    if not os.path.exists(dest):
        urllib.request.urlretrieve(RAW + name, dest)
    print('ref', name, os.path.getsize(dest))

# 3) workflow (mirrors the official video_minimax_h3_r2v template)
PROMPT_TEXT = (
    "<Picture 1> and <Picture 2> show the character design of a young anime girl: long silver-white hair "
    "in a high ponytail with light-blue inner streaks, a small gold crown, large light-blue eyes, and a white "
    "and pale-blue dress with a navy ribbon at the chest and gold trim. "
    "<Video 1> is a gray 3D previs: use ONLY its camera movement (a slow push-in) and its composition. "
    "Do not copy the gray room, the gray boxes, or the orange capsule figure. "
    "<Video 2> is a live-action acting reference: use ONLY the body movement and timing - standing in profile, "
    "slowly turning to face the camera, then walking two steps forward. Do not copy the person's face, "
    "clothes, voice, or room. "
    "Scene: the girl from <Picture 1> stands in profile beside a window in a simple bright room. She slowly "
    "turns to face the camera, then walks two steps toward it as the camera slowly pushes in. "
    "Cel-shaded anime style. Keep her face and costume consistent with <Picture 1> and <Picture 2>. "
    "No dialogue; only faint quiet room ambience."
)

wf = {
    "127": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_w6a8.safetensors", "weight_dtype": "default"}},
    "128": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
    "119": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
    "120": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "137": {"class_type": "LoadImage", "inputs": {"image": "front.png"}},
    "139": {"class_type": "LoadImage", "inputs": {"image": "face.png"}},
    "150": {"class_type": "LoadVideo", "inputs": {"file": "previs.mp4"}},
    "151": {"class_type": "GetVideoComponents", "inputs": {"video": ["150", 0]}},
    "152": {"class_type": "LoadVideo", "inputs": {"file": "acting.mp4"}},
    "153": {"class_type": "GetVideoComponents", "inputs": {"video": ["152", 0]}},
    "136": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {
        "clip": ["128", 0], "vae": ["119", 0], "audio_vae": ["120", 0],
        "prompt": PROMPT_TEXT, "width": 864, "height": 480, "length": 124, "ref_image_size": "match",
        "ref_images.ref_image_0": ["137", 0], "ref_images.ref_image_1": ["139", 0],
        "ref_videos.ref_video_0": ["151", 0], "ref_videos.ref_video_1": ["153", 0]}},
    "129": {"class_type": "RandomNoise", "inputs": {"noise_seed": 12345}},
    "126": {"class_type": "BasicGuider", "inputs": {"model": ["127", 0], "conditioning": ["136", 0]}},
    "123": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
    "124": {"class_type": "BasicScheduler", "inputs": {"model": ["127", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0}},
    "125": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["129", 0], "guider": ["126", 0], "sampler": ["123", 0], "sigmas": ["124", 0], "latent_image": ["136", 1]}},
    "122": {"class_type": "VAEDecode", "inputs": {"samples": ["125", 0], "vae": ["119", 0]}},
    "121": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["125", 0], "vae": ["120", 0]}},
    "130": {"class_type": "CreateVideo", "inputs": {"images": ["122", 0], "audio": ["121", 0], "fps": 24.0, "bit_depth": 8}},
    "92": {"class_type": "SaveVideo", "inputs": {"video": ["130", 0], "filename_prefix": "video/h3_ref2va_test", "format": "auto", "codec": "auto"}},
}

try:
    stats = json.loads(urllib.request.urlopen(BASE + '/system_stats', timeout=10).read())
    print('comfyui up:', stats['system']['comfyui_version'])
except Exception as e:
    print('comfyui NOT reachable:', e)
    raise SystemExit

req = urllib.request.Request(BASE + '/prompt', data=json.dumps({"prompt": wf}).encode(), headers={'Content-Type': 'application/json'})
resp = json.loads(urllib.request.urlopen(req).read())
pid = resp['prompt_id']
print('queued', pid, 'node_errors:', json.dumps(resp.get('node_errors'))[:600])

for _ in range(180):
    time.sleep(10)
    hist = json.loads(urllib.request.urlopen(BASE + '/history/' + pid).read())
    if pid in hist:
        st = hist[pid]['status']
        print('status:', st.get('status_str'), 'completed:', st.get('completed'), flush=True)
        if st.get('completed'):
            print('outputs:', json.dumps(hist[pid]['outputs'])[:600])
            break
        if st.get('status_str') == 'error':
            for ev, data in st.get('messages', []):
                if ev in ('execution_error', 'execution_interrupted'):
                    print('ERROR at node', data.get('node_id'), data.get('node_type'))
                    print('exception:', data.get('exception_type'), '-', data.get('exception_message'))
                    tb = data.get('traceback') or []
                    print('traceback tail:', ''.join(tb[-4:])[:900] if tb else '(none)')
            break
else:
    print('timeout waiting for generation')
