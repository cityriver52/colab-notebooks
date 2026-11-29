import json, time, urllib.request

BASE = 'http://127.0.0.1:8188'
PROMPT_TEXT = (
    "A full-body character design sheet of a young anime girl, shown from front, side and back views "
    "side by side on a plain white background. She has long silver-white hair in a high ponytail with "
    "light-blue inner color streaks, large light-blue eyes, and a small crown hair ornament. She wears "
    "an elegant white and pale-blue dress with a navy ribbon at the chest, gold trim details and white "
    "boots. Clean cel-shaded anime style, consistent proportions and costume details across all three "
    "views, neutral standing pose, soft even lighting."
)

wf = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_image_pruned_w4a8.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"}},
    "5": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": PROMPT_TEXT, "width": 3200, "height": 1800}},
    "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
    "7": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["5", 1], "seed": 42, "steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "h3_char_sheet"}},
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
print('queued', pid, 'node_errors:', json.dumps(resp.get('node_errors'))[:400])

for _ in range(120):
    time.sleep(10)
    hist = json.loads(urllib.request.urlopen(BASE + '/history/' + pid).read())
    if pid in hist:
        st = hist[pid]['status']
        print('status:', st.get('status_str'), 'completed:', st.get('completed'))
        if st.get('completed'):
            print('outputs:', json.dumps(hist[pid]['outputs'])[:600])
            break
        if st.get('status_str') == 'error':
            print('ERROR detail:', json.dumps(hist[pid])[:2000])
            break
else:
    print('timeout waiting for generation')
