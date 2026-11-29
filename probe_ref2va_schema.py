import json, urllib.request

BASE = 'http://127.0.0.1:8188'
info = json.loads(urllib.request.urlopen(BASE + '/object_info/MiniMaxH3ReferenceToVideo').read())
node = info['MiniMaxH3ReferenceToVideo']
print('input_order:', json.dumps(node.get('input_order'))[:800])
req = node['input'].get('required', {})
opt = node['input'].get('optional', {})
print('required keys:', list(req.keys()))
print('optional keys:', list(opt.keys()))
for k in list(req.keys()) + list(opt.keys()):
    if 'ref' in k:
        print(k, '=>', json.dumps(req.get(k) or opt.get(k))[:400])
