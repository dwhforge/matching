#!/usr/bin/env python3
"""One-time conversion of the v4 *rubert-mini-frida* checkpoint, not the T5 FRIDA model.
Python is used only during model preparation. Runtime is Rust/ONNX CPU.
"""
import argparse
import json
import pathlib
import numpy as np
import torch
import onnxruntime as ort
from transformers import AutoModel, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument('checkpoint')
p.add_argument('output')
a = p.parse_args()
out = pathlib.Path(a.output)
out.mkdir(parents=True, exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True, use_fast=True)
model = AutoModel.from_pretrained(a.checkpoint, local_files_only=True, trust_remote_code=False).eval()
assert model.config.model_type == 'bert', 'expected sergeyzh/rubert-mini-frida BERT checkpoint'
assert model.config.hidden_size == 312, 'unexpected FRIDA embedding dimension'
# Explicit paraphrase prompt; avoid SentenceTransformer default-prompt ambiguity.
prefix = 'paraphrase: '
max_length = min(512, model.config.max_position_embeddings)
class Encoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, input_ids, attention_mask):
        hidden = self.m(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return torch.nn.functional.normalize(pooled, p=2, dim=1)
wrapper = Encoder(model).eval()
texts = ['Покупка газа', 'Natural gas sales', 'Газпром трансгаз Томск', 'Wells Fargo Bank N.A.']
sample = tokenizer([prefix+s for s in texts], padding=True, truncation=True, max_length=max_length, return_tensors='pt')
with torch.no_grad():
    torch.onnx.export(wrapper, (sample['input_ids'], sample['attention_mask']), str(out/'model.onnx'),
        input_names=['input_ids','attention_mask'], output_names=['embedding'],
        dynamic_axes={'input_ids':{0:'batch',1:'sequence'},'attention_mask':{0:'batch',1:'sequence'},'embedding':{0:'batch'}},
        opset_version=17, dynamo=False)
    expected = wrapper(sample['input_ids'], sample['attention_mask']).numpy()
session = ort.InferenceSession(str(out/'model.onnx'), providers=['CPUExecutionProvider'])
actual = session.run(['embedding'], {k:sample[k].numpy() for k in ('input_ids','attention_mask')})[0]
error = float(np.max(np.abs(actual-expected)))
assert error < 2e-4, f'ONNX parity failed: {error}'
# Single unpadded input is the exact Rust execution shape. Compare padded batch and singles.
errors = []
for i, text in enumerate(texts):
    inputs = tokenizer(prefix+text, truncation=True, max_length=max_length, return_tensors='np')
    row = session.run(['embedding'], {k:inputs[k] for k in ('input_ids','attention_mask')})[0][0]
    errors.append(float(np.max(np.abs(row-expected[i]))))
assert max(errors) < 2e-4, f'ONNX single/batch parity failed: {errors}'
tokenizer.save_pretrained(out)
manifest = dict(model='sergeyzh/rubert-mini-frida',architecture='bert',pooling='attention_mask_mean_l2',prefix=prefix,max_length=max_length,dimension=model.config.hidden_size,parity_max_abs_error=error,single_parity_max_abs_error=max(errors))
(out/'matching-frida.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
