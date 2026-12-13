"""Step 8 (GPU): run CellGemma + the `tisch` ExpressionDecoder over the ovarian prompts.

Model-card settings verbatim (do_sample, T=0.7, max_new_tokens=8192, Gemma-4 turn wrapper), so the
numbers are comparable with the published TISCH cross-study benchmark. Each condition is sampled
N_SAMPLES times because generation is stochastic; the evaluator reports mean and spread.
"""
import json, sys
import numpy as np, pandas as pd, safetensors.torch, torch
from torch import nn
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from config_ov import *

N_SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 3
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto", dtype=torch.bfloat16).eval()

class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__(); self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1); layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims: layers += [nn.Linear(d, h), nn.ReLU()]; d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
    def forward(self, f, c):
        eps, ctrl = 1e-6, c.view(-1, 1); x = self.mlp(torch.cat([f, ctrl], 1))
        cs = ctrl - torch.where(x >= 0, eps, -eps)
        neg = cs * (torch.exp((x / cs).clamp(max=self.max_exp_arg)) - 1.0)
        return torch.where(x > 0, x, neg) + eps

cfg = json.load(open(hf_hub_download(MODEL_ID, f"decoders/{DECODER}/config.json")))
dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
dec.load_state_dict(safetensors.torch.load_file(hf_hub_download(MODEL_ID, f"decoders/{DECODER}/model.safetensors"))); dec.eval()

gs = json.load(open(OUT / "gene_space.json"))
genes, mean_vec = gs["genes"], np.array(gs["mean_vec"], np.float32)
gidx = {g.upper(): i for i, g in enumerate(genes)}
eot = tok.convert_tokens_to_ids("<turn|>")

def generate(prompt):
    inp = tok(f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n", return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=8192, do_sample=True, temperature=0.7,
                             pad_token_id=tok.pad_token_id, eos_token_id=[tok.eos_token_id, eot])
    return tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

def reconstruct(text, baseline):
    t = text.split()
    up = [x[1:].upper() for x in t if x.startswith("+") and x[1:].upper() in gidx]
    dn = [x[1:].upper() for x in t if x.startswith("-") and x[1:].upper() in gidx]
    res = np.zeros_like(baseline)
    if up or dn:
        oh = [0.0] * 7 + [1.0]          # mean_global residual task, as in the model card
        F, C, I = [], [], []
        for is_up, gl in ((1.0, up), (0.0, dn)):
            for r, g in enumerate(gl):
                F.append([is_up, float(r), float(len(up)), float(len(dn))] + oh)
                C.append(baseline[gidx[g]]); I.append(gidx[g])
        with torch.no_grad(): d = dec(torch.tensor(F), torch.tensor(C))
        res[I] = d.numpy().flatten()
    return baseline + res, up, dn

rows = []
for p in pd.read_json(OUT / "prompts_ov.jsonl", lines=True).to_dict("records"):
    ctrl = np.load(OUT / f"ctrl_{p['cell_type']}.npy"); baseline = np.maximum(0.0, ctrl + mean_vec)
    preds = []
    for s in range(N_SAMPLES):
        txt = generate(p["prompt"]); pred, up, dn = reconstruct(txt, baseline); preds.append(pred)
        rows.append({k: p[k] for k in ("key", "cell_type", "prompt_variant")} | {"sample": s, "n_up": len(up), "n_down": len(dn), "text": txt})
        print(p["key"], s, "up", len(up), "down", len(dn), flush=True)
    np.save(OUT / f"pred_{p['key'].replace('|', '__')}.npy", np.stack(preds))
pd.DataFrame(rows).to_json(OUT / "generations_ov.jsonl", orient="records", lines=True)
print("done")
