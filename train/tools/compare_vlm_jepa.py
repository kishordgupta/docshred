"""Shred-JEPA and the VLM judge on the same test pages: full page, and choosing among the same five candidates."""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(8)
sys.path.insert(0, ".")
from shredbench import data as D
from shredbench.evaluate import load_run, model_vectors, score_matrix
from shredbench.models import cap_gpu_memory
import vlm_judge as V
dev = torch.device("cuda:0")
try: cap_gpu_memory(dev)
except TypeError: cap_gpu_memory()
RANK = {"strip": "strip_dinov3_b", "cross": "cross_dinov3_b", "micro": "micro_convnextv2_t"}
N = {"strip": 200, "cross": 20, "micro": 20}
def sync(): torch.cuda.synchronize(dev)
for c in sys.argv[1:]:
    names = {"ranker": RANK[c], "jepa_ft": f"{c}_jepa_s_ft", "jepa_ft_long": f"{c}_jepa_s_ft_long"}
    P = lambda v: f"runs/{v}/best.pt" if Path(f"runs/{v}/best.pt").exists() else str(Path.home() / "docshred/kaggle/models/docshred-dinov3" / v.replace("_", "-"))
    print({k: P(v) for k, v in names.items()}, flush=True)
    M = {k: load_run(P(v), dev)[0] for k, v in names.items()}
    adapter = f"runs/vlm_{c}_q35_2b_seam/best"
    vlm, proc, yn = V.load_vlm("Qwen/Qwen3.5-2B", dev, adapter=adapter)
    nv = sum(p.numel() for p in vlm.parameters())
    print(json.dumps({"config": c, "vlm_params_M": round(nv / 1e6, 1), **{k + "_params_M": round(sum(p.numel() for p in m.parameters()) / 1e6, 1) for k, m in M.items()}}), flush=True)
    for shape in ("flat", "curled"):
        saved = json.loads(Path(f"runs/vlm_{c}_q35_2b_seam/rerank_{c}_{shape}_test.json").read_text())
        picks = D.eval_picks(c, "test", N[c])
        st = defaultdict(lambda: defaultdict(list)); tj, npc, timing = [], [], None
        for page, row in torch.utils.data.DataLoader(D.EvalStream(c, shape, picks, with_row=True), batch_size=None, num_workers=6):
            S = {}
            for k, m in M.items():
                sync(); t = time.time()
                vec = model_vectors(m, page.x, dev)
                S[k] = {d: score_matrix(vec, m.TERMS[d]) for d in D.SPECS[c].dirs}; sync()
                if k == "jepa_ft_long": tj.append(time.time() - t); npc.append(page.x.shape[0])
                S[k] = {d: s.cpu() for d, s in S[k].items()}
            nq = 0; items = []
            for d in D.SPECS[c].dirs:
                ij = page.pairs[d][0]
                if not ij.numel(): continue
                truth = defaultdict(set)
                for a, b in ij.tolist(): truth[a].add(b)
                for i, t in truth.items():
                    nq += 1
                    top = S["ranker"][d][i].topk(5).indices.tolist()
                    st[d]["in_top5"].append(any(x in t for x in top))
                    for k in M:
                        s = S[k][d][i]
                        st[d][k + " page"].append(int(s.argmax()) in t)
                        st[d][k + " of5"].append(max(top, key=lambda x: float(s[x])) in t)
                    if timing is None and len(items) < 320:
                        v = row[1]
                        for x in top: items.append((v["pieces"][i], v["pieces"][x], d))
            if timing is None:
                t = time.time(); im = [{"image": V.make_image("seam", D.decode(a), D.decode(b), d, c, shape), "dir": d, "label": 0, "layout": "seam"} for a, b, d in items]; t_img = time.time() - t
                V.judge_scores(vlm, proc, yn, im[:32], dev, 16); sync()
                t = time.time(); V.judge_scores(vlm, proc, yn, im, dev, 16); sync()
                timing = {"pairs_timed": len(im), "vlm_s_per_pair": (time.time() - t) / len(im), "queries_per_page": nq}
        for d, s in st.items():
            print(json.dumps({"config": c, "shape": shape, "dir": d, "queries": len(s["in_top5"]), "saved_queries": saved[d]["queries"],
                              **{k: round(100 * float(np.mean(v)), 1) for k, v in s.items()},
                              "VLM saved vision": round(100 * saved[d]["vision_top1"], 1), "VLM of5": round(100 * saved[d]["judge_top1"], 1)}), flush=True)
        print(json.dumps({"config": c, "shape": shape, "jepa_s_per_page": round(float(np.median(tj)), 4), "pieces": int(np.median(npc)),
                          "vlm_s_per_page": round(timing["vlm_s_per_pair"] * 5 * timing["queries_per_page"], 1), **timing}), flush=True)
    del vlm, M; torch.cuda.empty_cache()
