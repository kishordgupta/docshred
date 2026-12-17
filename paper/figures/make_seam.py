"""Figure 2 of the white paper: what the VLM judge sees for one right-hand pair of a cross-cut test page, for the true
neighbour and for the ranker's best wrong guess. Needs the cross-cut test files and the cross/dinov3_b model.

  python make_seam.py TRAIN_DIR out.png RANKER_FOLDER        (TRAIN_DIR: this repository's train/ folder)
"""
import glob, io, sys
sys.path.insert(0, sys.argv[1]); sys.argv = sys.argv[:1] + sys.argv[2:]
import pyarrow.parquet as pq, torch
from PIL import Image, ImageDraw, ImageFont
import vlm_judge as V
from shredbench import data as D
from shredbench.evaluate import load_run, model_vectors, score_matrix
out = sys.argv[1]
dev = torch.device("cpu"); rk, _ = load_run(sys.argv[2], dev)
for page, row in torch.utils.data.DataLoader(D.EvalStream("cross", "flat", D.eval_picks("cross", "test", 3)[2:3], with_row=True), batch_size=None):
    P = row[1]["pieces"]; S = score_matrix(model_vectors(rk, page.x, dev), rk.TERMS["right"]).cpu()
    truth = {}
    for a, b in page.pairs["right"][0].tolist(): truth.setdefault(a, set()).add(b)
    import numpy as np
    def ink(i):
        a = np.asarray(D.decode(P[i]).convert("RGBA")).astype(float); paper = a[..., 3] > 200
        return float((a[..., :3].mean(-1)[paper] < 120).mean())          # share of dark pixels on the paper
    cand = sorted(truth, key=lambda i: -min(ink(i), max(ink(j) for j in truth[i])))
    for i in cand:
        top = S[i].topk(5).indices.tolist(); wrong = [j for j in top if j not in truth[i]]
        if wrong and top[0] in truth[i]: j_true, j_wrong = sorted(truth[i], key=lambda j: -ink(j))[0], wrong[0]; break
    font = ImageFont.load_default(size=20); ims = []
    for j, lab in ((j_true, "true neighbour"), (j_wrong, "wrong candidate")):
        pair = Image.new("RGBA", (120, 300), (236, 236, 236, 255)); a, b = (D.decode(P[k]).convert("RGBA") for k in (i, j)); a, b = (x.resize((x.width * 2, x.height * 2)) for x in (a, b))
        pair.alpha_composite(a, (60 - a.width, 10)); pair.alpha_composite(b, (60, 10))
        seam = V.make_image("seam", D.decode(P[i]), D.decode(P[j]), "right", "cross", "flat").convert("RGB")
        ims += [(f"pieces ({lab})", pair), (f"VLM input, seam ({lab})", seam)]
    ims = [(lab.replace(" (", "\n("), im) for lab, im in ims]
    cw = [max(im.width, max(font.getlength(s) for s in lab.split("\n"))) for lab, im in ims]
    H = max(im.height for _, im in ims) + 70; W = int(sum(cw)) + 40 * (len(ims) + 1)
    c = Image.new("RGB", (W, H), (236, 236, 236)); d = ImageDraw.Draw(c); x = 40
    for (lab, im), w in zip(ims, cw): d.multiline_text((x, 4), lab, fill=(40, 40, 40), font=font); c.paste(im.convert("RGB"), (int(x + (w - im.width) / 2), 62)); x += w + 40
    c.save(out); print(out, c.size, [im.size for _, im in ims])
