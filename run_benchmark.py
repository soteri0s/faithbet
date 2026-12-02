"""
Real-data benchmark runner for the anytime-valid, OOD-aware faithfulness test.

One command runs the FAITHBET protocol end to end on a laptop (Apple-silicon
MPS, 16 GB):

  * Text    : BERT fine-tuned on SST-2            (~110M params, transformer)
  * Vision  : ViT-B/16 on CIFAR-10                (~86M params, transformer)
  * Medical : open chest-X-ray DenseNet (torchxrayvision), architecture-agnostic
              demonstration on an ungated, auto-downloading model

Explainers evaluated (per task, whichever apply):
  raw attention, attention rollout, AttnLRP (via `lxt`, auto-skipped if it will
  not load), integrated gradients, a prototype-on-embeddings explainer, and a
  random baseline. Attention-based explainers apply only to the transformers;
  the medical CNN uses integrated gradients + prototype + random.

For each explainer it reports, via faithbet's estimators:
  - terminal e-value W and anytime-valid p-value (BettingMartingale, Thm 1)
  - rounds-to-significance at level alpha
  - the e-BH faithful set across explainers (FDR <= alpha)
  - the OOD-quarantine fraction (ConformalTestMartingale, Thm 2)
  - the Azuma confidence interval for the per-comparison coefficient (Prop)
  - the fixed-budget AOPC-vs-random gap (classical baseline, for contrast)
Results are printed and written to JSON.

Usage:   python run_benchmark.py --task text --rounds 300 --seeds 5 \\
             --ood-score plausibility --mask infill --guard-lm pair --json out.json
See README.md for the command behind every table of the paper.
"""
from __future__ import annotations
import argparse, json, time, math
import numpy as np

from faithbet.accumulators import (BettingMartingale, ConformalTestMartingale,
                                    conformal_pvalue, ebh, azuma_halfwidth)


class PairGuard:
    """Two-witness conformal guard: one ConformalTestMartingale per score
    stream (e.g. BERT MLM-PNLL and GPT-2 causal NLL), combined as the average
    Xi = (Xi_1 + Xi_2) / 2.  Each component is a nonnegative supermartingale
    in the filtration of its OWN p-values (Thm 2).  The two filtrations
    differ, so the average is bounded by a union bound:
    P(sup_t Xi >= 1/delta) <= 2 delta  (paper, "Two witnesses"; appendix).
    An off-manifold drift visible to EITHER witness grows the average."""

    def __init__(self):
        self.a = ConformalTestMartingale()   # witness A (same-family PNLL)
        self.b = ConformalTestMartingale()   # witness B (cross-family NLL)
        self.t = 0

    def update_pair(self, pa, pb):
        self.a.update(pa)
        self.b.update(pb)
        self.t += 1

    @property
    def log_value(self):
        la, lb = self.a.log_value, self.b.log_value
        m = max(la, lb)
        return float(m + np.log(0.5 * (np.exp(la - m) + np.exp(lb - m))))

    @property
    def value(self):
        lv = self.log_value
        return float(np.exp(lv)) if lv < 700 else float("inf")

    def flag(self, delta):
        return self.log_value >= np.log(1.0 / delta)


# --------------------------------------------------------------------------- #
# device + small utilities
# --------------------------------------------------------------------------- #
def pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def squash(z, scale):
    return 0.5 * (1.0 + math.tanh(z / scale))


def ood_score(logits, mode):
    """Nonconformity score from a logit vector (1-D tensor). Larger = more OOD.
    'energy' = -logsumexp (free energy); 'msp' = -max softmax prob (1-confidence).
    Two choices let us check the OOD finding is not an artifact of one detector."""
    import torch
    if mode == "msp":
        return float(-logits.softmax(0).max())
    return float(-torch.logsumexp(logits, 0))


def mlm_pnll(mlm, ids, positions, mask_id):
    """Text plausibility: pseudo-NLL of the tokens currently at `positions` under a
    masked-LM (one MLM pass per position). Higher = less plausible = more OOD.
    A literal [MASK] is intrinsically implausible whatever it replaced, so this is
    insensitive to which (important or not) positions were hidden."""
    import torch
    pos = list(positions)
    if not pos:
        return 0.0
    tot = 0.0
    with torch.no_grad():
        for j in pos:
            tmp = ids.clone()
            tmp[0, j] = mask_id
            logp = torch.log_softmax(mlm(input_ids=tmp).logits[0, j], -1)
            tot += float(logp[int(ids[0, j])])
    return -tot / len(pos)


def dino_load(device, name="facebook/dino-vits16"):
    from transformers import ViTModel
    return ViTModel.from_pretrained(name).to(device).eval()


def dino_tokens(dmodel, pv):
    """L2-normalised patch tokens (196, d) of a 224px image under DINO."""
    import torch
    with torch.no_grad():
        hs = dmodel(pixel_values=pv).last_hidden_state[0, 1:]
    return hs / (hs.norm(dim=-1, keepdim=True) + 1e-8)


def dino_score(dmodel, dbank, pv, idx):
    """Structural plausibility witness: mean over the given patch
    positions of (1 - max cosine similarity) between the patch's DINO token
    and a bank of clean-image patch tokens. The token is contextualized, so a
    flat square, its sharp boundary, and its mismatch with the surroundings
    all move it---exactly what raw intensity statistics cannot see."""
    toks = dino_tokens(dmodel, pv)
    sims = toks[list(idx)] @ dbank.T
    return float((1.0 - sims.max(dim=1).values).mean())


def lime_shap_saliency(model, ids, attn, yhat, units, device,
                       n_samples=64, rng=None, ridge=1e-3):
    """Shared-sample LIME and KernelSHAP over token positions.

    Draw one batch of random present/absent patterns, evaluate the classifier
    once per pattern with the absent tokens DELETED (classic LIME masking,
    independent of the faithfulness operator), then fit two weighted linear
    regressions on the same evaluations: exponential-kernel weights (LIME) and
    Shapley-kernel weights (KernelSHAP). Costs n_samples forward passes for
    BOTH explainers. Uses its own rng so the harness stream is untouched."""
    import torch
    from math import comb
    rng = rng or np.random.default_rng(0)
    d, T = len(units), ids.shape[1]
    Z = np.ones((n_samples, d))
    for i in range(n_samples):
        k = int(rng.integers(1, d))               # number removed (1..d-1)
        Z[i, rng.choice(d, size=k, replace=False)] = 0.0
    probs = np.zeros(n_samples)
    with torch.no_grad():
        for i in range(n_samples):
            drop = {units[j] for j in range(d) if Z[i, j] == 0.0}
            keep = [p for p in range(T) if p not in drop]
            probs[i] = float(model(input_ids=ids[:, keep],
                                   attention_mask=attn[:, keep]
                                   ).logits[0].softmax(0)[yhat])
    ones = Z.sum(1)
    frac_removed = 1.0 - ones / d
    w_lime = np.exp(-(frac_removed ** 2) / 0.25)
    w_shap = np.array([(d - 1) / (comb(d, int(k)) * k * (d - k))
                       if 0 < k < d else 0.0 for k in ones])
    X = np.column_stack([Z, np.ones(n_samples)])
    out = []
    for w in (w_lime, w_shap):
        A = (X * w[:, None]).T @ X + ridge * np.eye(d + 1)
        b = (X * w[:, None]).T @ probs
        out.append(np.linalg.solve(A, b)[:d])
    return out[0], out[1]


def _bert_ids_to_text_spans(tok, ids_row):
    """Render wordpiece ids to a plain string, with per-position char spans.
    Special tokens get span None. The rendering only needs to be *consistent*
    between calibration pool and test points (conformal ranks compare like
    with like), not to be perfect detokenization. A literal [MASK] renders as
    the string "[MASK]" -- intrinsically implausible to any LM, matching the
    MLM-PNLL semantics."""
    toks = tok.convert_ids_to_tokens(ids_row)
    special = {tok.cls_token, tok.sep_token, tok.pad_token,
               getattr(tok, "bos_token", None), getattr(tok, "eos_token", None)}
    gpt_style = any(t is not None and (t.startswith("Ġ") or t.startswith("▁"))
                    for t in toks)  # RoBERTa/GPT-2 'G-dot' or sentencepiece marker
    text, spans = "", []
    for tkn in toks:
        if tkn in special:
            spans.append(None)
            continue
        if gpt_style:
            new_word = tkn.startswith("Ġ") or tkn.startswith("▁")
            piece = tkn[1:] if new_word else tkn
            cont = not new_word
        else:
            cont = tkn.startswith("##")
            piece = tkn[2:] if cont else tkn
        if text and not cont:
            text += " "
        start = len(text)
        text += piece
        spans.append((start, len(text)))
    return text, spans


def gpt2_pnll(gmodel, gtok, text, char_spans, device, max_len=192):
    """Cross-family plausibility (ablation): mean causal NLL under GPT-2 of
    the tokens overlapping `char_spans`, conditioning on BOS so every token has
    a conditional NLL. Prediction-independent by construction (never sees the
    classifier) AND family-independent of the BERT in-fill operator, so the
    guard is no longer scoring text its own family generated."""
    import torch
    if not text:
        return 0.0
    enc = gtok(text, return_offsets_mapping=True, truncation=True,
               max_length=max_len)
    toks, offs = enc["input_ids"], enc["offset_mapping"]
    if not toks:
        return 0.0
    ids = torch.tensor([[gtok.bos_token_id] + toks], device=device)
    with torch.no_grad():
        logits = gmodel(input_ids=ids).logits[0]
    logp = torch.log_softmax(logits[:-1], -1)
    tgt = torch.tensor(toks, device=device)
    nll = -logp[torch.arange(len(toks), device=device), tgt]
    sel = [j for j, (a, b) in enumerate(offs)
           if b > a and any(a < e and s < b for (s, e) in char_spans)]
    if not sel:                       # e.g. spans truncated away: sentence mean
        return float(nll.mean())
    return float(nll[torch.tensor(sel, device=device)].mean())


def pixel_value_dist(tensors):
    """Global pixel-intensity (mean, std) over clean inputs, in the model's own
    input normalisation. Used to score how atypical a masked region's pixel
    *values* are. Scoring values (not local variance) is the key fix: a Gaussian
    blur keeps natural-range values and so stays low, whereas a zero/air baseline
    that sits in the tail of the intensity distribution scores high."""
    vals = np.concatenate([
        (t[0].mean(0) if t.shape[1] > 1 else t[0, 0]).detach().cpu().numpy().ravel()
        for t in tensors])
    return (float(vals.mean()), float(vals.std() + 1e-06))


def patch_value_score(t, idx, G, psize, mu, sd):
    """Mean squared z-score of pixel intensities in the masked patches, z taken
    against the clean pixel distribution (mu, sd). Prediction-independent and
    blur-robust: a zero patch that equals the dataset mean scores ~0 (on-manifold,
    as patch-zeroing is for the ViT), an air patch in the intensity tail scores
    high (off-manifold), and a Gaussian blur stays low."""
    idx = list(idx)
    if not idx:
        return 0.0
    a = (t[0].mean(0) if t.shape[1] > 1 else t[0, 0]).detach().cpu().numpy()
    tot = 0.0
    for p in idx:
        r, c = divmod(int(p), G)
        z = (a[r * psize:(r + 1) * psize, c * psize:(c + 1) * psize] - mu) / sd
        tot += float((z * z).mean())
    return tot / len(idx)


def rollout(attentions):
    """Attention rollout (Abnar & Zuidema 2020); returns CLS-row over tokens/patches."""
    import torch
    result = None
    for layer in attentions:
        A = layer[0].mean(0)
        A = A + torch.eye(A.size(-1), device=A.device)
        A = A / A.sum(-1, keepdim=True)
        result = A if result is None else A @ result
    return result[0]


def mini_kmeans(X, K, iters=12, seed=0):
    """Tiny cosine k-means (pure numpy). Returns L2-normalised centroids (K,d)."""
    rng = np.random.default_rng(seed)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-08)
    K = min(K, len(Xn))
    C = Xn[rng.choice(len(Xn), size=K, replace=False)].copy()
    for _ in range(iters):
        assign = (Xn @ C.T).argmax(1)
        newC = []
        for kk in range(K):
            pts = Xn[assign == kk]
            newC.append(pts.mean(0) if len(pts) else C[kk])
        C = np.asarray(newC)
        C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-08)
    return C


def proto_saliency(unit_embs, protos):
    """Prototype-on-embeddings saliency: per unit, max cosine similarity to any
    prototype (units matching a learned prototype are deemed important)."""
    X = np.asarray(unit_embs, dtype=float)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-08)
    return (Xn @ protos.T).max(1)


_LXT_STATE = {"checked": False, "ok": False}

def lxt_available():
    if not _LXT_STATE["checked"]:
        _LXT_STATE["checked"] = True
        try:
            import lxt  # noqa: F401
            _LXT_STATE["ok"] = True
            print("[attnlrp] lxt found; AttnLRP enabled")
        except Exception as e:
            _LXT_STATE["ok"] = False
            print("[attnlrp] lxt unavailable (%s); AttnLRP rows stay pending"
                  % type(e).__name__)
    return _LXT_STATE["ok"]


def attnlrp_saliency(kind, model, inputs, target, units):
    """Best-effort AttnLRP relevance over `units` using `lxt`. Returns a numpy
    vector or None (then the explainer is skipped for this round). Wrapped so any
    API mismatch degrades gracefully rather than aborting the run."""
    if not lxt_available():
        return None
    try:
        import torch
        from lxt.efficient import monkey_patch
        monkey_patch(model, verbose=False)
        if kind == "text":
            emb = model.get_input_embeddings()
            x = emb(inputs["input_ids"]).detach().requires_grad_(True)
            logit = model(inputs_embeds=x,
                          attention_mask=inputs["attention_mask"]).logits[0, target]
            (g,) = torch.autograd.grad(logit, x)
            rel = (x * g)[0].sum(-1).abs()
            return rel[units].detach().cpu().numpy()
        pv = inputs["pixel_values"].detach().requires_grad_(True)
        logit = model(pixel_values=pv).logits[0, target]
        (g,) = torch.autograd.grad(logit, pv)
        attr = (pv * g)[0].abs().sum(0)
        patch = attr.unfold(0, 16, 16).unfold(1, 16, 16).sum((-1, -2))
        return patch.reshape(-1).detach().cpu().numpy()
    except Exception as e:
        print("[attnlrp] compute failed (%s); skipping AttnLRP" % type(e).__name__)
        _LXT_STATE["ok"] = False
        return None


# --------------------------------------------------------------------------- #
# data loaders
# --------------------------------------------------------------------------- #
_BUILTIN_SENTENCES = [
    "a deeply moving portrait of grief that never tips into sentimentality",
    "the plot is thin but the performances carry every single scene",
    "an exhausting slog that mistakes loudness for genuine excitement",
    "visually stunning yet emotionally hollow from start to finish",
    "a witty, generous comedy with real warmth beneath the jokes",
    "the direction is clumsy and the pacing drags in the second act",
    "a tense, intelligent thriller that respects its audience",
    "predictable and forgettable despite a charismatic lead",
    "an ambitious failure that is still worth seeing for its ideas",
    "charming performances elevate an otherwise routine screenplay",
    "the dialogue crackles with energy and surprising tenderness",
    "a bloated sequel that adds nothing to the original story",
    "quietly devastating and beautifully understated throughout",
    "the special effects cannot disguise a lifeless, derivative script",
    "a sharp satire that lands almost every one of its punches",
    "tedious, self-important, and far too long for its slim premise",
    "an exhilarating ride anchored by a fearless central performance",
    "the film squanders a great cast on a muddled, incoherent plot",
    "tender, funny, and observant about the small cruelties of family",
    "a gorgeous but cold exercise in style over substance",
    "the chemistry between the leads is electric and utterly convincing",
    "a heavy-handed message picture that forgets to tell a story",
    "inventive, playful, and unexpectedly profound in its final act",
    "a dull procedural that squanders its intriguing premise",
    "the cinematography alone makes this worth the price of admission",
    "a clumsy adaptation that flattens everything the novel did well",
    "fierce, tender, and alive with the messiness of real friendship",
    "an overlong epic that confuses spectacle with emotional weight",
    "a small miracle of a film built from tiny, perfect moments",
    "loud, hollow, and assembled with no apparent point of view",
    "a confident debut bursting with style and genuine feeling",
    "the screenplay is lazy and the jokes land with a thud",
    "haunting imagery lingers long after the credits roll",
    "a forgettable retread that nobody involved seems to believe in",
    "warm and humane without ever sliding into easy sentiment",
    "a chaotic mess redeemed only by one extraordinary scene",
    "smart, suspenseful, and unwilling to offer cheap reassurance",
    "the pacing is glacial and the payoff barely registers",
    "a joyous, big-hearted crowd-pleaser that earns its tears",
    "a cynical cash-grab dressed up in expensive production design",
]

def load_texts(n_needed, rng):
    """SST-2 validation sentences; falls back to a built-in list if `datasets`
    is unavailable or the hub id cannot be resolved. Returns (texts, source)."""
    texts, src = None, None
    try:
        from datasets import load_dataset
        data = load_dataset("nyu-mll/glue", "sst2", split="validation")
        texts = [r["sentence"] for r in data if len(r["sentence"].split()) >= 6]
        src = "SST-2 (real, %d sentences)" % len(texts)
        print("[text] loaded %d SST-2 sentences" % len(texts))
    except Exception as e:
        src = "built-in sentences (FALLBACK, not SST-2)"
        print("[text] datasets unavailable (%s); using %d built-in sentences"
              % (type(e).__name__, len(_BUILTIN_SENTENCES)))
        texts = list(_BUILTIN_SENTENCES)
    rng.shuffle(texts)
    if len(texts) < n_needed:
        reps = n_needed // len(texts) + 1
        texts = (texts * reps)[:n_needed]
    return (texts, src)


def load_images(n_needed, rng, source="cifar10"):
    """Vision images as PIL. source='imagenet' loads native full-resolution
    ImageNet-domain images (ungated Imagenette) -- the ViT's native task -- and
    source='cifar10' loads CIFAR-10. Returns (images, source_string)."""
    if source == "imagenet":
        from datasets import load_dataset
        for repo, cfg, split, key in (
                ("frgfm/imagenette", "320px", "validation", "image"),
                ("frgfm/imagenette", "full_size", "validation", "image"),
                ("zh-plus/tiny-imagenet", None, "valid", "image")):
            try:
                data = (load_dataset(repo, cfg, split=split) if cfg
                        else load_dataset(repo, split=split))
                idx = rng.integers(0, len(data), size=n_needed)
                print("[vision] loaded ImageNet-domain images via %s" % repo)
                return ([data[int(i)][key].convert("RGB") for i in idx],
                        "ImageNet (real, %s)" % repo)
            except Exception:
                continue
        print("[vision] no ImageNet source reachable; falling back to CIFAR-10")
    try:
        import torchvision
        ds = torchvision.datasets.CIFAR10(root="./_data", train=False, download=True)
        idx = rng.integers(0, len(ds), size=n_needed)
        print("[vision] loaded CIFAR-10 via torchvision")
        return ([ds[int(i)][0] for i in idx], "CIFAR-10 (real, torchvision)")
    except Exception as e1:
        try:
            from datasets import load_dataset
            data = load_dataset("uoft-cs/cifar10", split="test")
            idx = rng.integers(0, len(data), size=n_needed)
            print("[vision] loaded CIFAR-10 via datasets")
            return ([data[int(i)]["img"] for i in idx], "CIFAR-10 (real, datasets)")
        except Exception as e2:
            from PIL import Image
            print("[vision] no CIFAR-10 (%s / %s); synthetic images"
                  % (type(e1).__name__, type(e2).__name__))
            return ([Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype="uint8"))
                     for _ in range(n_needed)],
                    "synthetic (FALLBACK, not CIFAR-10)")


def load_cxr_images(n_needed, rng, cxr_dir=None):
    """Chest-X-ray images as grayscale PIL. Priority: a local --cxr-dir folder,
    then a small public HF dataset, then synthetic noise so the run completes."""
    from PIL import Image
    import os
    if cxr_dir and os.path.isdir(cxr_dir):
        paths = [os.path.join(cxr_dir, f) for f in sorted(os.listdir(cxr_dir))
                 if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if paths:
            idx = rng.integers(0, len(paths), size=n_needed)
            print("[medical] loaded %d images from %s" % (n_needed, cxr_dir))
            return ([Image.open(paths[int(i)]).convert("L") for i in idx],
                    "chest X-rays (real, %s)" % cxr_dir)
    for repo in ("hf-vision/chest-xray-pneumonia",
                 "keremberke/chest-xray-classification"):
        try:
            from datasets import load_dataset
            data = load_dataset(repo, split="train")
            key = "image" if "image" in data.column_names else data.column_names[0]
            idx = rng.integers(0, len(data), size=n_needed)
            print("[medical] loaded chest X-rays via datasets (%s)" % repo)
            return ([data[int(i)][key].convert("L") for i in idx],
                    "chest X-rays (real, %s)" % repo)
        except Exception:
            continue
    print("[medical] no CXR dataset reachable; using synthetic grayscale images "
          "(pass --cxr-dir for real images)")
    return ([Image.fromarray(rng.integers(0, 256, (224, 224), dtype="uint8"))
             for _ in range(n_needed)],
            "synthetic (FALLBACK, not real X-rays)")


# --------------------------------------------------------------------------- #
# TEXT task (BERT / SST-2)
# --------------------------------------------------------------------------- #
def text_case_provider(device, n_calib, rng,
                       ig_steps=16, score_mode="energy",
                       mask_mode="token",
                       model_name="textattack/bert-base-uncased-SST-2",
                       guard_lm="bert", lime_only=False):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, output_attentions=True,
        output_hidden_states=True).to(device).eval()
    texts, data_src = load_texts(n_calib + 600, rng)

    mlm_name = "roberta-base" if "roberta" in model_name.lower() else "bert-base-uncased"
    mlm = None
    if mask_mode in ("infill", "delete") or score_mode == "plausibility":
        try:
            from transformers import AutoModelForMaskedLM
            mlm = AutoModelForMaskedLM.from_pretrained(mlm_name).to(device).eval()
            print("[text] masked-LM loaded (in-fill / delete / plausibility guard): %s"
                  % mlm_name)
        except Exception as e:
            print("[text] MLM unavailable (%s); operator falls back to [MASK]"
                  % type(e).__name__)
    eprng = np.random.default_rng(7)

    pair_guard = guard_lm.startswith("pair")
    causal_name = (guard_lm.split(":", 1)[1] if (pair_guard and ":" in guard_lm)
                   else ("gpt2" if pair_guard else guard_lm))
    guard_gpt2 = None
    if score_mode == "plausibility" and guard_lm != "bert":
        from transformers import AutoModelForCausalLM, AutoTokenizer as _AT
        gtok = _AT.from_pretrained(causal_name, use_fast=True)
        gmod = AutoModelForCausalLM.from_pretrained(causal_name).to(device).eval()
        guard_gpt2 = (gmod, gtok)
        if pair_guard:
            print("[guard] TWO-WITNESS plausibility guard: %s MLM-PNLL + %s "
                  "causal NLL, Xi = (Xi_B + Xi_G)/2"
                  % (mlm_name, causal_name))
        else:
            print("[guard] CROSS-FAMILY plausibility scorer: %s (causal LM; "
                  "distinct family from the %s in-fill operator -- ablation)"
                  % (causal_name, mlm_name))

    def plaus(cur_ids, positions):
        """Unified prediction-independent plausibility score of the tokens at
        `positions` (classifier-tokenizer positions) of `cur_ids`.
        guard_lm='bert': MLM pseudo-NLL (same family as the operator);
        otherwise: cross-family causal-LM NLL via char-span mapping."""
        if guard_gpt2 is None:
            return mlm_pnll(mlm, cur_ids, positions, tok.mask_token_id)
        gmod, gtok = guard_gpt2
        text_s, spans = _bert_ids_to_text_spans(tok, cur_ids[0].tolist())
        sel = [spans[j] for j in positions if spans[j] is not None]
        g = (gpt2_pnll(gmod, gtok, text_s, sel, device) if sel else 0.0)
        if not pair_guard:
            return g
        return (mlm_pnll(mlm, cur_ids, positions, tok.mask_token_id), g)

    adv_mlm = None
    adv_cands = None
    if mask_mode == "adversarial":
        from transformers import AutoModelForMaskedLM
        adv_mlm = AutoModelForMaskedLM.from_pretrained(
            "distilbert-base-uncased").to(device).eval()
        print("[text] adversarial generator: distilbert-base-uncased "
              "(distinct from the BERT guard -> no circularity)")
        crng = np.random.default_rng(0)
        cand = []
        for tid in crng.choice(tok.vocab_size, size=4000, replace=False):
            w = tok.convert_ids_to_tokens(int(tid))
            if w.isalpha() and len(w) >= 3 and not w.startswith("##"):
                cand.append(int(tid))
            if len(cand) >= 400:
                break
        adv_cands = torch.tensor(cand, device=device)

    @torch.no_grad()
    def _fill(mids, idx):
        if not idx:
            return None
        if mask_mode == "adversarial" and adv_mlm is not None:
            tmp = mids.clone()
            tmp[0, list(idx)] = tok.mask_token_id
            pred = adv_mlm(input_ids=tmp).logits[0]
            for j in idx:
                lp = torch.log_softmax(pred[j], -1)[adv_cands]
                mids[0, j] = int(adv_cands[int(lp.argmin())])
            return None
        if mlm is not None and mask_mode == "infill":
            tmp = mids.clone()
            tmp[0, list(idx)] = tok.mask_token_id
            pred = mlm(input_ids=tmp).logits[0]
            for j in idx:
                mids[0, j] = int(pred[j].argmax())
            return None
        mids[0, list(idx)] = tok.mask_token_id
        return None

    @torch.no_grad()
    def _energy(text):
        enc = tok(text, return_tensors="pt", truncation=True).to(device)
        return ood_score(model(**enc).logits[0], score_mode)

    calib = np.array([_energy(t) for t in texts[:n_calib]])

    if score_mode == "plausibility" and mlm is not None:
        cprng = np.random.default_rng(2024)
        cvals = []
        for tx in texts[:n_calib]:
            ids_t = tok(tx, return_tensors="pt", truncation=True).input_ids.to(device)
            u = list(range(1, ids_t.shape[1] - 1))
            if len(u) < 3:
                continue
            pos = list(cprng.choice(len(u), size=3, replace=False))
            cvals.append(plaus(ids_t, [u[i] for i in pos]))
        calib = np.array(cvals)

    bank = []
    with torch.no_grad():
        for t in texts[:min(24, n_calib)]:
            enc = tok(t, return_tensors="pt", truncation=True).to(device)
            hs = model(**enc).hidden_states[-1][0]
            if hs.shape[0] > 2:
                bank.append(hs[1:-1].detach().cpu().numpy())
    protos = mini_kmeans(np.concatenate(bank, 0), 48) if bank else None

    if lime_only:
        names = ["lime", "kernelshap", "random"]
    else:
        names = ["raw_attention", "rollout", "integrated_gradients",
                 "grad_x_input", "prototype", "random"]
        if lxt_available():
            names.insert(2, "attnlrp")
    limerng = np.random.default_rng(4242)

    def make_case(text):
        enc = tok(text, return_tensors="pt", truncation=True).to(device)
        ids = enc["input_ids"]; attn = enc["attention_mask"]
        T = ids.shape[1]
        units = list(range(1, T - 1))
        with torch.no_grad():
            out = model(**enc); yhat = int(out.logits[0].argmax())
            attns = out.attentions; last_hs = out.hidden_states[-1][0]

        def _short(mask_idx):
            keep = [p for p in range(T) if p not in set(mask_idx)]
            return (ids[:, keep], attn[:, keep])

        def conf(mask_idx):
            if mask_mode == "delete":
                sids, satt = _short(mask_idx)
                with torch.no_grad():
                    return float(model(input_ids=sids, attention_mask=satt
                                       ).logits[0].softmax(0)[yhat])
            mids = ids.clone(); _fill(mids, mask_idx)
            with torch.no_grad():
                return float(model(input_ids=mids, attention_mask=attn
                                   ).logits[0].softmax(0)[yhat])

        def energy(mask_idx):
            if score_mode == "plausibility" and mlm is not None:
                if mask_mode == "delete":
                    sids, _ = _short(mask_idx)
                    inter = list(range(1, sids.shape[1] - 1))
                    if not inter:
                        return 0.0
                    pos = [inter[i] for i in eprng.choice(
                        len(inter), size=min(6, len(inter)), replace=False)]
                    return plaus(sids, pos)
                if len(mask_idx) == 0:
                    if len(units) == 0:
                        return 0.0
                    pos = [units[i] for i in eprng.choice(
                        len(units), size=min(3, len(units)), replace=False)]
                    return plaus(ids, pos)
                mids = ids.clone(); _fill(mids, mask_idx)
                return plaus(mids, list(mask_idx))
            if mask_mode == "delete":
                sids, satt = _short(mask_idx)
                with torch.no_grad():
                    return ood_score(model(input_ids=sids, attention_mask=satt
                                           ).logits[0], score_mode)
            mids = ids.clone(); _fill(mids, mask_idx)
            with torch.no_grad():
                return ood_score(model(input_ids=mids, attention_mask=attn
                                       ).logits[0], score_mode)

        sal = {"random": rng.random(len(units))}
        if lime_only:
            lm, sh = lime_shap_saliency(model, ids, attn, yhat, units, device,
                                        n_samples=64, rng=limerng)
            sal["lime"], sal["kernelshap"] = lm, sh
        else:
            sal["raw_attention"] = \
                attns[-1][0].mean(0)[0][units].detach().cpu().numpy()
            sal["rollout"] = rollout(attns)[units].detach().cpu().numpy()
            sal["integrated_gradients"] = _ig_text(model, ids, attn, yhat, tok,
                                                   device, ig_steps)[units]
            try:
                sal["grad_x_input"] = _gradxinput_text(model, ids, attn,
                                                       yhat)[units]
            except Exception:
                pass
            if protos is not None:
                sal["prototype"] = proto_saliency(
                    last_hs[units].detach().cpu().numpy(), protos)
            if "attnlrp" in names:
                a = attnlrp_saliency("text", model, enc, yhat, units)
                if a is not None:
                    sal["attnlrp"] = a
        return (units, conf, energy, sal)

    return (texts, make_case, calib, names, data_src)


def _ig_text(model, ids, attn, yhat, tok, device, steps=16):
    import torch
    emb = model.get_input_embeddings()
    x = emb(ids)
    base = emb(torch.full_like(ids, tok.mask_token_id))
    total = torch.zeros_like(x)
    for a in torch.linspace(0, 1, steps, device=device):
        pt = (base + a * (x - base)).detach().requires_grad_(True)
        logit = model(inputs_embeds=pt, attention_mask=attn).logits[0, yhat]
        (g,) = torch.autograd.grad(logit, pt)
        total = total + g
    return ((x - base) * total / steps)[0].norm(dim=-1).detach().cpu().numpy()


def _gradxinput_text(model, ids, attn, yhat):
    """Gradient x input over token embeddings (Shrikumar et al. 2017): one
    backward pass at the real input, no integration path."""
    import torch
    emb = model.get_input_embeddings()
    x = emb(ids).detach().requires_grad_(True)
    logit = model(inputs_embeds=x, attention_mask=attn).logits[0, yhat]
    (g,) = torch.autograd.grad(logit, x)
    return (x * g)[0].norm(dim=-1).detach().cpu().numpy()


# --------------------------------------------------------------------------- #
# VISION task (ViT / CIFAR-10 or ImageNet-domain)
# --------------------------------------------------------------------------- #
def vision_case_provider(device, n_calib, rng,
                         ig_steps=8, score_mode="energy", mask_mode="zero",
                         vision_data="cifar10",
                         model_name="google/vit-base-patch16-224",
                         guard_lm="bert"):
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    proc = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(
        model_name, output_attentions=True,
        output_hidden_states=True).to(device).eval()
    imgs, data_src = load_images(n_calib + 400, rng, source=vision_data)
    G = 14

    def pv_of(img):
        return proc(images=img.convert("RGB"),
                    return_tensors="pt").pixel_values.to(device)

    @torch.no_grad()
    def _energy(pv):
        return ood_score(model(pixel_values=pv).logits[0], score_mode)

    calib = np.array([_energy(pv_of(im)) for im in imgs[:n_calib]])

    pmu = psd = None
    eprng = np.random.default_rng(7)
    if score_mode == "plausibility":
        pmu, psd = pixel_value_dist([pv_of(im) for im in imgs[:min(64, n_calib)]])
        cprng = np.random.default_rng(2024)
        calib = np.array([patch_value_score(
            pv_of(im),
            list(cprng.choice(G * G, size=16, replace=False)),
            G, 16, pmu, psd)
            for im in imgs[:n_calib]])

    dino = None
    dbank = None
    if score_mode == "plausibility" and guard_lm.startswith("pair"):
        dino = dino_load(device)
        _toks = []
        brng = np.random.default_rng(77)
        for im in imgs[:min(200, n_calib)]:
            t = dino_tokens(dino, pv_of(im))
            _toks.append(t[list(brng.choice(t.shape[0], size=40,
                                            replace=False))])
        dbank = torch.cat(_toks, 0)
        print("[guard] TWO-WITNESS vision guard: patch-intensity z-score + "
              "DINO ViT-S/16 structural distance (bank %d tokens; A3)"
              % dbank.shape[0])
        cprng2 = np.random.default_rng(2024)
        _cal = []
        for im in imgs[:n_calib]:
            pos = list(cprng2.choice(G * G, size=16, replace=False))
            pvi = pv_of(im)
            _cal.append((patch_value_score(pvi, pos, G, 16, pmu, psd),
                         dino_score(dino, dbank, pvi, pos)))
        calib = np.array(_cal)

    bank = []
    with torch.no_grad():
        for im in imgs[:min(24, n_calib)]:
            hs = model(pixel_values=pv_of(im)).hidden_states[-1][0]
            bank.append(hs[1:].detach().cpu().numpy())
    protos = mini_kmeans(np.concatenate(bank, 0), 64) if bank else None

    names = ["raw_attention", "rollout", "integrated_gradients", "grad_x_input",
             "prototype", "random"]
    if lxt_available():
        names.insert(2, "attnlrp")

    def mask_patches(pv, idx):
        m = pv.clone()
        src = None
        if mask_mode == "infill":
            import torchvision.transforms.functional as TF
            src = TF.gaussian_blur(pv, kernel_size=31, sigma=8.0)
        for p in idx:
            r, c = divmod(int(p), G)
            sl = (slice(None), slice(None),
                  slice(r * 16, (r + 1) * 16), slice(c * 16, (c + 1) * 16))
            m[sl] = src[sl] if src is not None else 0.0
        return m

    def make_case(img):
        pv = pv_of(img)
        with torch.no_grad():
            out = model(pixel_values=pv)
            yhat = int(out.logits[0].argmax())
            attns = out.attentions
            last_hs = out.hidden_states[-1][0]
        units = list(range(G * G))

        def conf(idx):
            with torch.no_grad():
                return float(model(pixel_values=mask_patches(pv, idx)
                                   ).logits[0].softmax(0)[yhat])

        def energy(idx):
            if score_mode == "plausibility":
                if len(idx) == 0:
                    base = list(eprng.choice(G * G, size=16, replace=False))
                    a = patch_value_score(pv, base, G, 16, pmu, psd)
                    if dino is None:
                        return a
                    return (a, dino_score(dino, dbank, pv, base))
                mp = mask_patches(pv, idx)
                a = patch_value_score(mp, idx, G, 16, pmu, psd)
                if dino is None:
                    return a
                return (a, dino_score(dino, dbank, mp, idx))
            with torch.no_grad():
                return ood_score(model(pixel_values=mask_patches(pv, idx)
                                       ).logits[0], score_mode)

        sal = {
            "raw_attention": attns[-1][0].mean(0)[0, 1:].detach().cpu().numpy(),
            "rollout": rollout(attns)[1:].detach().cpu().numpy(),
            "integrated_gradients": _ig_vision(model, pv, yhat, device, G, ig_steps),
            "random": rng.random(len(units)),
        }
        try:
            sal["grad_x_input"] = _gradxinput_vision(model, pv, yhat, G)
        except Exception:
            pass
        if protos is not None:
            sal["prototype"] = proto_saliency(
                last_hs[1:].detach().cpu().numpy(), protos)
        if "attnlrp" in names:
            a = attnlrp_saliency("vision", model, {"pixel_values": pv}, yhat, units)
            if a is not None:
                sal["attnlrp"] = a
        return (units, conf, energy, sal)

    return (imgs, make_case, calib, names, data_src)


def _ig_vision(model, pv, yhat, device, G, steps=8):
    import torch
    base = torch.zeros_like(pv)
    total = torch.zeros_like(pv)
    for a in torch.linspace(0, 1, steps, device=device):
        pt = (base + a * (pv - base)).detach().requires_grad_(True)
        logit = model(pixel_values=pt).logits[0, yhat]
        (g,) = torch.autograd.grad(logit, pt)
        total = total + g
    attr = ((pv - base) * total / steps)[0].abs().sum(0)
    patch = attr.unfold(0, 16, 16).unfold(1, 16, 16).sum((-1, -2))
    return patch.reshape(-1).detach().cpu().numpy()


def _gradxinput_vision(model, pv, yhat, G):
    """Gradient x input over pixels (one backward pass at the real image),
    pooled to 16x16 patches like the IG attribution."""
    import torch
    x = pv.detach().requires_grad_(True)
    logit = model(pixel_values=x).logits[0, yhat]
    (g,) = torch.autograd.grad(logit, x)
    attr = (x * g)[0].abs().sum(0)
    patch = attr.unfold(0, 16, 16).unfold(1, 16, 16).sum((-1, -2))
    return patch.reshape(-1).detach().cpu().numpy()


# --------------------------------------------------------------------------- #
# MEDICAL task (torchxrayvision DenseNet / chest X-rays)
# --------------------------------------------------------------------------- #
def medical_case_provider(device, n_calib, rng,
                          ig_steps=8, cxr_dir=None, score_mode="energy",
                          mask_mode="zero"):
    import torch
    import torchxrayvision as xrv

    model = xrv.models.DenseNet(weights="densenet121-res224-all").to(device).eval()
    imgs, data_src = load_cxr_images(n_calib + 200, rng, cxr_dir)
    G = 7

    def x_of(img):
        arr = np.asarray(img.convert("L").resize((224, 224)), dtype=np.float32)
        arr = arr / 255.0 * 2048.0 - 1024.0
        return torch.tensor(arr)[None, None].to(device)

    @torch.no_grad()
    def _energy(x):
        return ood_score(model(x)[0], score_mode)

    calib = np.array([_energy(x_of(im)) for im in imgs[:n_calib]])

    pmu = psd = None
    eprng = np.random.default_rng(7)
    if score_mode == "plausibility":
        pmu, psd = pixel_value_dist([x_of(im) for im in imgs[:min(64, n_calib)]])
        cprng = np.random.default_rng(2024)
        calib = np.array([patch_value_score(
            x_of(im),
            list(cprng.choice(G * G, size=8, replace=False)),
            G, 32, pmu, psd)
            for im in imgs[:n_calib]])

    bank = []
    with torch.no_grad():
        for im in imgs[:min(24, n_calib)]:
            f = model.features(x_of(im))[0]
            bank.append(f.reshape(f.shape[0], -1).T.detach().cpu().numpy())
    protos = mini_kmeans(np.concatenate(bank, 0), 64) if bank else None

    names = ["integrated_gradients", "prototype", "random"]

    def mask_patches(x, idx):
        m = x.clone()
        src = None
        if mask_mode == "infill":
            import torchvision.transforms.functional as TF
            src = TF.gaussian_blur(x, kernel_size=31, sigma=8.0)
        for p in idx:
            r, c = divmod(int(p), G)
            sl = (slice(None), slice(None),
                  slice(r * 32, (r + 1) * 32), slice(c * 32, (c + 1) * 32))
            m[sl] = src[sl] if src is not None else -1024.0
        return m

    def make_case(img):
        x = x_of(img)
        with torch.no_grad():
            out = model(x)[0]
            yhat = int(out.argmax())
            feat = model.features(x)[0]
        units = list(range(G * G))

        def conf(idx):
            with torch.no_grad():
                return float(model(mask_patches(x, idx))[0][yhat])

        def energy(idx):
            if score_mode == "plausibility":
                if len(idx) == 0:
                    base = list(eprng.choice(G * G, size=8, replace=False))
                    return patch_value_score(x, base, G, 32, pmu, psd)
                return patch_value_score(mask_patches(x, idx), idx, G, 32, pmu, psd)
            with torch.no_grad():
                return ood_score(model(mask_patches(x, idx))[0], score_mode)

        sal = {
            "integrated_gradients": _ig_medical(model, x, yhat, device, G, ig_steps),
            "random": rng.random(len(units)),
        }
        if protos is not None:
            cells = feat.reshape(feat.shape[0], -1).T.detach().cpu().numpy()
            sal["prototype"] = proto_saliency(cells, protos)
        return (units, conf, energy, sal)

    return (imgs, make_case, calib, names, data_src)


def _ig_medical(model, x, yhat, device, G, steps=8):
    import torch
    base = torch.full_like(x, -1024.0)
    total = torch.zeros_like(x)
    for a in torch.linspace(0, 1, steps, device=device):
        pt = (base + a * (x - base)).detach().requires_grad_(True)
        score = model(pt)[0, yhat]
        (g,) = torch.autograd.grad(score, pt)
        total = total + g
    attr = ((x - base) * total / steps)[0, 0].abs()
    patch = attr.unfold(0, 32, 32).unfold(1, 32, 32).sum((-1, -2))
    return patch.reshape(-1).detach().cpu().numpy()


# --------------------------------------------------------------------------- #
# the round loop (model-free; works for every task)
# --------------------------------------------------------------------------- #
def run_task(name, items, make_case, calib, explainers, rounds, k, alpha, delta,
             scale, seed, semisynth=False, monotone=False, monotone_agg="min",
             pool_protocol="tested", guard_both=False, verdict_rule="silence"):
    rng = np.random.default_rng(seed)
    explainers = list(explainers) + (
        ["oracle", "anti_oracle", "ood_pure"] if semisynth else [])
    bm = {e: BettingMartingale(mu0=0.5) for e in explainers}
    pair_mode = np.asarray(calib, dtype=object).ndim == 2
    ctm = {e: (PairGuard() if pair_mode else ConformalTestMartingale())
           for e in explainers}
    hit = {e: None for e in explainers}
    hit_ood = {e: None for e in explainers}
    bstream = {e: [] for e in explainers}
    aopc_gap = {e: [] for e in explainers}
    quar = {e: 0 for e in explainers}
    seen = {e: 0 for e in explainers}
    quar_pre = {e: 0 for e in explainers}
    seen_pre = {e: 0 for e in explainers}
    xi_cert = {e: None for e in explainers}
    comp_at_tau = {e: None for e in explainers}   # witness values when the guard first fires
    # optional second guard on the comparison input Pi_B(x_t) (--guard-both)
    ctmB = {e: (PairGuard() if pair_mode else ConformalTestMartingale())
            for e in explainers} if guard_both else None
    hit_oodB = {e: None for e in explainers}
    quarB = {e: 0 for e in explainers}
    maxB = {e: 0.0 for e in explainers}
    if pair_mode:
        _c = np.asarray([list(map(float, r)) for r in calib])
        baseA, baseB = list(_c[:, 0]), list(_c[:, 1])
    else:
        baseA, baseB = list(calib), None
    if pool_protocol == "tested":
        # Textbook online conformal test martingale (Vovk 2003): each
        # explainer's TESTED (masked) score joins its own pool after
        # testing, so the p-value stream is exactly Vovk's and Thm 2
        # applies verbatim. Cost: test-time contamination under the
        # alternative (slower detection only, never validity; cf. Shaer
        # et al. 2026, arXiv:2602.13848).
        poolA = {e: list(baseA) for e in explainers}
        poolB = {e: (list(baseB) if pair_mode else None) for e in explainers}
    else:
        # Legacy shared pool grown with clean inputs: faster detection
        # (no contamination) but shared-reference conformal p-values are
        # positively dependent (Bates et al. 2023), so delta-control is
        # empirical (simulated 0.008-0.03 <= 0.05), not Ville-exact.
        poolA = {e: baseA for e in explainers}
        poolB = {e: baseB for e in explainers}
    if guard_both:
        # the comparison-input guard always uses its own tested pools
        cpoolA = {e: list(baseA) for e in explainers}
        cpoolB = {e: (list(baseB) if pair_mode else None) for e in explainers}
    t0 = time.time()

    t = 0
    for item in items:
        if t >= rounds:
            break
        try:
            units, conf, energy, sal = make_case(item)
        except Exception:
            continue
        if len(units) <= 2 * k:
            continue
        t += 1
        c0 = conf(set())
        sal_round = dict(sal)
        if "random" in explainers:
            sal_round["random"] = rng.random(len(units))
        if semisynth:
            loo = np.array([c0 - conf({u}) for u in units])
            sal_round["oracle"] = loo
            sal_round["anti_oracle"] = -loo
            # ood_pure: prefers units that move the guard score, among the
            # half with the SMALLEST true (LOO) effect on the prediction.
            e0 = energy(set())
            ood_inc = np.array([energy({u}) - e0 for u in units])
            sal_round["ood_pure"] = np.where(loo <= np.median(loo), ood_inc, -np.inf)
        for e in explainers:
            if e not in sal_round:
                continue
            pre = hit[e] is None
            seen[e] += 1
            if pre:
                seen_pre[e] += 1
            order = np.argsort(-np.asarray(sal_round[e]))
            A_top = [units[j] for j in order[:k]]
            if monotone:
                gaps = []
                for kk in sorted({max(1, k // 2), k}):
                    Akk = [units[j] for j in order[:kk]]
                    Bkk = [units[j] for j in rng.choice(len(units), size=kk,
                                                        replace=False)]
                    gaps.append((c0 - conf(Akk)) - (c0 - conf(Bkk)))
                gap = float(np.mean(gaps)) if monotone_agg == "mean" else min(gaps)
                B = Bkk            # comparison set at the full size k
            else:
                B = [units[j] for j in rng.choice(len(units), size=k, replace=False)]
                gap = (c0 - conf(A_top)) - (c0 - conf(B))
            U = squash(gap, scale)
            bm[e].update(U); bstream[e].append(2 * U - 1)
            if hit[e] is None and bm[e].reject(alpha):
                hit[e] = t
            aopc_gap[e].append(gap)
            s_ood = energy(A_top)
            if pair_mode:
                ctm[e].update_pair(
                    conformal_pvalue(float(s_ood[0]), np.asarray(poolA[e])),
                    conformal_pvalue(float(s_ood[1]), np.asarray(poolB[e])))
                if pool_protocol == "tested":
                    poolA[e].append(float(s_ood[0]))
                    poolB[e].append(float(s_ood[1]))
            else:
                ctm[e].update(conformal_pvalue(s_ood, np.asarray(poolA[e])))
                if pool_protocol == "tested":
                    poolA[e].append(float(s_ood))
            if ctm[e].flag(delta):
                quar[e] += 1
                if pre:
                    quar_pre[e] += 1
                if hit_ood[e] is None:
                    hit_ood[e] = t
                    if pair_mode:
                        comp_at_tau[e] = [round(ctm[e].a.value, 4),
                                          round(ctm[e].b.value, 4)]
            if hit[e] == t and xi_cert[e] is None:
                xi_cert[e] = float(ctm[e].value)
            if guard_both:
                # same construction, on the comparison input Pi_B(x_t)
                s_b = energy(B)
                if pair_mode:
                    ctmB[e].update_pair(
                        conformal_pvalue(float(s_b[0]), np.asarray(cpoolA[e])),
                        conformal_pvalue(float(s_b[1]), np.asarray(cpoolB[e])))
                    cpoolA[e].append(float(s_b[0]))
                    cpoolB[e].append(float(s_b[1]))
                else:
                    ctmB[e].update(conformal_pvalue(s_b, np.asarray(cpoolA[e])))
                    cpoolA[e].append(float(s_b))
                maxB[e] = max(maxB[e], float(ctmB[e].value))
                if ctmB[e].flag(delta):
                    quarB[e] += 1
                    if hit_oodB[e] is None:
                        hit_oodB[e] = t
        if pool_protocol == "clean":
            _e0 = energy(set())
            if pair_mode:
                baseA.append(float(_e0[0])); baseB.append(float(_e0[1]))
            else:
                baseA.append(_e0)
        if t % 25 == 0:
            print("  [%s] round %d/%d  (%.0fs)" % (name, t, rounds,
                                                   time.time() - t0))

    active = [e for e in explainers if seen[e] > 0]
    evals = [bm[e].wealth for e in active]
    rej = ebh(evals, alpha)
    res = {"task": name, "rounds": t,
           "wall_clock_s": round(time.time() - t0, 1),
           "explainers": {}}
    for i, e in enumerate(active):
        K = len(bstream[e])
        F = float(np.mean(bstream[e])) if K else 0.0
        h = azuma_halfwidth(K, 1.0) if K else float("nan")
        tw, to = hit[e], hit_ood[e]
        # "race" rule (submitted version): faithful if the wealth crossed
        # strictly before the guard; quarantined if the guard crossed first.
        if tw is not None and (to is None or tw < to):
            verdict_race = "faithful"
        elif to is not None and (tw is None or to <= tw):
            verdict_race = "quarantined"
        else:
            verdict_race = "inconclusive"
        # "silence" rule (camera-ready, Algorithm 1): a certification stands
        # only if the guard stays silent over the whole budget; with
        # --guard-both the comparison-input guard must stay silent as well.
        fired = (to is not None) or (guard_both and hit_oodB[e] is not None)
        verdict_silence = ("quarantined" if fired else
                           "faithful" if tw is not None else "inconclusive")
        verdict = verdict_silence if verdict_rule == "silence" else verdict_race
        res["explainers"][e] = {
            "e_value": float(bm[e].wealth),
            "p_value": float(bm[e].pvalue()),
            "reject": bool(bm[e].reject(alpha)),
            "rounds_to_significance": tw,
            "tau_ood": to,
            "verdict": verdict,
            "verdict_race": verdict_race,
            "verdict_silence": verdict_silence,
            "ebh_faithful": bool(rej[i]),
            "aopc_gap": round(float(np.mean(aopc_gap[e])), 4) if K else None,
            "coeff_F": round(F, 4),
            "coeff_CI": [round(F - h, 4), round(F + h, 4)],
            "ood_quarantine_frac": round(quar[e] / max(t, 1), 3),
            "ood_frac_pre_cert": (round(quar_pre[e] / seen_pre[e], 3)
                                  if seen_pre[e] else 0.0),
            "xi_at_cert": (round(xi_cert[e], 4) if xi_cert[e] is not None else None),
            "gap_stream": [round(float(g), 4) for g in aopc_gap[e]],
            "guard_components_final": ([round(ctm[e].a.value, 4),
                                        round(ctm[e].b.value, 4)]
                                       if pair_mode else None),
            "guard_components_at_tau_ood": comp_at_tau[e],
        }
        if guard_both:
            res["explainers"][e].update({
                "tau_ood_B": hit_oodB[e],
                "ood_quarantine_frac_B": round(quarB[e] / max(t, 1), 3),
                "guard_B_max": round(maxB[e], 4),
                "guard_B_final": round(float(ctmB[e].value), 4),
                "guard_B_components_final": ([round(ctmB[e].a.value, 4),
                                              round(ctmB[e].b.value, 4)]
                                             if pair_mode else None),
            })
    return res


def aggregate_seeds(per, name, data_source):
    """Aggregate per-seed run_task results into a stability summary."""
    out = {"task": name, "data_source": data_source, "n_seeds": len(per),
           "rounds": per[0]["rounds"],
           "wall_clock_s": round(sum(r["wall_clock_s"] for r in per), 1),
           "per_seed": per, "explainers": {}}
    for e in per[0]["explainers"]:
        ds = [r["explainers"][e] for r in per if e in r["explainers"]]
        verds = [d["verdict"] for d in ds]
        vc = {v: verds.count(v) for v in ("faithful", "quarantined", "inconclusive")}
        maj = max(vc, key=vc.get)
        evs = sorted(d["e_value"] for d in ds)
        tw = [d["rounds_to_significance"] for d in ds if d["rounds_to_significance"] is not None]
        to = [d["tau_ood"] for d in ds if d["tau_ood"] is not None]
        toB = [d["tau_ood_B"] for d in ds if d.get("tau_ood_B") is not None]
        Fs = [d["coeff_F"] for d in ds]
        gaps = [d["aopc_gap"] for d in ds if d.get("aopc_gap") is not None]
        out["explainers"][e] = {
            "verdict": maj,
            "verdict_counts": vc,                       # e.g. {"faithful":5,...}
            "e_value_median": float(np.median(evs)),
            "e_value_range": [float(evs[0]), float(evs[-1])],
            "tau_W_median": (float(np.median(tw)) if tw else None),
            "tau_ood_median": (float(np.median(to)) if to else None),
            "verdict_race_counts": {v: [d.get("verdict_race") for d in ds].count(v)
                                    for v in ("faithful", "quarantined", "inconclusive")},
            "tau_ood_B_median": (float(np.median(toB)) if toB else None),
            "guard_B_max": (max(d["guard_B_max"] for d in ds)
                            if all("guard_B_max" in d for d in ds) else None),
            "ebh_faithful_frac": round(sum(d["ebh_faithful"] for d in ds) / len(ds), 3),
            "ood_quarantine_frac_mean": round(float(np.mean(
                [d["ood_quarantine_frac"] for d in ds])), 3),
            "ood_frac_pre_cert_mean": round(float(np.mean(
                [d.get("ood_frac_pre_cert", 0.0) for d in ds])), 3),
            "coeff_F_mean": round(float(np.mean(Fs)), 4),
            "coeff_F_sd": round(float(np.std(Fs)), 4),
            "aopc_gap_mean": (round(float(np.mean(gaps)), 4) if gaps else None),
            "xi_at_cert_median": (float(np.median([d["xi_at_cert"] for d in ds
                                   if d.get("xi_at_cert") is not None]))
                                   if any(d.get("xi_at_cert") is not None for d in ds) else None),
        }
    return out


def run_seeds(name, provider_out, rounds, k, alpha, delta, scale, seeds,
              semisynth, monotone=False, monotone_agg="min", pool_protocol="tested",
              guard_both=False, verdict_rule="silence"):
    """Load-once, run the round loop over `seeds` seeds, return a stability summary."""
    items, make_case, calib, names, src = provider_out
    per = []
    for s in range(seeds):
        print("  [%s] seed %d/%d" % (name, s + 1, seeds))
        per.append(run_task(name, items, make_case, calib, names,
                            rounds, k, alpha, delta, scale, s, semisynth,
                            monotone, monotone_agg,
                            pool_protocol=pool_protocol,
                            guard_both=guard_both, verdict_rule=verdict_rule))
    return aggregate_seeds(per, name, src)


def print_table(res):
    print(f"\n=== {res['task']}  ({res['n_seeds']} seeds x {res['rounds']} rounds, "
          f"{res['wall_clock_s']}s; data: {res['data_source']}) ===")
    print(f"{'explainer':<22}{'verdict':>13}{'seeds':>7}{'e-val(med)':>12}"
          f"{'tauW':>7}{'tauOOD':>8}{'F':>8}{'OOD%':>7}")
    for e, d in res["explainers"].items():
        vc = d["verdict_counts"]; n = sum(vc.values())
        agree = f"{vc[d['verdict']]}/{n}"
        print(f"{e:<22}{d['verdict']:>13}{agree:>7}{d['e_value_median']:>12.2e}"
              f"{str(d['tau_W_median']):>7}{str(d['tau_ood_median']):>8}"
              f"{d['coeff_F_mean']:>8.3f}{d['ood_quarantine_frac_mean']*100:>6.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["text", "vision", "medical", "both", "all"],
                    default="all")
    ap.add_argument("--rounds", type=int, default=400, help="more rounds -> tighter Azuma CI")
    ap.add_argument("--k", type=int, default=None, help="subset size (task-specific default)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--scale", type=float, default=0.1)
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--ig-steps", type=int, default=0,
                    help="IG path steps (0 = task default: text 16, vision/medical 8)")
    ap.add_argument("--cxr-dir", default=None, help="folder of chest-X-ray images (optional)")
    ap.add_argument("--semisynth", action="store_true",
                    help="add planted oracle/anti-oracle controls (known ground truth "
                         "on the real model; LOO, cheap for text, slow for vision)")
    ap.add_argument("--seeds", type=int, default=5,
                    help="number of seeds for stability (verdict counts + variance)")
    ap.add_argument("--monotone", action="store_true",
                    help="stricter null: the top-k vs random gap must hold across "
                         "subset sizes (k/2 and k), not just at k")
    ap.add_argument("--monotone-agg", choices=["min", "mean"], default="min",
                    help="how to combine the per-subset-size gaps under --monotone: "
                         "'min' (every size must show a gap; harsh) or 'mean' "
                         "(gap holds on average; less harsh)")
    ap.add_argument("--ood-score", choices=["energy", "msp", "plausibility"],
                    default="energy",
                    help="guard nonconformity score: energy/msp (logit-based, "
                         "prediction-coupled) or plausibility (prediction-independent "
                         "input score: MLM-PNLL for text, patch-stat z-distance for "
                         "images) -- the recommended score")
    ap.add_argument("--mask", choices=["default", "infill", "adversarial", "delete"],
                    default="default",
                    help="perturbation operator: default ([MASK]/zero/air); in-fill "
                         "(on-manifold); adversarial (text: fluent context-implausible "
                         "real word); delete (text: drop the tokens---the standard "
                         "ERASER-style operator, naturally off-manifold)")
    ap.add_argument("--text-model", default="textattack/bert-base-uncased-SST-2",
                    help="text classifier (e.g. a RoBERTa-large sentiment model for a "
                         "stronger/modern benchmark)")
    ap.add_argument("--vision-data", choices=["cifar10", "imagenet"], default="cifar10",
                    help="vision images: cifar10, or native full-res ImageNet-domain "
                         "images (ungated Imagenette) -- the ViT's native task")
    ap.add_argument("--pool-protocol", choices=["tested", "clean"],
                    default="tested",
                    help="conformal pool update: tested = Vovk online CTM "
                         "(masked score joins its explainer's pool; exact "
                         "Ville validity); clean = legacy shared clean-grown "
                         "pool (faster detection, empirical calibration)")
    ap.add_argument("--lime-only", action="store_true",
                    help="text: run only LIME + KernelSHAP (+ random) with "
                         "shared-sample deletion masking; skips the "
                         "other saliencies to save compute")
    ap.add_argument("--guard-lm", default="bert",
                    help="text plausibility scorer: 'bert' = MLM PNLL (same "
                         "family as the in-fill operator); a causal-LM HF name "
                         "e.g. 'gpt2' (cross-family ablation); or 'pair' / "
                         "'pair:<name>' = TWO-WITNESS guard, "
                         "Xi=(Xi_bert+Xi_causal)/2 at the same delta")
    ap.add_argument("--guard-both", action="store_true",
                    help="also run the guard on the comparison input Pi_B(x_t) "
                         "(a second guard with its own pools; doubles the "
                         "witness calls). A certification then needs both "
                         "guards silent.")
    ap.add_argument("--verdict-rule", choices=["silence", "race"],
                    default="silence",
                    help="silence (paper, Algorithm 1): faithful only if the "
                         "guard stays silent over the whole budget; race: the "
                         "rule of the submitted version (wealth before guard). "
                         "Both are always written to the JSON.")
    ap.add_argument("--json", default="results.json")
    a = ap.parse_args()
    if a.ood_score == "plausibility":
        print("[guard] using prediction-INDEPENDENT plausibility score "
              "(text: MLM-PNLL; image: patch-stat z-distance)")

    tmask = a.mask if a.mask in ("infill", "adversarial", "delete") else "token"
    imask = "infill" if a.mask == "infill" else "zero"

    dev = pick_device()
    print(f"device = {dev}  |  seeds = {a.seeds}  |  rounds = {a.rounds}"
          f"  |  ood-score = {a.ood_score}  |  mask = {a.mask}"
          f"  |  monotone = {a.monotone}"
          + (f" ({a.monotone_agg})" if a.monotone else ""))
    rng = np.random.default_rng(0)
    out = {"device": dev, "config": vars(a), "results": []}
    want = {"text", "vision", "medical"} if a.task == "all" \
        else {"text", "vision"} if a.task == "both" else {a.task}

    if "text" in want:
        print("\n[loading text classifier %s ...]" % a.text_model)
        prov = text_case_provider(dev, a.n_calib, rng,
                                  ig_steps=a.ig_steps or 16,
                                  score_mode=a.ood_score, mask_mode=tmask,
                                  model_name=a.text_model,
                                  guard_lm=a.guard_lm, lime_only=a.lime_only)
        tname = "text (%s)" % a.text_model.split("/")[-1]
        r = run_seeds(tname, prov, a.rounds, a.k or 3,
                      a.alpha, a.delta, a.scale, a.seeds, a.semisynth,
                      a.monotone, a.monotone_agg,
                      pool_protocol=a.pool_protocol,
                      guard_both=a.guard_both, verdict_rule=a.verdict_rule)
        print_table(r); out["results"].append(r)

    if "vision" in want:
        print("\n[loading ViT-B/16 / %s ...]" % a.vision_data)
        prov = vision_case_provider(dev, a.n_calib, rng,
                                    ig_steps=a.ig_steps or 8,
                                    score_mode=a.ood_score, mask_mode=imask,
                                    vision_data=a.vision_data,
                                    guard_lm=a.guard_lm)
        vname = "vision (ViT/%s)" % ("ImageNet" if a.vision_data == "imagenet"
                                     else "CIFAR-10")
        r = run_seeds(vname, prov, a.rounds, a.k or 16,
                      a.alpha, a.delta, a.scale, a.seeds, a.semisynth,
                      a.monotone, a.monotone_agg,
                      pool_protocol=a.pool_protocol,
                      guard_both=a.guard_both, verdict_rule=a.verdict_rule)
        print_table(r); out["results"].append(r)

    if "medical" in want:
        print("\n[loading chest-X-ray DenseNet (torchxrayvision) ...]")
        try:
            prov = medical_case_provider(dev, a.n_calib, rng,
                                         ig_steps=a.ig_steps or 8,
                                         cxr_dir=a.cxr_dir,
                                         score_mode=a.ood_score, mask_mode=imask)
            r = run_seeds("medical (DenseNet/CXR)", prov, a.rounds, a.k or 8,
                          a.alpha, a.delta, a.scale, a.seeds, a.semisynth,
                          a.monotone, a.monotone_agg,
                      pool_protocol=a.pool_protocol,
                      guard_both=a.guard_both, verdict_rule=a.verdict_rule)
            print_table(r); out["results"].append(r)
        except Exception as e:
            print("[medical] skipped (%s: %s). Install torchxrayvision or pass "
                  "--cxr-dir; rerun --task medical." % (type(e).__name__, e))

    with open(a.json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[wrote {a.json}]  Per explainer: coupled `verdict` (+ verdict_counts "
          f"across seeds), e_value_median, tau_W/tau_ood, coeff_F_mean, OOD%, and "
          f"`data_source`. Map verdict -> Table 2 (Ours); medians -> Table 1.")


if __name__ == "__main__":
    main()
