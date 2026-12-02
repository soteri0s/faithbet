"""
Model backends (require torch + transformers).

Each backend returns a `Case` provider that yields, per round, the objects the
faithfulness loop needs:
    confidence_fn(masked_units) -> c in [0,1]
    saliency[name]              -> (d,) saliency from each explainer
    nonconformity(masked_units) -> OOD score (for the conformal guard)
Imports are guarded; use the 'dummy' backend (run.py) to exercise the pipeline
without torch.
"""
from __future__ import annotations
import numpy as np

try:
    import torch
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              AutoImageProcessor, AutoModelForImageClassification)
    _HAS = True
except Exception:  # pragma: no cover
    _HAS = False


def load_bert_sst2(name: str = "textattack/bert-base-uncased-SST-2",
                   device: str = "cpu"):
    """Text backend: BERT fine-tuned on SST-2.

    Returns (tokenizer, model). Maskable units = tokens; masking = replace token
    with [MASK]; nonconformity = negative max-softmax (energy-style) of the
    perturbed input vs an in-distribution calibration pool.
    """
    if not _HAS:
        raise ImportError("Needs: pip install torch transformers datasets")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    return tok, model


def load_vit(name: str = "google/vit-base-patch16-224", device: str = "cpu"):
    """Vision backend: ViT. Maskable units = 16x16 patches; masking = set patch
    to the dataset mean (or in-paint); nonconformity = feature-space distance to
    the nearest in-distribution exemplar."""
    if not _HAS:
        raise ImportError("Needs: pip install torch transformers datasets")
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForImageClassification.from_pretrained(name).to(device).eval()
    return proc, model


def load_medgemma_vision(name: str = "google/medsiglip-448", device: str = "mps"):
    """Alternative medical backend (OPEN data + OPEN weights). NOT used in the
    paper: the paper's medical runs use the torchxrayvision chest X-ray
    DenseNet (see run_benchmark.py).

    Uses the MedSigLIP vision encoder that powers MedGemma; maskable units =
    image patches, exactly like load_vit. Pair with the fully public NIH
    ChestX-ray14 dataset (no credentialed access). The patch embeddings give a
    natural nonconformity score (distance to the nearest in-distribution
    exemplar) for the conformal OOD guard. On Apple silicon set device='mps';
    the 400M-param encoder fits easily. The full MedGemma-4B chat model can be
    loaded similarly for text+image reasoning if desired.
    """
    if not _HAS:
        raise ImportError("Needs: pip install torch transformers datasets; "
                          "MedGemma/MedSigLIP weights from Hugging Face (open).")
    proc = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForImageClassification.from_pretrained(name).to(device).eval()
    return proc, model


# --- Example text confidence / saliency wiring (template) ----------------------
def bert_confidence_fn(tok, model, text_tokens, device="cpu"):
    """Return a closure c(masked_idx)->confidence for a fixed tokenized input.
    `text_tokens` is a list of token ids; masking replaces positions with
    tokenizer.mask_token_id."""
    if not _HAS:
        raise ImportError("Needs torch + transformers")
    base_ids = torch.tensor([text_tokens], device=device)
    with torch.no_grad():
        pred = model(base_ids).logits.softmax(-1)
    target = int(pred.argmax())

    def c(masked_idx):
        ids = base_ids.clone()
        if len(masked_idx):
            ids[0, list(masked_idx)] = tok.mask_token_id
        with torch.no_grad():
            return float(model(ids).logits.softmax(-1)[0, target])
    return c, target
