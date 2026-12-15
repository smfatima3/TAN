"""Pinned June–November 2026 comparisons, separate from matched TAN training."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .data import SOURCES
from .metrics import score, targets, select_on_validation

# Date is the checkpoint publication window, not the invention date of the backbone.
# Key, task or probe, model repository, immutable revision, implementation.
RELEASES = {
    "Jun-RoBERTa": ("goemotions", "LXDaugh/goemotions-28-emotion-model",
                    "d00a746388d8911b2526f96ebaea104588fce455", "classifier"),
    "Jul-DeBERTa": ("goemotions", "dev-abdullah-0909/goemotions-deberta-v3-asl",
                    "7b6c1b519007c540cb0980ee77cf5ef6b87ba2e1", "classifier"),
    "Aug-BERT-mini": ("ledgar", "SanskarKosare/bert-mini-ledgar-legal-classifier",
                      "7db194af1eedb6a7e872979cd6628795518af298", "classifier"),
    "Sep-DeBERTa": ("ledgar", "sidharthjatt/deberta-v3-base-ledgar",
                    "c3aeab024b6b96507986b6bbc23e54516b6c2163", "onnx"),
    "Oct-OpenEmotions": ("goemotions", "mts-the-architect/open-emotions-roberta-125m-fp32",
                         "66d6e6733f355b62f0897356017c0a78e9e62887", "classifier"),
    "Nov-RoBERTa": ("goemotions", "jeffespejo/roberta-base-goemotions-udea",
                    "db1937b21f272cd1ad0c7a67740bcc31440edd7d", "classifier"),
    "Jul-LFM2.5": ("both", "LiquidAI/LFM2.5-Encoder-230M",
                   "0b649ad0c684378b03d4d8304f7577a662ab89bc", "probe"),
    "Oct-UltraBERT": ("both", "dmis-lab/UltraBERT-150M",
                      "545ac9d9c7aece444f014ada5a1e9818132b4d35", "probe"),
    "Nov-NandiBERT": ("both", "FrontiersMind/NandiBERT-150M",
                      "d5b5f366e3fd12279613bb5333b0ba37699743a3", "probe"),
}


def label_names(task, cache):
    # Called after data.load has checked the pinned upstream file hashes.
    path = Path(cache) / SOURCES[task][1] / "train.parquet"
    features = json.loads(pq.read_schema(path).metadata[b"huggingface"])["info"]["features"]
    if task == "goemotions":
        return features["labels"]["feature"]["names"]
    return features["label"]["names"]


def label_order(mapping, expected):
    names = {int(i): label for i, label in mapping.items()}
    if sorted(names) != list(range(len(expected))) or set(names.values()) != set(expected):
        raise ValueError("External checkpoint does not provide the expected class names")
    ids = {name: i for i, name in names.items()}
    return [ids[name] for name in expected]


def evaluate(key, task, rows, manifest, cache, device, *, test=False, samples=None,
             batch=8, allow_custom=False, local_dir=None):
    """Evaluate a checkpoint or fit a linear SVM to frozen, masked mean embeddings."""
    target, name, rev, kind = RELEASES[key]
    if target not in ("both", task):
        raise ValueError("Wrong dataset for this checkpoint")
    if kind == "probe" and not allow_custom:
        raise ValueError("Encoder probes require explicit permission for pinned custom model code")
    if samples is not None and (test or kind == "probe" or not 1 <= samples <= len(rows["validation"])):
        raise ValueError("Small external checks are validation-only for task classifiers")
    from huggingface_hub import hf_hub_download
    import transformers
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    model_id = str(local_dir) if local_dir else name
    opts = dict(local_files_only=True) if local_dir else dict(revision=rev)
    custom = kind == "probe"
    if custom and not local_dir:
        opts["code_revision"] = rev
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=custom, **opts)
    width = 128 if task == "goemotions" else 512
    if kind == "onnx":
        import onnxruntime as ort
        def artifact(filename):
            return (Path(local_dir) / filename if local_dir else
                    Path(hf_hub_download(repo_id=name, filename=filename, revision=rev)))
        mapping = json.loads(artifact("config.json").read_text(encoding="utf-8"))["id2label"]
        session = ort.InferenceSession(str(artifact("model.onnx")), providers=["CPUExecutionProvider"])
        device = "cpu"
    else:
        cls = AutoModel if custom else AutoModelForSequenceClassification
        model, info = cls.from_pretrained(model_id, trust_remote_code=custom, use_safetensors=True,
                                          output_loading_info=True, **opts)
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError(f"Missing or incompatible weights for {name}: {info}")
        model.to(device).eval()
        if not custom:
            mapping = model.config.id2label
    if not custom:
        order = label_order(mapping, label_names(task, cache))

    @torch.inference_mode()
    def embed(part):
        chunks = []
        for start in range(0, len(part), batch):
            texts = [r["text"] for r in part[start:start+batch]]
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=width)
            if kind == "onnx":
                feed = {}
                for entry in session.get_inputs():
                    if entry.name == "token_type_ids" and entry.name not in enc:
                        enc[entry.name] = torch.zeros_like(enc["input_ids"])
                    dtype = np.int32 if entry.type == "tensor(int32)" else np.int64
                    feed[entry.name] = enc[entry.name].numpy().astype(dtype)
                value = session.run(None, feed)[0]
            elif custom:
                mask = enc["attention_mask"].to(device)
                hidden = model(input_ids=enc["input_ids"].to(device), attention_mask=mask).last_hidden_state
                values = (hidden.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
                value = torch.nn.functional.normalize(values).cpu().numpy()
            else:
                value = model(**enc.to(device)).logits.float().cpu().numpy()
            if value.ndim != 2 or len(value) != len(texts) or not np.isfinite(value).all():
                raise ValueError("Invalid model output")
            chunks.append(value)
        return np.concatenate(chunks)

    if custom:
        from sklearn.multiclass import OneVsRestClassifier
        from sklearn.svm import LinearSVC
        clf = OneVsRestClassifier(LinearSVC(C=1.0, dual=False, max_iter=5000, random_state=0))
        clf.fit(embed(rows["train"]), targets(rows["train"], task))

    def outputs(part):
        x = embed(part)
        if custom:
            x = clf.decision_function(x)
        else:
            if x.shape[1] != len(order):
                raise ValueError("Classifier output width mismatch")
            x = x[:, order]
            if task == "goemotions":
                x = torch.from_numpy(x).sigmoid().numpy()
        return targets(part, task), x

    grid = [None]
    if task == "goemotions":
        grid = ([i/10 for i in range(-9, 2)] if custom else
                [i/100 for i in (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 55, 60, 65, 70, 80, 90)])
    val = select_on_validation(*outputs(rows["validation"][:samples]), grid)
    result = {"task": task, "model": key, "repo": name, "revision": rev, "kind": kind,
              "device": device, "source": manifest, "max_length": width, "grid": grid,
              "local_override": local_dir is not None, "transformers": transformers.__version__,
              "scope": "external checkpoint, training history unverified" if not custom else
                       "frozen mean-pooled encoder with train-only linear SVM",
              "validation": val}
    if test:
        result["test"] = score(*outputs(rows["test"]), val["threshold"])
    return result
