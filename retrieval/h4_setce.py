"""MiniLM SetCE adaptation of Song & Lee, https://arxiv.org/abs/2607.05712v2.

This is a separately trained, joint token-level cross-encoder. We initialize
from all-MiniLM-L6-v2 directly, omitting the paper's DeBERTa ListCE stage.
Use §3.1's gold and adjacent-level hinge losses and Table 5's SetCE settings.
Standalone beam search scores all unique extensions and keeps the winning
set at the H3 budget. Within blocks of selected and unselected passages the
ranking uses singleton scores. No support labels enter search or inference.

prepare() runs on CPU. Repeated step() calls resume from the output directory
and results() loads the completed scores. Use a new directory per run.
"""
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from bridge_encoder import MiniLM
import h4_paraset as ps


MAX_LEN, QUESTION, PASSAGE = 192, 32, 96
BATCH, FORWARD_BATCH = 16, 256
LR, MARGIN, ADJACENT = 5e-6, .5, .2


class SetCE(MiniLM):
    """Reuse the audited BERT layers but train their parameters and a CLS head."""

    def __init__(self, path):
        super().__init__(path)
        for name, value in list(self.named_buffers()):
            delattr(self, name)
            if value.is_floating_point() and name.startswith(("embeddings__", "encoder__")):
                self.register_parameter(name, torch.nn.Parameter(value.float()))
        self.head = torch.nn.Linear(384, 1)

    def forward(self, ids):
        b, n = ids.shape
        live = ids.ne(0)
        sep = ids.eq(102).int()
        types = (sep.cumsum(1) - sep).clamp_max(1)
        x = F.embedding(ids, self.get("embeddings.word_embeddings.weight"))
        x = x + F.embedding(types, self.get("embeddings.token_type_embeddings.weight"))
        x = self.norm(x + self.get("embeddings.position_embeddings.weight")[:n],
                      "embeddings.LayerNorm")
        for i in range(6):
            base = f"encoder.layer.{i}."
            q, k, v = [self.linear(x, base+"attention.self."+name).reshape(
                b, n, 12, 32).transpose(1, 2) for name in ("query", "key", "value")]
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=live[:, None, None, :])
            ctx = self.linear(ctx.transpose(1, 2).reshape(b, n, 384), base+"attention.output.dense")
            x = self.norm(x+ctx, base+"attention.output.LayerNorm")
            ff = F.gelu(self.linear(x, base+"intermediate.dense"))
            x = self.norm(x+self.linear(ff, base+"output.dense"), base+"output.LayerNorm")
        return self.head(x[:, 0]).squeeze(1).float()


def _table(token_ids):
    tokens = np.zeros((len(token_ids), PASSAGE + 1), dtype=np.int32)
    for j, ids in enumerate(token_ids):
        if len(ids) < 2 or ids[0] != 101 or ids[-1] != 102:
            raise ValueError("Expected unpadded MiniLM tokens including CLS and SEP")
        size = min(len(ids), PASSAGE + 1)
        tokens[j, :size] = ids[:size]
        tokens[j, size - 1] = 102
    return tokens


def _pack(tokens, queries, passages):
    """Pack [CLS] q [SEP] p1 [SEP] ... with equal per-passage token caps."""
    size, k = passages.shape
    cap = min(PASSAGE, (MAX_LEN - QUESTION) // k)
    q = tokens[queries, :QUESTION].copy()
    p = tokens[passages, 1:cap+1].copy()
    q[:, -1] = np.where(q[:, -1] != 0, 102, 0)
    p[:, :, -1] = np.where(p[:, :, -1] != 0, 102, 0)
    raw = np.concatenate((q, p.reshape(size, -1)), 1)
    live = raw != 0
    columns = np.where(live, live.cumsum(1, dtype=np.int32)-1, MAX_LEN)
    result = np.zeros((size, MAX_LEN+1), dtype=np.int32)
    np.put_along_axis(result, columns, raw, axis=1)
    return result[:, :MAX_LEN]


def _training(rows, rng):
    """Prepare the same perturbations as ParaSet, with in-batch contrasts."""
    refs = [ps._reference(dict(row, p=row["pi"]), rng) for row in rows]
    groups = []
    for i, (gold, distractors) in enumerate(refs):
        sets = ps.contrasts(gold, distractors, rng)
        pi = list(rows[i]["pi"])
        known = {pi[j] for j in np.flatnonzero(rows[i]["y"])}
        if len(rows) > 1:
            j = (i + rng.randrange(1, len(rows))) % len(rows)
            if rows[j]["qi"] != rows[i]["qi"]:
                other = rows[j]["pi"]
                subset = rng.sample(range(len(other)), min(len(gold), len(other)))
                for negative in (refs[j][0], subset):
                    elements = [other[t] for t in negative]
                    if known.isdisjoint(elements):
                        sets.append(tuple(range(len(pi), len(pi) + len(elements))))
                        pi.extend(elements)
        groups.append((rows[i]["qi"], [[pi[j] for j in s] for s in sets], ps.levels(sets)))
    return groups


def _write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf8")
    temp.replace(path)


def prepare(dataset, train_rows, eval_rows, token_ids, out, seed=42, limit=4096, epochs=1,
            proposals=None):
    """Rows have qi and pi indices into token_ids. Only train_rows need y/groups."""
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if (out / "prepared.json").exists():
        raise FileExistsError("SetCE run already prepared. Resume with step() or use a new directory")
    if not train_rows or not eval_rows or epochs < 1 or (limit is not None and limit < 1):
        raise ValueError("SetCE requires nonempty inputs and positive epochs and training size")
    rng = random.Random(seed)
    count = len(train_rows) if limit is None else min(limit, len(train_rows))
    selected = rng.sample(range(len(train_rows)), count)
    tokens = _table(token_ids)
    train = []
    for start in range(0, count, BATCH):
        train.extend(_training([train_rows[i] for i in selected[start:start+BATCH]], rng))
    size = max(len(sets) for _, sets, _ in train)
    ranks = np.full((count, size), -1, dtype=np.int32)
    # Contiguous valid sequences only. Offsets map each query to its proposals.
    offsets = np.cumsum([0] + [len(sets) for _, sets, _ in train])
    inputs = np.lib.format.open_memmap(out/"train.npy", mode="w+", dtype=np.int32,
                                       shape=(int(offsets[-1]), MAX_LEN))
    for start in range(0, count, 256):
        by_size = {}
        for i, (qi, sets, levels) in enumerate(train[start:start+256], start):
            ranks[i, :len(sets)] = levels
            for j, s in enumerate(sets):
                by_size.setdefault(len(s), []).append((offsets[i] + j, qi, s))
        for batch in by_size.values():
            dest, qi, pi = zip(*batch)
            inputs[list(dest)] = _pack(tokens, np.asarray(qi), np.asarray(pi))
    inputs.flush()
    np.savez(out/"train_index.npz", offsets=offsets, ranks=ranks, selected=selected)
    # Only token IDs and question boundaries survive into the inference inputs.
    lengths = np.array([len(row["pi"]) for row in eval_rows], dtype=np.int64)
    if np.any(lengths <= 0):
        raise ValueError("Empty evaluation pool")
    indices = [i for row in eval_rows for i in (row["qi"], *row["pi"])]
    np.save(out/"eval.npy", tokens[indices])
    np.save(out/"lengths.npy", lengths)
    np.save(out/"scores.npy", np.full(lengths.sum(), np.nan, dtype=np.float32))
    config = dict(method="SetCE MiniLM direct initialization, fixed-budget adaptation",
                  source="https://arxiv.org/abs/2607.05712v2", dataset=dataset, seed=seed,
                  train_queries=count, train_population=len(train_rows), epochs=epochs,
                  train_sets=int(offsets[-1]), eval_queries=len(eval_rows), candidates=len(indices)-len(eval_rows),
                  budget=ps.BUDGET[dataset], beam=ps.BEAM, max_len=MAX_LEN, question_cap=QUESTION,
                  passage_cap=PASSAGE, optimizer="AdamW", lr=LR, weight_decay=.01,
                  batch_size=BATCH, margin=MARGIN, adjacent=ADJACENT,
                  listce_pretraining=False, train_encoder=True,
                  scores="negative zero-based ranks, selected set first, then singleton order")
    _write(out/"prepared.json", config)
    if proposals is not None:
        attach_proposals(out, proposals)
    return config


def attach_proposals(out, proposals):
    """Supply top fixed-size ParaSet proposals in original evaluation order."""
    out = Path(out)
    if (out/"progress.json").exists():
        raise ValueError("Attach ParaSet proposals before starting inference")
    config = json.loads((out/"prepared.json").read_bytes())
    lengths = np.load(out/"lengths.npy")
    proposals = np.asarray(proposals)
    if proposals.shape != (len(lengths), 10, config["budget"]) or proposals.dtype.kind != "i":
        raise ValueError("Expected ten padded integer proposals per query")
    for n, block in zip(lengths, proposals):
        k = min(n, config["budget"])
        valid = block[:, 0] >= 0
        live = block[valid, :k]
        if (not len(live) or np.any(block[~valid] != -1) or np.any(block[:, k:] != -1)
                or np.any(live < 0) or np.any(live >= n) or np.any(np.diff(live, axis=1) <= 0)
                or len(np.unique(live, axis=0)) != len(live)):
            raise ValueError("Invalid or duplicated fixed-size proposal")
    np.save(out/"proposals.npy", proposals.astype(np.int32))
    np.save(out/"combined.npy", np.full(lengths.sum(), np.nan, dtype=np.float32))


def _train_step(model, out, config, device, deadline):
    n = config["train_queries"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01,
                                  fused=True if device.type == "cuda" else None)
    resume = out/"resume.pt"
    cursor, sums = 0, [0.] * config["epochs"]
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        cursor, sums = state["cursor"], state["sums"]
        del state
    inputs = np.load(out/"train.npy", mmap_mode="c")
    with np.load(out/"train_index.npz") as index:
        offsets, ranks = index["offsets"], index["ranks"]
    total = config["epochs"] * n
    model.train()
    while cursor < total:
        epoch, first = divmod(cursor, n)
        last = min(first + BATCH, n)
        x = torch.from_numpy(inputs[offsets[first]:offsets[last]]).to(device)
        levels = torch.from_numpy(ranks[first:last]).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            valid = model(x)
        scores = valid.new_zeros(levels.shape).masked_scatter(levels >= 0, valid)
        loss = ps.ranking_loss(scores, levels, ADJACENT, MARGIN)
        loss.backward()
        optimizer.step()
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Nonfinite SetCE training loss")
        sums[epoch] += value * (last - first)
        cursor += last - first
        if time.monotonic() >= deadline and cursor < total:
            temp = out/"resume.tmp"
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                            cursor=cursor, sums=sums), temp)
            temp.replace(resume)
            return dict(done=False, phase="train", progress=cursor, total=total)
    temp = out/"weights.tmp"
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(temp))
    temp.replace(out/"setce.safetensors")
    info = dict(losses=[s / n for s in sums], parameters=sum(p.numel() for p in model.parameters()))
    _write(out/"fitted.json", info)
    resume.unlink(missing_ok=True)
    return dict(done=False, phase="eval", progress=0, total=config["eval_queries"])


def _joint(model, tokens, qi, pi, device):
    x = _pack(tokens, qi, pi)
    width = min(MAX_LEN, 8 * ((np.count_nonzero(x, axis=1).max()+7)//8))
    ids = torch.from_numpy(x[:, :width].copy()).to(device)
    scores = torch.cat([model(chunk) for chunk in ids.split(FORWARD_BATCH)]).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite SetCE score")
    return scores


def _ranking(n, winner, singletons):
    selected = np.zeros(n, np.int8)
    selected[list(winner)] = 1
    ranked = np.lexsort((np.arange(n), -singletons, -selected))
    return -np.argsort(ranked).astype(np.float32)


@torch.inference_mode()
def _search(model, tokens, lengths, budget, device, proposals=None):
    """Batch exact unique expansions across queries. Every set gets a new forward pass."""
    starts = np.cumsum(lengths + 1) - lengths - 1
    beams = [[()] for _ in lengths]
    singletons = [None] * len(lengths)
    count = 0
    for depth in range(1, min(budget, max(lengths)) + 1):
        sets = [ps._expand(beam, n) if n >= depth else [] for beam, n in zip(beams, lengths)]
        qi = np.repeat(starts, [len(s) for s in sets])
        pi = np.asarray([group for s in sets for group in s]) + qi[:, None] + 1
        scores = _joint(model, tokens, qi, pi, device)
        offset = 0
        for j, s in enumerate(sets):
            if not s:
                continue
            values = scores[offset:offset+len(s)]
            if depth == 1:
                singletons[j] = values
            best = np.argsort(-values, kind="stable")[:ps.BEAM]
            beams[j] = [s[i] for i in best]
            offset += len(s)
        count += len(scores)
    output = np.concatenate([_ranking(n, beam[0], values)
                             for n, beam, values in zip(lengths, beams, singletons)])
    if proposals is None:
        return output, count, None
    # SetCE alone chooses among the submitted proposals. The separate beam
    # supplies singleton scores solely to order the two blocks of the ranking.
    reranked = np.full(proposals.shape[:2], -np.inf, dtype=np.float32)
    sizes = (proposals >= 0).sum(2)
    for depth in range(1, budget + 1):
        owner, slots = np.nonzero(sizes == depth)
        if len(owner):
            qi = starts[owner]
            pi = proposals[owner, slots, :depth] + qi[:, None] + 1
            reranked[owner, slots] = _joint(model, tokens, qi, pi, device)
    best = proposals[np.arange(len(lengths)), reranked.argmax(1)]
    combined = np.concatenate([_ranking(n, s[s >= 0], values)
                               for n, s, values in zip(lengths, best, singletons)])
    return output, count, combined


def _eval_step(model, out, config, device, deadline):
    model.load_state_dict(load_file(str(out/"setce.safetensors"), device="cpu"))
    model.eval()
    if device.type == "cuda":
        model.bfloat16()
    tokens = np.load(out/"eval.npy", mmap_mode="r")
    lengths = np.load(out/"lengths.npy")
    offsets = np.cumsum(np.r_[0, lengths])
    output = np.load(out/"scores.npy", mmap_mode="r+")
    proposals = None
    if (out/"proposals.npy").exists():
        proposals = np.load(out/"proposals.npy")
        combined = np.load(out/"combined.npy", mmap_mode="r+")
    progress = out/"progress.json"
    state = json.loads(progress.read_bytes()) if progress.exists() else dict(progress=0, eval_sets=0)
    cursor = state["progress"]
    while cursor < len(lengths):
        end = min(cursor + 32, len(lengths))
        first, last = offsets[cursor], offsets[end]
        scores, cost, extra = _search(model, tokens[first+cursor:last+end], lengths[cursor:end],
                                      config["budget"], device,
                                      None if proposals is None else proposals[cursor:end])
        output[first:last] = scores
        if proposals is not None:
            combined[first:last] = extra
        cursor = end
        state.update(phase="eval", progress=cursor, total=len(lengths),
                     eval_sets=state["eval_sets"] + cost, done=cursor == len(lengths))
        if time.monotonic() >= deadline:
            break
    output.flush()
    if proposals is not None:
        combined.flush()
    _write(progress, state)
    return state


def step(out, weights, device="cuda", seconds=72):
    """One timed training or inference slice. Checkpoints are written after the slice."""
    deadline = time.monotonic() + seconds
    out, device = Path(out), torch.device(device)
    config = json.loads((out/"prepared.json").read_bytes())
    torch.manual_seed(config["seed"])
    model = SetCE(weights).to(device)
    if (out/"fitted.json").exists():
        return _eval_step(model, out, config, device, deadline)
    return _train_step(model, out, config, device, deadline)


def results(out, combined=False):
    out = Path(out)
    meta = json.loads((out/"prepared.json").read_bytes())
    progress = json.loads((out/"progress.json").read_bytes())
    scores = np.load(out/("combined.npy" if combined else "scores.npy"))
    if not progress["done"] or len(scores) != meta["candidates"] or not np.isfinite(scores).all():
        raise ValueError("Incomplete SetCE run")
    meta.update(json.loads((out/"fitted.json").read_bytes()), eval_sets=progress["eval_sets"])
    if combined:
        proposals = np.load(out/"proposals.npy")
        meta.update(method="ParaSet top-10 to MiniLM SetCE, fixed-budget adaptation",
                    proposals_per_query=10, eval_sets=int((proposals[:, :, 0] >= 0).sum()),
                    scores="negative ranks, winning proposal first, then singleton SetCE order")
    return scores, meta
