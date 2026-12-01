"""Training-free edit layer: a baseline ported from wtable-lm.

Source: Youngseong Kim, "A Language Model Architecture Whose Initial Weights an LLM Can Write as Code"
(preprint 10.20944/preprints202611.3172.v1), code https://github.com/Kim-Ai-gpu/wtable-lm (MIT),
`wtable/edit_overlay.py` at commit 970a1fc. It is the strongest gradient-free editor we know of
that leaves the model untouched: on WikiBigEdit it recalls 99.9% of 10,000 sequential edits.

One edit is stored as (subject name tokens, a key, answer tokens). The key is the model's final
hidden state (after the last norm) at the last token of a one-hop question about the edited fact.
At every position:

  1. Trigger: the subject's name tokens occur, on word boundaries, within the last `window` tokens
     of the current document. No occurrence, no change to the model's output.
  2. Gate: the cosine between the hidden state here and the stored key is at least `tau`
     (optionally after subtracting `mu`, a fixed mean hidden state of question prompts).
     Of the triggered edits, the one with the highest cosine fires.
  3. Emission: the fired edit's answer tokens and [EOS] are forced one at a time, each raised to
     the row's maximum logit plus `margin`, for as long as the tokens generated so far match the
     answer. The weights are never changed.

An edit to the same (subject, relation) replaces the earlier one.

The original states that multi-hop and reverse questions are not answered from an edit. Run here on
the dense arm, the ripple rows measure that.

  # Choose the gate on 500 dev edits that share no fact with the evaluated edits
  python -m hemispheres.edit_layer select --run runs/dense-a --data data/world-a
  # Then evaluate with the chosen gate
  python -m hemispheres.evaluate --run runs/dense-a --data data/world-a --edits 100 --edit-tau 0.93
"""

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from . import checkpoint, provenance
from .data import WorldData
from .synth import render
from .synth.edits import Edit, apply_edits, edit_eval_set, sample_edits
from .synth.render import Tokenizer
from .synth.schema import EOS, PAD
from .synth.world import World, enumerate_paths

MARGIN, WINDOW = 1.5, 64  # the original's selected values, fixed in its dev grid
# The original's dev grid in its order (centred: 0.45-0.75; raw: 0.93, 0.97), then three raw values below
# 0.93, since a raw-cosine threshold does not transfer between models. Ties go to the first in this order.
GRID = ([{"tau": t, "center": True} for t in (0.45, 0.55, 0.65, 0.75)]
        + [{"tau": t, "center": False} for t in (0.93, 0.97, 0.8, 0.85, 0.9)])
# Dev protocol, as the original's: scored dev edits stored among unscored distractor edits, so that dev holds
# as many edits as the largest evaluated set (there 500 + 9,500 for a 10,000-edit stream; here 500 + 500 for
# k1000), all sharing no fact with the evaluated edits.
DEV_EDITS, DEV_DISTRACT, DEV_SEED, DEV_EXCLUDE = 500, 500, 1, 1000
# Side-effect bound: a gate is eligible only if it raises the loss on held-out text by at most the original's
# bound (+0.002 bits per byte on 300 validation documents, from 0.9026), as a share: 0.22%. Here the held-out
# text is 300 bios of entities no dev edit is about.
SIDE_DOCS, SIDE_BOUND = 300, 0.002 / 0.9026
SELECT_FILE = "edit_layer_select.json"


@dataclass
class Fact:
    key: tuple                 # (subject, relation)
    spans: list[tuple]         # subject name token ids
    ans: list[int]             # answer token ids, [EOS] included
    k: mx.array                # (D,) unit key


class EditLayer:
    def __init__(self, eos_id: int, tau: float, margin: float = MARGIN, window: int = WINDOW,
                 mu: mx.array | None = None, continuations: set[int] = frozenset()):
        """`continuations`: token ids that continue the previous word (`##` pieces); a subject never
        matches where one of them follows it."""
        self.eos, self.tau, self.margin, self.window = eos_id, tau, margin, window
        self.mu = None if mu is None else mx.array(mu).astype(mx.float32)
        self.continuations = set(continuations)
        self.facts: list[Fact | None] = []
        self.by_key: dict[tuple, int] = {}
        self.first: dict[int, list[tuple[tuple, int]]] = {}  # first span token -> [(span, fact index)]

    def _norm(self, h: mx.array) -> mx.array:
        h = mx.array(h).astype(mx.float32)
        if self.mu is not None:
            h = h - self.mu
        return h / mx.maximum(mx.linalg.norm(h, axis=-1, keepdims=True), 1e-6)

    def add(self, key: tuple, spans: list[tuple], ans: list[int], h_edit: mx.array) -> None:
        old = self.by_key.get(key)
        if old is not None:  # replace: drop the old fact from the span index
            for sp in self.facts[old].spans:
                self.first[sp[0]] = [(s, i) for s, i in self.first.get(sp[0], []) if i != old]
            self.facts[old] = None
        idx = len(self.facts)
        self.facts.append(Fact(key, [tuple(s) for s in spans], list(ans), self._norm(h_edit)))
        self.by_key[key] = idx
        for sp in self.facts[idx].spans:
            self.first.setdefault(sp[0], []).append((sp, idx))

    def __len__(self) -> int:
        return len(self.by_key)

    def occurrences(self, row: list[int]) -> list[tuple[int, int]]:
        """(end position, fact index) of every subject occurrence on word boundaries."""
        occ = []
        for s in range(len(row)):
            for sp, i in self.first.get(row[s], ()):
                e = s + len(sp)
                if tuple(row[s:e]) != sp or sp[0] in self.continuations:
                    continue
                if e < len(row) and row[e] in self.continuations:
                    continue
                occ.append((e - 1, i))
        return occ

    def candidates(self, row: list[int]) -> list[tuple[int, int]]:
        """(position, fact index) pairs whose trigger holds: the subject ends within the last
        `window` tokens, in the current document."""
        occ = self.occurrences(row) if self.first else []
        if not occ:
            return []
        last_eos, le = [], -1
        for t, x in enumerate(row):
            le = t if x == self.eos else le
            last_eos.append(le)
        out = []
        for p in range(len(row)):
            for i in {i for e, i in occ if p - self.window < e <= p and e > last_eos[p] and self.facts[i] is not None}:
                out.append((p, i))
        return out

    def gate(self, cands: list[tuple[int, int]], hidden: mx.array) -> list[tuple[int, int]]:
        """Fires (position, fact index): per position, the candidate with the highest cosine >= tau.
        `hidden` holds one hidden state per candidate, in order."""
        if not cands:
            return []
        h = self._norm(hidden)
        cos = (h * mx.stack([self.facts[i].k for _, i in cands])).sum(-1)
        best: dict[int, tuple[float, int]] = {}
        for (p, i), c in zip(cands, cos.tolist()):
            if c >= self.tau and (p not in best or c > best[p][0]):
                best[p] = (c, i)
        return sorted((p, ci[1]) for p, ci in best.items())

    def emit(self, row: list[int], fires: list[tuple[int, int]], q: int) -> int | None:
        """Token forced at position q (predicting q+1): continue the oldest answer still consistent with
        the tokens after its fire (an answer in progress beats a fresh fire), else start one fired at q."""
        fresh = None
        for p, i in sorted(fires):
            n, f = q - p, self.facts[i]
            if f is None or n < 0 or n >= len(f.ans):
                continue
            if n == 0:
                fresh = f.ans[0]
            elif row[p + 1:q + 1] == f.ans[:n]:
                return f.ans[n]
        return fresh

    def forced(self, rows: list[list[int]], hidden: mx.array) -> list[tuple[int, int, int]]:
        """(row, position, token) for every position whose next token the layer forces."""
        cands = [self.candidates(row) for row in rows]
        flat = [(b, p) for b, cs in enumerate(cands) for p, _ in cs]
        if not flat:
            return []
        h = hidden[mx.array([b for b, _ in flat]), mx.array([p for _, p in flat])]
        out, j = [], 0
        for b, (row, cs) in enumerate(zip(rows, cands)):
            fires = self.gate(cs, h[j:j + len(cs)])
            j += len(cs)
            if not fires:
                continue
            for q in range(fires[0][0], len(row)):
                t = self.emit(row, fires, q)
                if t is not None:
                    out.append((b, q, t))
        return out

    def apply(self, logits: mx.array, rows: list[list[int]], hidden: mx.array) -> mx.array:
        """Raise each forced token's logit to the row maximum plus `margin` (never lowering it)."""
        forced = self.forced(rows, hidden)
        if not forced:
            return logits
        b, q, t = (mx.array(x) for x in zip(*forced))
        new = mx.maximum(logits[b, q, t], logits[b, q].max(axis=-1) + self.margin)
        logits[b, q, t] = new.astype(logits.dtype)
        return logits


class EditedModel:
    """A dense model with an edit layer at its output: token ids (B, T) -> logits."""

    def __init__(self, model, layer: EditLayer):
        self.model, self.layer = model, layer

    def __call__(self, idx: mx.array) -> mx.array:
        h = self.model.hidden(idx)
        return self.layer.apply(self.model.head(h), idx.tolist(), h)


def last_hidden(model, tok: Tokenizer, prompts: list[list[str]], batch_size: int = 256) -> mx.array:
    """(N, D) final hidden states at each prompt's last token."""
    pad, out = tok.token_id(PAD), []
    for c in range(0, len(prompts), batch_size):
        enc = [tok.encode(p) for p in prompts[c:c + batch_size]]
        width = max(map(len, enc))
        h = model.hidden(mx.array([e + [pad] * (width - len(e)) for e in enc], dtype=mx.int32))
        h = h[mx.arange(len(enc)), mx.array([len(e) - 1 for e in enc])]
        out.append(h.astype(mx.float32))
    return mx.concatenate(out)


def key_prompt(world: World, e: Edit, seed: int = 0) -> list[str]:
    """A one-hop question about the edited fact, up to "A:". Its phrasing is drawn independently of
    the evaluation's (evaluate.prompt_tokens), so the key and the asked question can differ in wording."""
    rng = random.Random(f"edit-key:{e.subject}:{e.relation}:{seed}")
    ex = render.qa(world, e.subject, (e.relation,), rng, "direct")
    return ex.tokens[:ex.tokens.index("A:") + 1]


def question_mean(model, tok: Tokenizer, data: WorldData) -> mx.array:
    """`mu` for the centred gate, fixed as in the original: the mean final hidden state over the scored
    dev edits' key prompts."""
    edits = dev_edits(data)[:DEV_EDITS]
    world = apply_edits(data.base, edits)
    return last_hidden(model, tok, [key_prompt(world, e) for e in edits]).mean(axis=0)


def build(model, tok: Tokenizer, world: World, edits: list[Edit], tau: float, mu: mx.array | None = None,
          margin: float = MARGIN, window: int = WINDOW) -> EditLayer:
    """An edit layer holding `edits`, keyed on `model`. `world` is the world with the edits applied."""
    continuations = {tok.token_id(t) for t in tok.vocab if t.startswith("##")}
    layer = EditLayer(tok.token_id(EOS), tau, margin, window, mu, continuations)
    keys = last_hidden(model, tok, [key_prompt(world, e) for e in edits])
    for e, k in zip(edits, keys):
        layer.add((e.subject, e.relation), [tuple(tok.encode(list(world.surface(e.subject))))],
                  tok.encode([*world.surface(e.new), EOS]), k)
    return layer


def dev_edits(data: WorldData) -> list[Edit]:
    """The scored dev edits, then the distractors: sampled with `DEV_SEED`, sharing no fact with the
    world's k1000 edit set."""
    k = json.loads((data.path / "edits" / f"k{DEV_EXCLUDE}.json").read_text())
    taken = {(e["subject"], e["relation"]) for e in k["edits"]}
    return sample_edits(data.base, DEV_EDITS + DEV_DISTRACT, DEV_SEED, exclude=taken)


def bits_per_token(model, tok: Tokenizer, docs: list[list[str]], batch_size: int = 64) -> float:
    """Mean next-token loss in bits over `docs` (token lists), padding excluded."""
    import mlx.nn as nn

    pad, total, count = tok.token_id(PAD), 0.0, 0
    for c in range(0, len(docs), batch_size):
        enc = [tok.encode(d) for d in docs[c:c + batch_size]]
        width = max(map(len, enc))
        ids = mx.array([e + [pad] * (width - len(e)) for e in enc], dtype=mx.int32)
        logits = model(ids[:, :-1]).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, ids[:, 1:], reduction="none")
        mask = ids[:, 1:] != pad
        total += (ce * mask).sum().item()
        count += mask.sum().item()
    return total / count / math.log(2)


def side_docs(world: World, edits: list[Edit]) -> list[list[str]]:
    """`SIDE_DOCS` bios of entities that no edit is about (they still name edited entities)."""
    edited = {e.subject for e in edits}
    ids = sorted(e for e in world.entities if e not in edited)
    rng = random.Random(f"edit-side:{DEV_SEED}")
    return [render.bio(world, i, random.Random(f"edit-side:{i}")).tokens for i in rng.sample(ids, SIDE_DOCS)]


def select(run: str, data_dir: str, n: int = 500) -> dict:
    """Score every gate in `GRID` with all dev edits stored; among gates within the side-effect bound
    (all of them if none is), pick the best by the original's dev score: edit accuracy on the scored dev
    edits x (0.5 + 0.5 x share of locality outputs unchanged from the model without edits). The original
    averages update, rephrase and persona F1; these worlds have one phrasing set, scored by exact match."""
    from .evaluate import Question, score

    model, config = checkpoint.load_model(run)
    if config["arm"] != "dense":
        raise SystemExit("the edit layer baseline runs on the dense arm")
    data = WorldData(data_dir)
    tok = Tokenizer(data.vocab)
    edits = dev_edits(data)
    max_hops = json.loads((data.path / "stats.json").read_text())["config"]["max_hops"]
    ev = edit_eval_set(data.base, edits, enumerate_paths("person", max_hops), DEV_SEED)
    data.world = apply_edits(data.base, edits)
    scored = {(e.subject, e.relation) for e in edits[:DEV_EDITS]}
    rng = random.Random(f"edit-dev:{DEV_SEED}")
    questions = []
    for kind in ("direct", "ripple", "locality"):
        pool = [q for q in ev[kind] if kind != "direct" or (q["subject"], q["path"]) in scored]
        for q in rng.sample(pool, min(n, len(pool))):
            questions.append(Question(kind, q["subject"], tuple(q["path"].split("/")), q["answer"]))
    plain = {(r["set"], r["subject"], r["path"]): r["output"] for r in score(model, tok, data, questions, "direct")}
    docs = side_docs(data.world, edits)
    side_pre = bits_per_token(model, tok, docs)
    mu = question_mean(model, tok, data)
    rows = []
    for g in GRID:
        layer = build(model, tok, data.world, edits, g["tau"], mu if g["center"] else None)
        edited = EditedModel(model, layer)
        recs = score(edited, tok, data, questions, "direct")
        acc = {k: sum(r["correct"] for r in recs if r["set"] == k) / sum(r["set"] == k for r in recs)
               for k in ("direct", "ripple", "locality")}
        loc = [r for r in recs if r["set"] == "locality"]
        keep = sum(r["output"] == plain[(r["set"], r["subject"], r["path"])] for r in loc) / len(loc)
        side = bits_per_token(edited, tok, docs)
        row = {**g, **acc, "locality_unchanged": keep, "side_bits": side, "side_rise": side / side_pre - 1,
               "eligible": side / side_pre - 1 <= SIDE_BOUND, "dev_score": acc["direct"] * (0.5 + 0.5 * keep)}
        rows.append(row)
        print(f"tau {g['tau']:.2f} centred {g['center']!s:5}: direct {acc['direct']:.1%} ripple {acc['ripple']:.1%} "
              f"locality {acc['locality']:.1%} unchanged {keep:.1%} side {row['side_rise']:+.3%} -> {row['dev_score']:.4f}"
              f"{'' if row['eligible'] else ' (over the bound)'}")
    best = max([r for r in rows if r["eligible"]] or rows, key=lambda r: r["dev_score"])
    weights = Path(run) / "checkpoints" / "final" / "model.safetensors"
    out = {"args": {"run": run, "data": data_dir, "n": n},
           "dev": {"edits": DEV_EDITS, "distractors": DEV_DISTRACT, "seed": DEV_SEED, "excludes": f"k{DEV_EXCLUDE}",
                   "questions": {k: sum(q.set == k for q in questions) for k in ("direct", "ripple", "locality")}},
           "side_effect": {"docs": SIDE_DOCS, "bound": SIDE_BOUND, "bits_before": side_pre},
           "margin": MARGIN, "window": WINDOW, "grid": rows, "best": {"tau": best["tau"], "center": best["center"]},
           "provenance": {**provenance.record([data_dir]), "checkpoint_sha256": provenance.sha256(weights)}}
    (Path(run) / SELECT_FILE).write_text(json.dumps(out, indent=2) + "\n")
    print(f"best: tau {best['tau']} centred {best['center']} -> wrote {Path(run) / SELECT_FILE}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="choose the gate on dev edits")
    s.add_argument("--run", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--n", type=int, default=500, help="dev questions per set")
    args = p.parse_args()
    select(args.run, args.data, args.n)


if __name__ == "__main__":
    main()
