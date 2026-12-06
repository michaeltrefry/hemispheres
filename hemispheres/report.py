"""Build the step-1 comparison report from exported run records.

  # Regenerate results/step1/REPORT.md and results/step1/reproduce.sh from results/step1/runs/
  python -m hemispheres.report
  # Fail if they are stale, or if any eval summary disagrees with its per-question records
  python -m hemispheres.report --check
  # The same report from your own reproduction (run directories under runs/), to diff against ours
  python -m hemispheres.report --runs runs --out /tmp/my-step1

Every accuracy is recounted from per-question records (`evals/*.jsonl`) where they exist.
Cells marked † come from the summary logged during training (`metrics.jsonl`), which
has no per-question records. Intervals are 95% Wilson score intervals.

Standard library only: the claims can be checked without MLX or Apple hardware.
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from .synth.schema import ENTITY_TYPES, RELATIONS

RECORDS = Path("results/step1")
HELD_OUT = ("test_id", "test_1hop_ood")  # the sets the leakage evaluations use
# Flags that changed default after a run was trained, with the value the run used.
LEGACY_TRAIN_FLAGS = {"latent": {"supervise": "first"}}  # --supervise was added in d98359c; before it, "first"
DERIVED_CONFIG_KEYS = {"model", "model_type", "params", "vocab", "provenance", "bio_passes_estimate"}


@dataclass
class Cell:
    correct: int
    n: int
    source: str
    logged: bool = False  # from a logged summary, not per-question records

    @property
    def acc(self) -> float:
        return self.correct / self.n

    def wilson(self, z: float = 1.96) -> tuple[float, float]:
        p, n = self.acc, self.n
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        return max(0.0, centre - half), min(1.0, centre + half)


def pct(x: float) -> str:
    v = 100 * x
    return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"


class Run:
    def __init__(self, path: Path):
        self.path, self.name = path, path.name
        self.config = json.loads((path / "config.json").read_text())
        self.metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines() if line]
        prov = path / "provenance.json"
        self.provenance = json.loads(prov.read_text()) if prov.exists() else {}
        sel = path / "edit_layer_select.json"  # edit_layer.py select: the gate chosen on dev edits
        self.edit_select = json.loads(sel.read_text()) if sel.exists() else None
        self.evals = {}  # name -> (json, records or None)
        for f in sorted((path / "evals").glob("*.json")):
            jl = f.with_suffix(".jsonl")
            records = [json.loads(line) for line in jl.read_text().splitlines() if line] if jl.exists() else None
            self.evals[f.stem] = (json.loads(f.read_text()), records)

    @property
    def world(self) -> str:
        return Path(self.config["data"].split(",")[0]).name

    @property
    def last_step(self) -> int:
        return max(m["step"] for m in self.metrics)

    def cell(self, world: str, sets: tuple[str, ...], hops: int | None = None, edits: int = 0,
             store: str | None = None, step: int | None = None, edit_layer: bool = False) -> Cell | None:
        """Accuracy on `sets` (one hop count, or all) of `world` with `edits` applied, served by
        `store` (None: the world's own; "none": values hidden; a world name: that world's).
        `edit_layer`: only evaluations with the training-free edit layer (evaluate --edit-tau) at the gate
        chosen on dev edits (edit_layer.py select), else none."""
        if step is None:
            for name, (ev, records) in self.evals.items():
                a = ev["args"]
                if (records is None or Path(a["data"]).name != world or a.get("edits", 0) != edits
                        or (a.get("edit_tau") is not None) != edit_layer
                        or (edit_layer and not self.selected_gate(a))
                        or (Path(a["store"]).name if a.get("store") not in (None, "none") else a.get("store")) != store):
                    continue
                rs = [r for r in records if r["set"] in sets and (hops is None or r["hops"] == hops)]
                if rs:
                    return Cell(sum(r["correct"] for r in rs), len(rs), f"evals/{name}.jsonl")
        if edit_layer:
            return None
        if world != self.world or edits != self.config.get("edits", 0) or store is not None:
            return None
        logged = [m for m in self.metrics if "eval" in m and (step is None or m["step"] == step)]
        if not logged:
            return None
        m = logged[-1]
        key = f"{hops}hop" if hops else "all"
        parts = [m["eval"][s][key] for s in sets if key in m["eval"].get(s, {})]
        if not parts:
            return None
        return Cell(round(sum(p["acc"] * p["n"] for p in parts)), sum(p["n"] for p in parts),
                    f"metrics.jsonl, step {m['step']}", logged=True)

    def selected_gate(self, args: dict) -> bool:
        """Whether an edit-layer evaluation used the gate chosen on dev edits."""
        b = (self.edit_select or {}).get("best")
        return b is not None and (args["edit_tau"], bool(args.get("edit_center"))) == (b["tau"], b["center"])

    def metric_at(self, step: int, key: str):
        return next((m[key] for m in self.metrics if m["step"] == step and key in m), None)


def load_runs(runs_dir: Path) -> dict[str, Run]:
    return {p.name: Run(p) for p in sorted(runs_dir.iterdir()) if (p / "config.json").exists()}


# ---------------------------------------------------------------- tables

MAIN_COLUMNS = [
    ("lookup-a", "lookup"), ("dense-a", "dense"), ("dense-a-k100", "dense + FT on 100 edits"),
    ("dense-a", "dense + edit layer (no training)", {"edit_layer": True}),
    ("dense-a-to-b", "dense + trained on world B"), ("context-a", "context-a (QA only, world A)"),
    ("context-multi-bios", "context-multi (10k)"), ("context-multi-bios-20k", "**context-multi (20k)**"),
    ("context-multi-bios-20k-s1", "context-multi (20k, seed 1)"),
    ("latent-a", "latent-a"), ("latent-a-all", "latent-a-all"), ("latent-multi", "**latent-multi**"),
]
MAIN_ROWS = [
    ("World A, 1 hop, held-out people", dict(world="world-a", sets=("test_1hop_ood",), hops=1)),
    ("World A, 2 hop, held-out people", dict(world="world-a", sets=("test_ood",), hops=2)),
    ("World A, 3 hop, held-out people", dict(world="world-a", sets=("test_ood",), hops=3)),
    ("World A, 2 / 3 hop, people seen in multi-hop training", dict(world="world-a", sets=("test_id",))),
    ("100 edits: the edited fact", dict(world="world-a", sets=("direct",), edits=100)),
    ("100 edits: ripple (multi-hop through an edit)", dict(world="world-a", sets=("ripple",), edits=100)),
    ("100 edits: locality (untouched questions)", dict(world="world-a", sets=("locality",), edits=100)),
    ("100 edits: locality, 1 hop only", dict(world="world-a", sets=("locality",), hops=1, edits=100)),
    ("1,000 edits: the edited fact", dict(world="world-a", sets=("direct",), edits=1000)),
    ("1,000 edits: ripple", dict(world="world-a", sets=("ripple",), edits=1000)),
    ("1,000 edits: locality", dict(world="world-a", sets=("locality",), edits=1000)),
    ("Unseen world B, all hops", dict(world="world-b", sets=("all",))),
    ("Unseen world C, all hops", dict(world="world-c", sets=("all",))),
    ("World A, store values hidden (lower is better)", dict(world="world-a", sets=HELD_OUT, store="none")),
    ("World A, world C's store (lower is better)", dict(world="world-a", sets=HELD_OUT, store="world-c")),
]


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def show(c: Cell | None) -> str:
    return "—" if c is None else pct(c.acc) + ("†" if c.logged else "")


def main_table(runs: dict[str, Run]) -> tuple[list[str], list[tuple]]:
    cols = [(col[0], col[1], col[2] if len(col) > 2 else {}) for col in MAIN_COLUMNS if col[0] in runs]
    cols = [(r, label, opts) for r, label, opts in cols
            if not opts or any(runs[r].cell(**q, **opts) for _, q in MAIN_ROWS)]
    rows, cells = [], []
    for label, q in MAIN_ROWS:
        row = [label]
        for r, _, opts in cols:
            c = runs[r].cell(**q, **opts)
            row.append(show(c))
            if c is not None:
                cells.append((label, r + (" + edit layer" if opts.get("edit_layer") else ""), c))
        rows.append(row)
    return table([""] + [label for _, label, _ in cols], rows), cells


def edit_layer_notes(runs: dict[str, Run]) -> list[str]:
    """How the edit layer's gate was chosen, and how often it changed an untouched question's answer."""
    out = []
    for r in runs.values():
        sel = r.edit_select
        if sel is None:
            continue
        b, dev = sel["best"], sel["dev"]
        best = next(g for g in sel["grid"] if g["tau"] == b["tau"] and g["center"] == b["center"])
        eligible = [g for g in sel["grid"] if g["eligible"]]
        ties = sum(g["dev_score"] == best["dev_score"] for g in (eligible or sel["grid"]))
        line = (f"- `dense + edit layer` is `{r.name}` with the training-free edit layer of wtable-lm "
                f"([Kim-Ai-gpu/wtable-lm](https://github.com/Kim-Ai-gpu/wtable-lm), `edit_layer.py`): no weight changes. "
                f"Its gate (cosine >= {b['tau']}, {'centred' if b['center'] else 'raw'}; margin {sel['margin']}, "
                f"window {sel['window']}) was chosen from {len(sel['grid'])} settings by the original's protocol: "
                f"{dev['edits']} scored dev edits stored among {dev['distractors']} distractor edits, none sharing a fact "
                f"with the `{dev['excludes']}` set; {len(eligible)} settings within the side-effect bound (loss on "
                f"{sel['side_effect']['docs']} held-out bios up by at most {sel['side_effect']['bound']:.2%}); then the "
                f"original's dev score ({ties} tied; ties go to the first in grid order). On dev it scored "
                f"{pct(best['direct'])} on the edited facts and {pct(best['ripple'])} on ripple "
                f"(best ripple over all settings: {pct(max(g['ripple'] for g in sel['grid']))}).")
        keep, other = [], {}
        for name, (ev, recs) in r.evals.items():
            a = ev["args"]
            if a.get("edit_tau") is None or recs is None:
                continue
            if not r.selected_gate(a):  # other gates: a sensitivity check, not the column
                gate = f"{'centred' if a.get('edit_center') else 'raw'} {a['edit_tau']}"
                cells = [f"{s} {pct(sum(x['correct'] for x in recs if x['set'] == s) / n)}"
                         for s in ("direct", "ripple", "locality") if (n := sum(x["set"] == s for x in recs))]
                other.setdefault(gate, []).append(f"{a['edits']:,} edits: " + ", ".join(cells) + f" (`evals/{name}.jsonl`)")
                continue
            plain = next((pr for n, (pe, pr) in r.evals.items() if pr and pe["args"].get("edit_tau") is None
                          and pe["args"].get("edits") == a["edits"] and pe["args"]["data"] == a["data"]
                          and pe["args"].get("n") == a.get("n") and pe["args"].get("seed") == a.get("seed")), None)
            if plain is None:
                continue
            before = {(x["set"], x["subject"], x["path"]): x["output"] for x in plain}
            loc = [x for x in recs if x["set"] == "locality" and (x["set"], x["subject"], x["path"]) in before]
            if loc:
                same = sum(x["output"] == before[(x["set"], x["subject"], x["path"])] for x in loc)
                keep.append(f"{a['edits']:,} edits: {same}/{len(loc)} ({pct(same / len(loc))})")
        if keep:
            line += (" Locality outputs identical to `" + r.name + "` without the layer: " + "; ".join(keep) + ".")
        for gate, parts in other.items():
            line += f" With the gate at {gate} instead: " + "; ".join(parts) + "."
        out.append(line)
    return out


def answer_type(path: str) -> str:
    obj = RELATIONS[path.split("/")[-1]].object
    return obj if obj in ENTITY_TYPES or obj == "currency" else "value"


def answer_type_table(runs: dict[str, Run], world: str = "world-b") -> list[str]:
    names = [r for r in ("lookup-a", "latent-a", "latent-a-all", "latent-multi") if r in runs]
    groups = [("people", "person"), ("companies", "company"), ("universities", "university"), ("cities", "city"),
              ("countries", "country"), ("currencies", "currency"),
              ("single-token values (years, majors, industries)", "value")]
    rows = []
    for label, t in groups:
        row = [label]
        for r in names:
            recs = next((rs for ev, rs in runs[r].evals.values()
                         if rs and Path(ev["args"]["data"]).name == world and not ev["args"].get("store")), None)
            rs = [x for x in recs or [] if answer_type(x["path"]) == t]
            row.append(f"{pct(sum(x['correct'] for x in rs) / len(rs))} (n={len(rs)})" if rs else "—")
        rows.append(row)
    return table([f"{world} accuracy by answer type"] + names, rows)


def leakage_table(runs: dict[str, Run]) -> list[str]:
    def with_range(run: Run, store: str | None) -> str:
        pooled = run.cell("world-a", HELD_OUT, store=store)
        by_hop = [c for h in (1, 2, 3) if (c := run.cell("world-a", HELD_OUT, hops=h, store=store))]
        if pooled is None:
            return "—"
        lo, hi = min(c.acc for c in by_hop), max(c.acc for c in by_hop)
        return f"{show(pooled)} ({pct(lo)}–{pct(hi)} by hop)"
    rows = [[r] + [with_range(runs[r], s) for s in (None, "none", "world-c")]
            for r in ("lookup-a", "latent-a", "latent-a-all", "latent-multi") if r in runs]
    return table(["world-A test_id + test_1hop_ood", "own store", "values hidden", "world C's store"], rows)


def hop_supervision_table(runs: dict[str, Run]) -> list[str]:
    a, b = runs.get("latent-multi"), runs.get("latent-multi-nohop")
    if not a or not b:
        return []

    def ret(run: Run, step: int) -> str:
        v = run.metric_at(step, "retrieval_top1")
        return " / ".join(f"{100 * x:.3g}" for x in v) if v else "—"

    def num(run: Run, step: int, key: str) -> str:
        v = run.metric_at(step, key)
        return "—" if v is None else f"{v:.3g}"

    def evals(run: Run, step: int) -> str:
        cs = [run.cell("world-a", ("test_1hop_ood",), 1, step=step)] + \
             [run.cell("world-a", ("test_ood",), h, step=step) for h in (2, 3)]
        return " / ".join(show(c) for c in cs)

    rows = [[f"Retrieval top-1 % during training, hops 1 / 2 / 3, step {s}", ret(a, s), ret(b, s)] for s in (500, 3000)]
    rows += [[f"Training loss, step {s}", num(a, s, "loss"), num(b, s, "loss")] for s in (2000, 3000)]
    rows += [[f"Retrieval (InfoNCE) loss, step {s}", num(a, s, "hop_loss"), num(b, s, "hop_loss")] for s in (100, 3000)]
    rows.append(["World A held-out at step 2,000: 1 / 2 / 3 hop", evals(a, 2000), evals(b, 2000)])
    return table(["", f"latent-multi (hop weight {a.config['hop_weight']})",
                  f"latent-multi-nohop (hop weight {b.config['hop_weight']})"], rows)


# ---------------------------------------------------------------- capacity curve (HEM-F1)

CAPACITY_WORLDS = ("world-b", "world-b-30k", "world-b-100k")  # world B at 10,000, 30,000 and 100,000 people
PASS_MARK = 0.95  # a model passes a world at 95% one-hop held-out accuracy
MIN_QUESTIONS = 1000  # ... measured on at least this many questions
LATENT_KEY_BITS = 4  # E12: latent cores are judged with TurboQuant 4-bit stored keys; full precision is the reference
QUANT_NORM_BYTES = 8  # quantize.NORM_BYTES: a compressed key's two 32-bit norms (quantize.py imports MLX)
READ_NAME_TOKENS = 8  # store.MAX_NAME_LEN: tokens per retrieved name (store.py imports MLX, so it is copied here)


def world_info(worlds: dict) -> dict[str, dict]:
    """People and facts per world name, from worlds.json."""
    return {Path(k).name: {"people": w["build"]["persons"], "facts": w.get("facts")} for k, w in worlds.items()}


def final_eval(run: Run, world: str, sets: tuple[str, ...] = ("test_1hop_ood",),
               edits_ok: bool = False, key_bits: int | None = None) -> tuple[str, dict, list] | None:
    """The run's measurement of its final weights on `world`: the evaluation of the final checkpoint (the
    latest one for a run stopped early) with the most records in `sets`, preferring `hemispheres.evaluate`
    over the training loop's last-step evaluation, then question seed 0 (the sample every run is reported on)
    over a rerun of a training evaluation with the run's own seed. Evaluations with edits applied count only if `edits_ok`.
    `key_bits` picks evaluations with stored keys at that precision (evaluate --key-bits); None excludes them."""
    stopped = bool(run.metrics) and run.last_step < run.config["steps"]
    last = run.last_step if stopped else run.config["steps"]
    best = None
    for name, (ev, records) in run.evals.items():
        a = ev["args"]
        if (records is None or Path(a["data"]).name != world or (a.get("edits", 0) and not edits_ok)
                or a.get("store") not in (None, "") or a.get("key_bits") != key_bits
                or a.get("edit_tau") is not None):
            continue
        if "step" in a and a["step"] != last:
            continue
        if "step" not in a and a.get("checkpoint") != ("latest" if stopped else "final"):
            continue
        n = sum(r["set"] in sets for r in records)
        key = (n, "step" not in a, a.get("seed", 0) == 0)
        if n and (best is None or key > best[0]):
            best = (key, name, ev, records)
    return best and best[1:]


def one_hop(run: Run, world: str, key_bits: int | None = None) -> Cell | None:
    picked = final_eval(run, world, key_bits=key_bits)
    if not picked:
        return None
    name, _, records = picked
    rs = [r for r in records if r["set"] == "test_1hop_ood" and r["hops"] == 1]
    return Cell(sum(r["correct"] for r in rs), len(rs), f"evals/{name}.jsonl")


def converged(run: Run) -> bool | None:
    """Whether the last two one-hop evaluations logged during training agree within 1 point."""
    accs = [m["eval"]["test_1hop_ood"]["1hop"]["acc"] for m in run.metrics
            if "test_1hop_ood" in m.get("eval", {})]
    return None if len(accs) < 2 else abs(accs[-1] - accs[-2]) <= 0.01 + 1e-9  # tolerance for float rounding


def recipe(run: Run) -> str:
    """A run's config apart from seed and output directory: runs with equal recipes are seeds of one model."""
    return json.dumps({k: v for k, v in run.config.items() if k not in ("seed", "out", "provenance")},
                      sort_keys=True)


def dense_ladder(runs: dict[str, Run], world: str) -> dict[str, list[tuple[Run, Cell | None]]]:
    """Dense runs trained from scratch on `world` alone, by size, each with its one-hop cell (None for a seed
    without a final evaluation). A size is listed when at least one seed has a cell; its seeds must share one
    recipe."""
    out: dict[str, list] = {}
    for r in runs.values():
        if r.config["arm"] != "dense" or r.config.get("init") or r.config["data"].split(",") != [f"data/{world}"]:
            continue
        out.setdefault(r.config["size"], []).append((r, one_hop(r, world)))
    out = {s: sorted(e, key=lambda rc: rc[0].config.get("seed", 0)) for s, e in out.items() if any(c for _, c in e)}
    for size, entries in out.items():
        if len({recipe(r) for r, _ in entries}) > 1:
            raise SystemExit(f"{world}: dense size {size} has runs with different recipes "
                             f"({', '.join(r.name for r, _ in entries)}); they cannot be judged as seeds")
    return dict(sorted(out.items(), key=lambda kv: kv[1][0][0].config["params"]))


def passes(entries: list[tuple[Run, Cell | None]]) -> bool:
    """A size passes a world when every seed has a final evaluation scoring at least the pass mark on at least
    MIN_QUESTIONS questions and its last two training evaluations agree within 1 point (unknown convergence
    does not pass)."""
    return all(c is not None and c.acc >= PASS_MARK and c.n >= MIN_QUESTIONS and converged(r) is True
               for r, c in entries)


def latent_cores(runs: dict[str, Run], worlds: list[str]) -> list[list[Run]]:
    """Latent runs grouped into the seeds of one recipe (configs equal apart from seed and output directory),
    keeping the groups in which any seed has a one-hop evaluation on any of `worlds`, every seed included,
    each group in seed order, smallest model first."""
    groups: dict[str, list[Run]] = {}
    for r in runs.values():
        if r.config["arm"] == "latent":
            groups.setdefault(recipe(r), []).append(r)
    kept = [g for g in groups.values()
            if any(one_hop(r, w) or one_hop(r, w, LATENT_KEY_BITS) for r in g for w in worlds)]
    return sorted((sorted(g, key=lambda r: r.config.get("seed", 0)) for g in kept),
                  key=lambda g: g[0].config["params"])


def latent_passes(cells: list[Cell | None]) -> bool | None:
    """Whether a latent core passes a world (E12): every seed has a 4-bit evaluation scoring at least the pass
    mark on at least MIN_QUESTIONS questions. None when no seed has a 4-bit evaluation there (not judged)."""
    if not any(cells):
        return None
    return all(c is not None and c.acc >= PASS_MARK and c.n >= MIN_QUESTIONS for c in cells)


def capacity(runs: dict[str, Run], worlds: dict) -> tuple[list[str], list[tuple], dict]:
    """(markdown, cells for the every-cell table, chart data)."""
    info = world_info(worlds)
    present = [w for w in CAPACITY_WORLDS if w in info]
    ladders = {w: dense_ladder(runs, w) for w in present}
    latents = latent_cores(runs, present)
    if not any(ladders.values()) and not latents:
        return [], [], {}
    cells, chart = [], {"worlds": [], "dense": [], "latent": {}}

    sizes = sorted({s for lad in ladders.values() for s in lad},
                   key=lambda s: next(e for lad in ladders.values() if s in lad for e in lad[s])[0].config["params"])
    rows = []
    for s in sizes:
        row = [s]
        for w in present:
            entries = ladders[w].get(s, [])
            for r, c in entries:
                if c:
                    cells.append((f"capacity: {w} 1 hop", r.name, c))
            if not entries:
                row.append("—")
                continue
            marks = " / ".join((pct(c.acc) + {False: "*", None: "?"}.get(converged(r), "")
                                + (f" (n={c.n})" if c.n < MIN_QUESTIONS else "")) if c else "—"
                               for r, c in entries)
            row.append(f"{marks} {'pass' if passes(entries) else 'fail'}")
        params = next(e for lad in ladders.values() if s in lad for e in lad[s])[0].config["params"]
        rows.append(row[:1] + [f"{params / 1e6:.2f}M"] + row[1:])
    header = ["dense size", "params"] + [f"{w} ({info[w]['people']:,} people)" for w in present]

    summary = []
    for w in present:
        lad = ladders[w]
        passing = [s for s in lad if passes(lad[s])]
        smallest = passing[0] if passing else None
        below = [s for s in lad if lad[s][0][0].config["params"] < (lad[smallest][0][0].config["params"]
                                                                    if smallest else float("inf"))]
        failing = [s for s in below if not passes(lad[s])]
        params = lad[smallest][0][0].config["params"] if smallest else None
        if info[w]["facts"]:  # the chart's x axis; worlds exported before facts were recorded are left out
            chart["worlds"].append((w, info[w]["people"], info[w]["facts"]))
            if lad:  # a world with no dense runs is not a dense failure
                chart["dense"].append((info[w]["facts"], params, smallest is not None))
        lat, verdicts = [], []
        for group in latents:
            c4s, fulls = [one_hop(r, w, LATENT_KEY_BITS) for r in group], [one_hop(r, w) for r in group]
            for r, c4, full in zip(group, c4s, fulls):
                for label, c in ((f"capacity: {w} 1 hop, {LATENT_KEY_BITS}-bit keys", c4),
                                 (f"capacity: {w} 1 hop", full)):
                    if c:
                        cells.append((label, r.name, c))
            if not any(c4s) and not any(fulls):
                continue
            ok, name, prm = latent_passes(c4s), group[0].name, group[0].config["params"]
            show4 = " / ".join((pct(c.acc) + (f" (n={c.n})" if c.n < MIN_QUESTIONS else "")) if c else "—"
                               for c in c4s)
            lat.append(f"{name} ({prm / 1e6:.2f}M) {show4} ({' / '.join(pct(c.acc) if c else '—' for c in fulls)})"
                       + {True: " pass", False: " fail", None: ""}[ok])
            if ok is not None:
                verdicts.append((name, prm, ok))
                if info[w]["facts"]:
                    chart["latent"].setdefault(name, (prm, []))[1].append((info[w]["facts"], ok))
        lat_pass = next(((n, p) for n, p, ok in verdicts if ok), None)
        lat_fail = [n for n, p, ok in verdicts if not ok and (lat_pass is None or p < lat_pass[1])]
        summary.append([f"{w}", f"{info[w]['people']:,}", f"{info[w]['facts']:,}" if info[w]["facts"] else "—",
                        f"{smallest} ({params / 1e6:.2f}M)" if smallest else ("none on the ladder" if lad else "not run"),
                        failing[-1] if failing else "—",
                        f"{lat_pass[0]} ({lat_pass[1] / 1e6:.2f}M)" if lat_pass else ("none" if verdicts else "—"),
                        lat_fail[-1] if lat_fail else "—", "; ".join(lat) or "—"])
    md = ["Smallest model that holds each world's facts. Dense models store the facts in their weights: a dense "
          "size passes a world when every seed scores at least 95% one-hop accuracy on held-out people (at least "
          "1,000 questions) and has its last two training evaluations within 1 point. Latent cores read the facts "
          "from the world's store and are evaluated on the larger worlds with no further training: a latent core "
          f"passes when every seed scores at least 95% with its store keys compressed to {LATENT_KEY_BITS} bits "
          "(TurboQuant; full-precision keys in brackets). Seeds are separated by /. "
          "Sources: [every cell](#every-cell).", "",
          *table(["world", "people", "facts", "smallest passing dense size", "largest failing size below it",
                  f"smallest passing latent core ({LATENT_KEY_BITS}-bit keys)", "largest failing core below it",
                  f"latent cores: one-hop % with {LATENT_KEY_BITS}-bit keys (full precision)"], summary)]
    if rows:
        md += ["", "Dense ladder, one-hop held-out accuracy in % (seeds separated by /; * = not converged, "
               "? = convergence unknown, n = shown when under 1,000 questions):", "",
               *table(header, rows)]
    if not (any(prm for _, prm, _ in chart["dense"]) or chart["latent"]):
        chart = {}
    if chart:
        md += ["", "![Parameters needed versus facts known](capacity.svg)"]
    return md, cells, chart


def capacity_svg(chart: dict) -> str:
    """Log-log chart of parameters needed versus facts known. Standard library only."""
    pts = [(f, p) for f, p, ok in chart["dense"] if p] + [(f, p) for p, xs in chart["latent"].values() for f, _ in xs]
    facts = [f for f, _ in pts] or [1]
    params = [p for _, p in pts] + [p for _, p, _ in chart["dense"] if p] or [1]
    W, H, L, R, T, B = 720, 400, 80, 270, 30, 50
    fx = (math.log10(min(facts)) - 0.1, math.log10(max(facts)) + 0.1)
    fy = (min(5.0, math.log10(min(params)) - 0.3), max(8.0, math.log10(max(params)) + 0.3))  # 0.1M to 100M
    X = lambda f: L + (math.log10(f) - fx[0]) / (fx[1] - fx[0]) * (W - L - R)
    Y = lambda p: H - B - (math.log10(p) - fy[0]) / (fy[1] - fy[0]) * (H - T - B)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<line x1="{L}" y1="{H - B}" x2="{W - R}" y2="{H - B}" stroke="#444"/>',
         f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H - B}" stroke="#444"/>',
         f'<text x="{(L + W - R) / 2}" y="{H - 12}" text-anchor="middle">facts in the world (log scale)</text>',
         f'<text x="18" y="{(T + H - B) / 2}" text-anchor="middle" transform="rotate(-90 18 {(T + H - B) / 2})">'
         'parameters (log scale)</text>']
    ticks = [m * 10 ** e for e in range(math.floor(fy[0]), math.ceil(fy[1]) + 1) for m in (1, 3)]
    for t in [t for t in ticks if fy[0] <= math.log10(t) <= fy[1]]:
        o += [f'<line x1="{L - 4}" y1="{Y(t):.1f}" x2="{W - R}" y2="{Y(t):.1f}" stroke="#ddd"/>',
              f'<text x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{t / 1e6:g}M</text>']
    for w, people, f in chart["worlds"]:
        if f:
            o += [f'<line x1="{X(f):.1f}" y1="{H - B}" x2="{X(f):.1f}" y2="{H - B + 4}" stroke="#444"/>',
                  f'<text x="{X(f):.1f}" y="{H - B + 18}" text-anchor="middle">{f:,}</text>']
    dense = [(f, p) for f, p, ok in chart["dense"] if p]
    failing = [f for f, p, ok in chart["dense"] if not p]
    o += [f'<circle cx="{X(f):.1f}" cy="{T + 6}" r="5" fill="white" stroke="#c0392b" stroke-width="2"/>'
          for f in failing]
    if dense:
        o.append('<polyline fill="none" stroke="#c0392b" stroke-width="2" points="'
                 + " ".join(f"{X(f):.1f},{Y(p):.1f}" for f, p in dense) + '"/>')
        o += [f'<circle cx="{X(f):.1f}" cy="{Y(p):.1f}" r="5" fill="#c0392b"/>' for f, p in dense]
    colors = ["#2471a3", "#1e8449", "#7d3c98", "#b9770e", "#17a589", "#a04000", "#5d6d7e", "#d4ac0d"]
    legend = [("#c0392b", "dense: smallest passing size")] if dense else []
    if failing:
        legend.append(("#c0392b", "dense: no ladder size passes (top)"))
    for i, (name, (p, xs)) in enumerate(sorted(chart["latent"].items())):
        c = colors[i % len(colors)]
        xs = sorted(xs)
        o.append(f'<line x1="{X(xs[0][0]):.1f}" y1="{Y(p):.1f}" x2="{X(xs[-1][0]):.1f}" y2="{Y(p):.1f}" '
                 f'stroke="{c}" stroke-width="2" stroke-dasharray="6 4"/>')
        o += [f'<circle cx="{X(f):.1f}" cy="{Y(p):.1f}" r="5" fill="{c if ok else "white"}" stroke="{c}" '
              'stroke-width="2"/>' for f, ok in xs]
        legend.append((c, f"{name}, every seed (hollow = fails)"))
    for i, (c, text) in enumerate(legend):
        y = T + 10 + 18 * i
        o += [f'<rect x="{W - R + 10}" y="{y - 9}" width="12" height="12" fill="{c}"/>',
              f'<text x="{W - R + 28}" y="{y + 1}">{text}</text>']
    return "\n".join(o + ["</svg>", ""])


# ---------------------------------------------------------------- cost per answered question (E4)

def question_cost(config: dict, prompt_tokens: int, output_tokens: int, facts: int | None,
                  inserted_tokens: int = 0, key_bits: int | None = None) -> dict:
    """Compute and memory read for one question, generating one question at a time with a key-value cache:
    one forward pass over the prompt, then one per further token the model generates. Tokens a lookup-arm
    store inserts go through the model but need no pass of their own.

    compute: 2 x parameters per token processed, plus attention (4 x layers x width x context per token).
    For a latent model, store compute adds scoring every store key at every read layer and attending over the
    retrieved names (top_k names of READ_NAME_TOKENS tokens plus a null slot, 4 x width each), with their keys
    and values gathered from projection tables computed once. memory read: every parameter once per forward
    pass, plus every store key once per read layer per forward pass. Approximations: 2 x parameters also counts
    the key encoder and the read layers' key/value projections, which only run once per store or table; and
    key-value cache reads, the gathered name projections and encoding the store's keys are left out. A
    lookup-arm store's own cost is not modelled.
    """
    m, params = config["model"], config["params"]
    width = 2 if config.get("dtype") == "bfloat16" else 4
    tokens = prompt_tokens + output_tokens + inserted_tokens - 1  # all but the last generated token
    passes = output_tokens
    out = {"model_flops": 2 * params * tokens + 2 * m["n_layer"] * m["d_model"] * tokens * (tokens + 1),
           "weight_bytes": params * width * passes, "store_flops": 0, "store_bytes": 0}
    if config.get("model_type") == "latent":
        if facts is None:
            out["store_flops"] = out["store_bytes"] = None
        else:
            retrieved = m["top_k"] * READ_NAME_TOKENS + 1
            out["store_flops"] = (2 * m["n_reads"] * facts * m["key_dim"] * tokens
                                  + 4 * m["n_reads"] * m["d_model"] * retrieved * tokens)
            key_bytes = (m["key_dim"] * key_bits / 8 + QUANT_NORM_BYTES if key_bits and key_bits < 32
                         else m["key_dim"] * width)  # TurboQuant-compressed keys (evaluate --key-bits) or plain
            out["store_bytes"] = m["n_reads"] * facts * key_bytes * passes
    return out


def _cost_row(r: Run, w: str, name: str, ev: dict, recs: list[dict], facts: int | None) -> list[list[str]]:
    """The cost-table row for one evaluation, or none when it records no token counts."""
    if "prompt_tokens" not in recs[0]:
        return []
    bits = ev["args"].get("key_bits")
    one_hop_recs = [x for x in recs if x["set"] == "test_1hop_ood"]
    recs = one_hop_recs or recs
    costs = [question_cost(r.config, x["prompt_tokens"], x["output_tokens"], facts, x.get("inserted_tokens", 0), bits)
             for x in recs]
    mean = {k: (None if any(c[k] is None for c in costs) else sum(c[k] for c in costs) / len(costs))
            for k in costs[0]}
    fmt = lambda v, unit: "—" if v is None else f"{v / unit:,.1f}"
    label = "one-hop held-out" if one_hop_recs else (
        f"all, {ev['args']['edits']} edits" if ev["args"].get("edits") else "all evaluated")
    if bits is not None:
        label += ", stored keys" + (f" at {bits} bits" if bits < 32 else "")
    return [[r.name, w, label, str(len(recs)), f"{r.config['params'] / 1e6:.2f}M",
             f"{sum(x['prompt_tokens'] + x['output_tokens'] + x.get('inserted_tokens', 0) for x in recs) / len(recs):.1f}",
             fmt(mean["model_flops"], 1e6), fmt(mean["store_flops"], 1e6),
             fmt(mean["weight_bytes"], 1e6), fmt(mean["store_bytes"], 1e6), f"`evals/{name}.jsonl`"]]


def cost_table(runs: dict[str, Run], worlds: dict) -> list[str]:
    info, rows = world_info(worlds), []
    for r in runs.values():
        names = {Path(ev["args"]["data"]).name for ev, _ in r.evals.values()}
        for w in sorted(names, key=lambda w: (info.get(w, {}).get("facts") or 0, w)):
            picked = (final_eval(r, w, sets=("test_1hop_ood", "test_ood", "test_id", "all"))
                      or final_eval(r, w, sets=("direct", "ripple", "locality"), edits_ok=True))
            stored_keys = sorted(((n, ev, rs) for n, (ev, rs) in r.evals.items()
                                  if rs and Path(ev["args"]["data"]).name == w
                                  and ev["args"].get("key_bits") is not None and "step" not in ev["args"]
                                  and not ev["args"].get("edits") and ev["args"].get("store") in (None, "")),
                                 key=lambda e: -e[1]["args"]["key_bits"])
            for name, ev, recs in ([picked] if picked else []) + stored_keys:
                rows += _cost_row(r, w, name, ev, recs, info.get(w, {}).get("facts"))
    if not rows:
        return []
    return ["Per question asked, right or wrong, calculated from each model's shape and the store size: the mean "
            "over the one-hop held-out questions of each run's final evaluation on that world (or all its "
            "questions when it has none), as if generating one question at a time with a key-value cache. "
            "Compute counts 2 operations per parameter per token and attention; store compute counts scoring "
            "every store key at every read layer and attending over the retrieved names. Memory read counts "
            "every parameter and every store key once per forward pass. Left out: key-value cache reads, "
            "encoding the store's keys (once per store write) and the lookup arm's external store. Tokens per "
            "question include the prompt, the generated answer with [EOS], and any store-inserted tokens. "
            "Rows with stored keys at N bits score queries against keys compressed with TurboQuant: N bits per "
            "number plus two 32-bit norms per key (evaluate --key-bits). "
            "Only evaluations that record token counts appear.", "",
            *table(["run", "world", "questions", "n", "params", "tokens per question", "model MFLOP", "store MFLOP",
                    "weights MB read", "store MB read", "source"], rows)]


def runs_table(runs: dict[str, Run]) -> list[str]:
    rows = []
    for r in runs.values():
        c = r.config
        worlds = c["data"].split(",")
        flags = [f"mix {','.join(f'{k}={v:g}' for k, v in c['mix'])}"]
        if c.get("init"):
            flags.append(f"init {Path(c['init']).name}")
        if c.get("edits"):
            flags.append(f"edits {c['edits']}")
        if c.get("model_type") == "latent":
            flags.append(f"hop weight {c['hop_weight']:g}")
            flags.append(f"supervise {c.get('supervise', LEGACY_TRAIN_FLAGS['latent']['supervise'])}")
            if c.get("hop_until"):
                flags.append(f"hop until {c['hop_until']}")
        steps = f"{r.last_step:,} of {c['steps']:,}" if r.last_step < c["steps"] else f"{c['steps']:,}"
        code = r.provenance.get("code") or c.get("provenance", {}).get("code") or {}
        commit = (code.get("commit") or "")[:7]
        commit = f"{commit}{'*' if code.get('dirty') else ''}{' (inferred)' if 'note' in code else ''}" or "—"
        ckpt = r.provenance.get("checkpoints", {})
        final = ckpt.get("final") or ckpt.get("latest")
        rows.append([r.name, c["arm"], f"{c['params'] / 1e6:.1f}M",
                     worlds[0].split("/")[-1] + (f" + {len(worlds) - 1} pool" if len(worlds) > 1 else ""),
                     steps, str(c["seed"]), "; ".join(flags), commit,
                     f"`{final['sha256'][:12]}`" if final else "—"])
    return table(["run", "arm", "params", "worlds", "steps", "seed", "settings", "code", "final weights sha256"], rows)


def cell_table(cells: list[tuple]) -> list[str]:
    rows = []
    for label, r, c in cells:
        lo, hi = c.wilson()
        rows.append([label, r, f"{c.correct}/{c.n}", pct(c.acc) + ("†" if c.logged else ""),
                     f"{pct(lo)}–{pct(hi)}", f"`{c.source}`"])
    return table(["row", "run", "correct / n", "%", "95% CI", "source"], rows)


def integrity(runs: dict[str, Run]) -> tuple[int, list[str]]:
    """Recount every eval summary from its per-question records: (files checked, mismatches)."""
    checked, bad = 0, []
    for r in runs.values():
        for name, (ev, records) in r.evals.items():
            if records is None:
                bad.append(f"{r.name}/evals/{name}.json has no per-question records")
                continue
            checked += 1
            for s, groups in ev["summary"].items():
                for key, v in groups.items():
                    if key == "all":
                        rs = [x for x in records if x["set"] == s]
                    elif key.endswith("hop"):
                        rs = [x for x in records if x["set"] == s and x["hops"] == int(key[:-3])]
                    else:
                        continue  # ripple breakdowns by edit position
                    if len(rs) != v["n"] or abs(sum(x["correct"] for x in rs) / len(rs) - v["acc"]) > 1e-9:
                        bad.append(f"{r.name}/evals/{name}: {s} {key} summary {v['acc']:.4f} (n={v['n']}), "
                                   f"records {sum(x['correct'] for x in rs)}/{len(rs)}")
    return checked, bad


def reevaluations(runs: dict[str, Run]) -> tuple[list[str], int, list[str]]:
    """Evaluations logged during training, compared with later reruns of the same checkpoint on the
    same questions: (runs compared, cells that agree, disagreements)."""
    compared, agree, differ = [], 0, []
    for r in runs.values():
        c = r.config
        latest = c["steps"] if r.last_step >= c["steps"] else r.last_step // c["save_every"] * c["save_every"]
        tags = {"final": c["steps"] if r.last_step >= c["steps"] else None, "latest": latest}
        for name, (ev, _) in r.evals.items():
            a = ev["args"]
            if ("step" in a or Path(a["data"]).name != r.world or a.get("edits", 0) != c.get("edits", 0)
                    or a.get("store") is not None or a.get("key_bits") is not None or a.get("seed", 0) != c["seed"]):
                continue
            logged = next((m for m in r.metrics if "eval" in m and m["step"] == tags.get(a.get("checkpoint"))), None)
            if logged is None:
                continue
            for s, groups in logged["eval"].items():
                for key, v in groups.items():
                    rerun = ev["summary"].get(s, {}).get(key)
                    if rerun is None or rerun["n"] != v["n"]:
                        continue  # a different question sample
                    if r.name not in compared:
                        compared.append(r.name)
                    if abs(rerun["acc"] - v["acc"]) < 1e-9:
                        agree += 1
                    else:
                        differ.append(f"{r.name} {s} {key}: logged {pct(v['acc'])} at step {logged['step']}, "
                                      f"rerun {pct(rerun['acc'])} (`evals/{name}.json`, n={v['n']})")
    return compared, agree, differ


# ---------------------------------------------------------------- reproduction commands

def flag(k: str, v) -> str:
    return f"--{k.replace('_', '-')} {v}"


def build_command(path: str, build: dict) -> str:
    out_dir = str(Path(path).parent)
    parts = [flag(k, v) for k, v in build.items() if k not in ("out_dir",) and v not in ("", None)]
    if out_dir != "data":
        parts.append(flag("out_dir", out_dir))
    return "python -m hemispheres.synth.build " + " ".join(parts)


def train_command(run: Run) -> str:
    c = run.config
    args = {k: v for k, v in c.items() if k not in DERIVED_CONFIG_KEYS and v is not None and v is not False}
    args["mix"] = ",".join(f"{k}={v:g}" for k, v in c["mix"])
    for k, v in LEGACY_TRAIN_FLAGS.get(c.get("model_type", "gpt"), {}).items():
        args.setdefault(k, v)
    if c.get("model_type") != "latent":
        for k in ("n_reads", "top_k", "hop_weight", "hop_until", "max_supervision", "supervise"):
            args.pop(k, None)
    args["out"] = f"runs/{run.name}"
    if args.get("init"):
        args["init"] = f"runs/{Path(args['init']).name}"
    return "python -m hemispheres.train " + " ".join(flag(k, f'"{v}"' if "," in str(v) else v) for k, v in args.items())


def eval_command(run: Run, args: dict) -> str | None:
    if "step" in args:  # written by the training loop
        return None
    parts = [flag("run", f"runs/{run.name}")]
    for k in ("checkpoint", "data", "edits", "sets", "n", "seed", "store", "key_bits", "edit_tau", "name"):
        v = args.get(k)
        if v not in (None, 0, "") or k == "seed":
            parts.append(flag(k, v))
    if args.get("edit_center"):
        parts.append("--edit-center")
    return "python -m hemispheres.evaluate " + " ".join(parts)


def reproduce_script(runs: dict[str, Run], worlds: dict, weights: dict | None = None) -> str:
    lines = ["#!/bin/sh",
             "# Rebuild every world, retrain every run and rerun every evaluation behind REPORT.md.",
             "# Generated by `python -m hemispheres.report`; do not edit.",
             "# Runs one GPU job at a time. The small models take ~40-100 min each on an M5 Max.",
             "set -e", 'PYTHON="${PYTHON:-.venv/bin/python}"', "",
             "# 1. Worlds. Deterministic: verify-data checks them byte-for-byte against the ones we used."]
    lines += [build_command(p, w["build"]) for p, w in worlds.items()]
    lines += ["python -m hemispheres.records verify-data " + " ".join(worlds), "", "# 2. Training"]
    if weights:
        lines += ["# To evaluate our weights instead of retraining, skip this step and fetch them (sha256-checked):",
                  "#   python -m hemispheres.records fetch " + " ".join(weights["runs"])]
    ordered = sorted(runs.values(), key=lambda r: (bool(r.config.get("init")), r.name))
    for r in ordered:
        if r.last_step < r.config["steps"]:
            lines.append(f"# {r.name} was stopped by hand at step {r.last_step:,} of {r.config['steps']:,}")
        lines.append(train_command(r))
    lines += ["", "# 3. Evaluations"]
    for r in ordered:
        if r.edit_select:  # chooses the edit layer's gate (--edit-tau below) on dev edits
            a = r.edit_select["args"]
            lines.append(f"python -m hemispheres.edit_layer select --run runs/{r.name} --data {a['data']} --n {a['n']}")
        lines += [cmd for ev, _ in r.evals.values() if (cmd := eval_command(r, ev["args"]))]
    lines += ["", "# 4. Your report, to diff against results/step1/REPORT.md",
              "python -m hemispheres.report --runs runs --out repro-step1",
              "diff results/step1/REPORT.md repro-step1/REPORT.md || true", ""]
    return "\n".join('"$PYTHON"' + l[len("python"):] if l.startswith("python -m") else l for l in lines)


# ---------------------------------------------------------------- report

def reevaluation_lines(runs: dict[str, Run]) -> list[str]:
    compared, agree, differ = reevaluations(runs)
    if not compared:
        return ["- No evaluation logged during training has been rerun yet."]
    head = (f"- Evaluations logged during training, rerun from the saved checkpoint on the same questions "
            f"({', '.join(compared)}): {agree} of {agree + len(differ)} cells identical")
    return [head + ("." if not differ else ". These differ:"), *[f"  - {d}" for d in differ]]


def report(runs: dict[str, Run], worlds: dict, runs_dir: Path, weights: dict | None = None) -> str:
    main, cells = main_table(runs)
    checked, bad = integrity(runs)
    logged = sorted({(label, r) for label, r, c in cells if c.logged})
    out = [
        "# Step 1 comparison report",
        "",
        f"*Generated by `python -m hemispheres.report` from the records in `{runs_dir}/`. Do not edit by hand.*",
        "",
        "Exact-match accuracy in %: the whole generated answer must match. Each cell's question count, "
        "95% interval and source file are in [every cell](#every-cell). "
        "† = from the summary logged during training (`metrics.jsonl`), which has no per-question records. "
        "— = not run. Setup, interpretation and caveats: [`research/results-step1.md`](../../research/results-step1.md).",
        "",
        "## Main comparison",
        "",
        *main,
        "",
        "- `dense + FT on 100 edits` is `dense-a` fine-tuned for 200 steps on the 100 edited facts; "
        "`dense + trained on world B` is `dense-a` trained for 2,000 more steps on world B's bios.",
        *edit_layer_notes(runs),
        "- The latent variants change one thing at a time: `latent-a-all` supervises retrieval at every name "
        "token, `latent-multi` also trains across 16 worlds.",
        "- `context-a` is the in-context oracle arm trained on world-A questions only (no bios): it never learns "
        "to copy from its prompt. The `context-multi` runs use the other arms' mix (bios + QA) across the same 16 "
        "worlds as `latent-multi`; the `20k` runs train for twice the others' step budget, which the arm needs "
        "because its copy circuit forms late.",
        "",
        "## World-swap errors by answer type",
        "",
        *answer_type_table(runs),
        "",
        "## Leakage: accuracy without the right store",
        "",
        "Pooled over world-A `test_id` and `test_1hop_ood` (lower is better for the last two columns); "
        "in brackets, the range over hop counts.",
        "",
        *leakage_table(runs),
    ]
    cap, cap_cells, _ = capacity(runs, worlds)
    if cap:
        out += ["", "## Capacity: parameters needed versus facts known", "", *cap]
        cells = cells + cap_cells
    cost = cost_table(runs, worlds)
    if cost:
        out += ["", "## Cost per answered question", "", *cost]
    hop = hop_supervision_table(runs)
    if hop:
        out += ["", "## Hop supervision", "",
                "From `metrics.jsonl`: retrieval accuracy on training batches, logged every 100 steps. "
                "Chance is 1 in 62.6k.", "", *hop]
    out += [
        "", "## Runs", "",
        "Every flag, seed and model shape is in `runs/<run>/config.json`; checkpoint hashes and the "
        "fingerprint of every world read are in `runs/<run>/provenance.json`. \"(inferred)\" code versions "
        "were not recorded at training time: they are the last commit before the run started, and the working "
        "tree may have had uncommitted changes. `*` = uncommitted changes.",
        "",
        *runs_table(runs),
        "", "## Integrity", "",
        f"- {checked} evaluation files: every summary recounted from its per-question records "
        + ("matches." if not bad else f"has {len(bad)} problem(s):"),
        *[f"  - {b}" for b in bad],
        *reevaluation_lines(runs),
        f"- {len(logged)} cells come from logged summaries only (†)" + (
            ": rerun those evaluations with `python -m hemispheres.evaluate` to get per-question records."
            if logged else "."),
        "- Worlds: `worlds.json` holds each world's build config and file hashes. "
        "`python -m hemispheres.records verify-data data/<world>` checks a rebuilt world against them.",
        "", "## Reproducing", "",
        "`reproduce.sh` has every command, generated from the records: world builds, training runs (with every "
        "recorded flag) and evaluations. Retraining at a different code version or MLX build may not be "
        "bit-identical. Compare at the level of this report.",
        *(["", f"The weights are on the Hugging Face Hub at [{weights['repo']}](https://huggingface.co/{weights['repo']}), "
               f"commit `{weights['revision'][:7]}`. `python -m hemispheres.records fetch <run>` downloads a run into "
               "`runs/<run>/` and checks every file against the sha256 above, so the evaluations can be rerun "
               "without retraining."] if weights else []),
        "", "## Every cell", "",
        *cell_table(cells), "",
    ]
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default=str(RECORDS / "runs"), help="directory of run record directories")
    p.add_argument("--worlds", default=str(RECORDS / "worlds.json"))
    p.add_argument("--out", default=str(RECORDS), help="where REPORT.md and reproduce.sh go")
    p.add_argument("--check", action="store_true", help="fail if the outputs are stale or the records inconsistent")
    args = p.parse_args()

    runs = load_runs(Path(args.runs))
    worlds = json.loads(Path(args.worlds).read_text()) if Path(args.worlds).exists() else {}
    weights_path = Path(args.worlds).parent / "weights.json"
    weights = json.loads(weights_path.read_text()) if weights_path.exists() else None
    outputs = {"REPORT.md": report(runs, worlds, Path(args.runs), weights),
               "reproduce.sh": reproduce_script(runs, worlds, weights)}
    chart = capacity(runs, worlds)[2]
    if chart:
        outputs["capacity.svg"] = capacity_svg(chart)
    out = Path(args.out)
    if args.check:
        _, bad = integrity(runs)
        stale = [n for n, text in outputs.items() if not (out / n).exists() or (out / n).read_text() != text]
        for b in bad:
            print(f"inconsistent: {b}")
        for n in stale:
            print(f"stale: {out / n} (regenerate with python -m hemispheres.report)")
        sys.exit(1 if bad or stale else 0)
    out.mkdir(parents=True, exist_ok=True)
    for n, text in outputs.items():
        (out / n).write_text(text)
    (out / "reproduce.sh").chmod(0o755)
    print(f"wrote {out / 'REPORT.md'} and {out / 'reproduce.sh'}")


if __name__ == "__main__":
    main()
