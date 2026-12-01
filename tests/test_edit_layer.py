import json

import mlx.core as mx
import pytest

from hemispheres.data import WorldData
from hemispheres.edit_layer import EditedModel, EditLayer, build
from hemispheres.evaluate import edit_questions, prompt_tokens, score
from hemispheres.model import GPT, config_for
from hemispheres.synth import Tokenizer, WorldSizes, edit_eval_set, enumerate_paths, generate_world, sample_edits
from hemispheres.synth.build import make_splits
from hemispheres.synth.schema import vocabulary

EOS, CONT = 0, 9  # token 9 continues the previous word, like a `##` piece
D = 4


def unit(i: int) -> mx.array:
    return mx.array([1.0 if j == i else 0.0 for j in range(D)])


def layer(tau: float = 0.9) -> EditLayer:
    ly = EditLayer(EOS, tau, window=4, continuations={CONT})
    ly.add(("s", "r"), [(5, 6)], [7, 8, EOS], unit(0))
    return ly


def test_trigger_needs_the_whole_subject_on_word_boundaries():
    ly = layer()
    assert ly.occurrences([1, 5, 6, 2]) == [(2, 0)]
    assert ly.occurrences([1, 5, 2, 6]) == []        # split subject
    assert ly.occurrences([1, 5, 6, CONT, 2]) == []  # subject continues into a longer word


def test_trigger_holds_within_the_window_and_the_document():
    ly = layer()
    assert [p for p, _ in ly.candidates([5, 6, 1, 1, 1, 1, 1])] == [1, 2, 3, 4]  # ends at 1; window 4
    assert [p for p, _ in ly.candidates([5, 6, EOS, 1])] == [1]  # a new document starts after [EOS]


def test_gate_fires_the_best_candidate_at_or_above_tau():
    ly = layer(tau=0.9)
    ly.add(("s", "q"), [(5, 6)], [3, EOS], unit(1))
    cands = [(2, 0), (2, 1), (3, 0)]
    h = mx.stack([unit(0) + 0.1 * unit(1), unit(1), unit(2)])  # cos 0.995 / 1.0 at position 2, 0 at 3
    assert ly.gate(cands, h) == [(2, 1)]
    assert layer(tau=1.01).gate([(2, 0)], unit(0)[None]) == []


def test_emission_continues_only_while_the_answer_matches():
    ly = layer()
    fires = [(2, 0)]
    assert ly.emit([1, 5, 6], fires, 2) == 7
    assert ly.emit([1, 5, 6, 7], fires, 3) == 8
    assert ly.emit([1, 5, 6, 7, 8], fires, 4) == EOS
    assert ly.emit([1, 5, 6, 4], fires, 3) is None  # the model wrote something else
    assert ly.emit([1, 5, 6, 7, 8, EOS], fires, 5) is None  # answer complete


def test_an_edit_to_the_same_fact_replaces_the_old_one():
    ly = layer()
    ly.add(("s", "r"), [(5, 6)], [4, EOS], unit(0))
    assert len(ly) == 1
    assert ly.occurrences([5, 6]) == [(1, 1)]
    assert ly.emit([5, 6], [(1, 1)], 1) == 4


def test_forcing_raises_the_answer_above_the_row_maximum():
    ly = layer(tau=0.5)
    logits = mx.zeros((1, 3, 10))
    logits[0, 2, 1] = 5.0
    hidden = mx.broadcast_to(unit(0), (1, 3, D))
    out = ly.apply(logits, [[1, 5, 6]], hidden)
    assert out[0, 2, 7].item() == pytest.approx(6.5)
    assert out[0, :2].tolist() == logits[0, :2].tolist()  # no change before the trigger


@pytest.fixture(scope="module")
def world_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("world")
    w = generate_world("t", 0, sizes=WorldSizes(persons=300, companies=30, universities=6, cities=15, countries=4))
    splits = make_splits(w)
    (d / "world.json").write_text(json.dumps(w.to_json()))
    (d / "vocab.json").write_text(json.dumps(vocabulary()))
    (d / "splits.json").write_text(json.dumps({s: [list(q) for q in qs] for s, qs in splits.items()}))
    (d / "edits").mkdir()
    edits = sample_edits(w, 20)
    (d / "edits" / "k20.json").write_text(json.dumps(edit_eval_set(w, edits, enumerate_paths(), n_locality=50)))
    return d


def test_open_gate_answers_every_edit_and_leaves_other_questions_alone(world_dir):
    """With the gate always open, an untrained model answers each edited fact from the layer, and
    questions that name no edited subject come out exactly as without the layer."""
    data = WorldData(world_dir, 20)
    tok = Tokenizer(data.vocab)
    model = GPT(config_for("tiny", vocab_size=len(tok)))
    mx.eval(model.parameters())
    ly = build(model, tok, data.world, data.edits, tau=-1.0)
    edited = EditedModel(model, ly)

    direct = edit_questions(data, "direct", 20)
    assert all(r["correct"] for r in score(edited, tok, data, direct, "direct"))

    far = [q for q in edit_questions(data, "locality", 50)
           if not ly.occurrences(tok.encode(prompt_tokens(data, q, "direct")))]
    assert far
    assert ([r["output"] for r in score(edited, tok, data, far, "direct")]
            == [r["output"] for r in score(model, tok, data, far, "direct")])
