"""Anchored looping in serving: serve config / CLI, per-request opt-out, batching, usage and capabilities.

The engine tests use a fake row runner (no model); the server tests run a real GLiClassServer on CPU with the
cached knowledgator/gliclass-small-v1.0-init checkpoint (skipped when it is not cached).
"""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gliclass.serve.api import ProcessEngine, SystemOneEngine
from gliclass.serve.config import GLiClassServeConfig
from gliclass.serve.server import GLiClassServer
from gliclass.serve.api.errors import APIError
from gliclass.serve.api.capabilities import Capabilities

MODEL = "test/gliclass"
TEXT = "I was charged twice, please send a refund."
TASKS = {"topic": {"type": "classify", "labels": ["refund", "shipping"]}}


# -- serve config and CLI --------------------------------------------------------------


def test_serve_config_sets_only_the_given_loop_settings():
    assert GLiClassServeConfig(model="m").loop_overrides() == {}
    config = GLiClassServeConfig(model="m", loop_layers=[18, -1], loop_steps=4, loop_pin_routing=False)
    assert config.loop_overrides() == {"layers": [18, -1], "steps": 4, "pin_routing": False}


@pytest.mark.parametrize(
    "bad", [{"loop_steps": 0}, {"loop_beta": 2.0}, {"loop_layers": "18"}, {"loop_pin_routing": "yes"}]
)
def test_serve_config_rejects_bad_loop_settings(bad):
    with pytest.raises(ValueError):
        GLiClassServeConfig(model="m", **bad)


def test_cli_loop_flags_reach_the_serve_config(monkeypatch):
    import sys
    import types
    import importlib.util

    if importlib.util.find_spec("ray") is None:  # the CLI module imports ray at the top; parsing does not use it
        ray = types.ModuleType("ray")
        ray.serve = types.ModuleType("ray.serve")
        monkeypatch.setitem(sys.modules, "ray", ray)
        monkeypatch.setitem(sys.modules, "ray.serve", ray.serve)
        monkeypatch.delitem(sys.modules, "gliclass.serve.__main__", raising=False)
    from gliclass.serve.__main__ import build_parser, config_from_args

    args = build_parser().parse_args(
        [
            "--model",
            "m",
            "--loop-layers",
            "18,19,-1",
            "--loop-steps",
            "4",
            "--loop-beta",
            "0.3",
            "--no-loop-pin-routing",
        ]
    )
    config = config_from_args(args)
    assert config.loop_overrides() == {"layers": [18, 19, -1], "steps": 4, "beta": 0.3, "pin_routing": False}
    assert config_from_args(build_parser().parse_args(["--model", "m"])).loop_overrides() == {}


def test_yaml_loop_settings(tmp_path):
    path = tmp_path / "serve.yaml"
    path.write_text("model: m\nloop_layers: [2, 3]\nloop_steps: 3\n")
    assert GLiClassServeConfig.from_yaml(path).loop_overrides() == {"layers": [2, 3], "steps": 3}


# -- process / System One APIs ---------------------------------------------------------


class FakeModel:
    def __init__(self):
        self.rows = []

    def run_rows(self, rows):
        self.rows.extend(dict(row) for row in rows)
        return [[{"label": label, "score": 0.8, "logit": math.log(4.0)} for label in row["labels"]] for row in rows]


def make_engine(loop_enabled=True):
    capabilities = Capabilities(model=MODEL, default_thresholds={"classify": 0.5}, loop_enabled=loop_enabled)
    return ProcessEngine(capabilities, max_tokens=512)


def test_process_rows_carry_the_requests_loop_choice_and_usage_reports_it():
    engine = make_engine()
    for options, loop in [({}, True), ({"loop": None}, True), ({"loop": True}, True), ({"loop": False}, False)]:
        model = FakeModel()
        body = {"model": MODEL, "input": TEXT, "tasks": TASKS, "options": {"include_usage": True, **options}}
        response = engine.process(body, model.run_rows)
        assert [row["loop"] for row in model.rows] == [loop]
        assert response["usage"]["loop"] is loop

    model = FakeModel()
    body = {"model": MODEL, "input": TEXT, "tasks": TASKS, "options": {"include_usage": True}}
    assert make_engine(loop_enabled=False).process(body, model.run_rows)["usage"]["loop"] is False


def test_rows_that_differ_only_in_looping_are_not_merged():
    engine = make_engine()
    model = FakeModel()
    bodies = [
        {"model": MODEL, "input": TEXT, "tasks": TASKS},
        {"model": MODEL, "input": TEXT, "tasks": TASKS, "options": {"loop": False}},
        {"model": MODEL, "input": TEXT, "tasks": TASKS},
    ]
    engine.process_many(bodies, model.run_rows)
    assert [row["loop"] for row in model.rows] == [True, False]


def test_loop_option_must_be_a_boolean():
    with pytest.raises(APIError, match="loop"):
        make_engine().process(
            {"model": MODEL, "input": TEXT, "tasks": TASKS, "options": {"loop": 1}}, FakeModel().run_rows
        )


def test_capabilities_report_the_deployments_looping():
    assert make_engine().capabilities.to_dict()["extensions"]["loop"] is True
    assert make_engine(loop_enabled=False).capabilities.to_dict()["extensions"]["loop"] is False


def test_systemone_loop_option():
    engine = SystemOneEngine(make_engine())
    question = {"billing": {"type": "noul", "instructions": "refund is requested"}}
    for options, loop in [(None, True), ({"loop": False}, False), ({"loop": True}, True)]:
        model = FakeModel()
        body = {"model": MODEL, "state": TEXT, "questions": question}
        if options is not None:
            body["options"] = options
        response = engine.process(body, model.run_rows)
        assert [row["loop"] for row in model.rows] == [loop]
        assert response["usage"]["loop"] is loop
    with pytest.raises(Exception, match="loop"):
        engine.process(
            {"model": MODEL, "state": TEXT, "questions": question, "options": {"loop": "no"}}, FakeModel().run_rows
        )


# -- server batching (stub server, no model) -------------------------------------------


class LoopRecorder:
    """Stands in for GLiClassModel.looping: records whether the pipeline ran with looping turned off."""

    def __init__(self):
        self.disabled = False

    def looping(self, steps=None):
        recorder = self

        class Context:
            def __enter__(self):
                assert steps == 1
                recorder.disabled = True

            def __exit__(self, *exc):
                recorder.disabled = False

        return Context()


def _server(mixes_adapters=True):
    server = GLiClassServer.__new__(GLiClassServer)
    server.config = Mock(enable_polylora=False, polylora_base_adapter_id="__base__")
    server._polylora_model = None
    server._polylora_mixes_adapters = mixes_adapters
    server.ensure_adapter_loaded = lambda adapter_id: adapter_id
    server.model = LoopRecorder()
    calls = []

    def pipeline(texts, labels, threshold, batch_size, classification_type, examples, prompt, adapter_ids):
        looped = not server.model.disabled
        calls.append((texts, labels, threshold, adapter_ids, looped))
        return [f"{text}:{'loop' if looped else 'plain'}" for text in texts]

    server.pipeline = Mock(side_effect=pipeline, pipe=SimpleNamespace(_examples_are_per_text=lambda examples: False))
    return server, calls


def test_mixed_batch_runs_opted_out_rows_without_looping_in_order():
    server, calls = _server()
    results = server._run_batch_internal(
        ["a", "b", "c", "d"],
        [["x"], ["y"], ["z"], ["w"]],
        threshold=[0.1, 0.2, 0.3, 0.4],
        loop=[True, False, None, False],
    )
    assert results == ["a:loop", "b:plain", "c:loop", "d:plain"]
    assert calls == [
        (["a", "c"], [["x"], ["z"]], [0.1, 0.3], None, True),
        (["b", "d"], [["y"], ["w"]], [0.2, 0.4], None, False),
    ]


def test_uniform_batches_run_in_one_pass():
    server, calls = _server()
    assert server._run_batch_internal(["a", "b"], ["x"], loop=False) == ["a:plain", "b:plain"]
    assert server._run_batch_internal(["a", "b"], ["x"]) == ["a:loop", "b:loop"]
    assert [call[-1] for call in calls] == [False, True]


def test_loop_and_adapter_groups_combine():
    server, calls = _server(mixes_adapters=False)
    results = server._run_batch_internal(["a", "b", "c"], ["x"], adapter_ids=["p", "p", "q"], loop=[False, True, False])
    assert results == ["a:plain", "b:loop", "c:plain"]
    assert [(call[0], call[3], call[4]) for call in calls] == [
        (["a"], ["p"], False),
        (["b"], ["p"], True),
        (["c"], ["q"], False),
    ]


def test_loop_flags_must_match_the_texts():
    server, _ = _server()
    with pytest.raises(ValueError, match="loop flags"):
        server._run_batch_internal(["a", "b"], ["x"], loop=[True])


# -- real server on CPU ----------------------------------------------------------------

CHECKPOINT = "knowledgator/gliclass-small-v1.0-init"


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(CHECKPOINT, local_files_only=True)
    except Exception as exc:
        pytest.skip(f"{CHECKPOINT} is not cached: {exc}")


def _real_server(path, **loop):
    config = GLiClassServeConfig(
        model=path,
        device="cpu",
        dtype="float32",
        max_batch_size=8,
        precompiled_batch_sizes=[8],
        tokenizer_threads=0,
        **loop,
    )
    return GLiClassServer(config)


def _scores(response):
    return response["results"]["topic"]["scores"]


def test_real_server_loops_from_the_serve_config_and_requests_can_opt_out(checkpoint):
    plain = _real_server(checkpoint)
    looped = _real_server(checkpoint, loop_layers=[2, 3, 4], loop_steps=4)
    assert not plain.loop_enabled and plain.health()["loop"] is None
    assert looped.loop_enabled
    assert looped.health()["loop"] == {
        "loop_layers": [2, 3, 4],
        "loop_steps": 4,
        "loop_beta": 0.5,
        "loop_pin_routing": True,
    }
    assert looped.capabilities()["extensions"]["loop"] is True

    tasks = {"topic": {"type": "classify", "multi_label": True, "labels": ["refund", "shipping", "sports"]}}
    body = {"model": checkpoint, "input": TEXT, "tasks": tasks, "options": {"include_usage": True}}
    reference = _scores(plain.process(body))
    with_loop = looped.process(body)
    without_loop = looped.process({**body, "options": {"include_usage": True, "loop": False}})
    assert with_loop["usage"]["loop"] is True and without_loop["usage"]["loop"] is False
    assert _scores(without_loop) == pytest.approx(reference, abs=1e-6)
    assert max(abs(with_loop_score - reference[label]) for label, with_loop_score in _scores(with_loop).items()) > 1e-4

    # one mixed batch gives what the separate requests give
    batch = looped.process_batch(
        {
            "model": checkpoint,
            "items": [
                {"input": TEXT, "tasks": tasks},
                {"input": TEXT, "tasks": tasks, "options": {"loop": False}},
            ],
        }
    )
    items = batch["items"] if "items" in batch else batch["results"]
    assert _scores(items[0]["response"] if "response" in items[0] else items[0]) == pytest.approx(
        _scores(with_loop), abs=1e-6
    )
    assert _scores(items[1]["response"] if "response" in items[1] else items[1]) == pytest.approx(reference, abs=1e-6)

    # legacy predict and System One
    assert looped.predict(TEXT, ["refund", "sports"], loop=False) == plain.predict(TEXT, ["refund", "sports"])
    question = {"billing": {"type": "noul", "instructions": "a refund is requested"}}
    answer = looped.systemone({"model": checkpoint, "state": TEXT, "questions": question, "options": {"loop": False}})
    assert answer["usage"]["loop"] is False
    assert answer["answers"] == plain.systemone({"model": checkpoint, "state": TEXT, "questions": question})["answers"]
