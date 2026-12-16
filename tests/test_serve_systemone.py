"""System One compatible API (``/v1/systemone``): translation, answers, extensions, errors.

Tested with a fake row runner that scores a label by a marker in its text, so no model,
GPU or Ray is needed.
"""

import math
import asyncio

import pytest

from gliclass.serve.api import ProcessEngine, SystemOneError, SystemOneEngine
from gliclass.serve.api.systemone import score_confidence, choice_confidence
from gliclass.serve.api.capabilities import Capabilities

MODEL = "test/gliclass"
STATE = "I was charged twice, please send a refund. The app also crashes."


class FakeModel:
    """Scores 0.9 for labels whose first word occurs in the text, 0.1 otherwise."""

    def __init__(self):
        self.rows = []

    @staticmethod
    def score(text, label):
        return 0.9 if label.split()[0].strip(":").lower() in text.lower() else 0.1

    def run_row(self, row):
        self.rows.append(row)
        scores = [(label, self.score(row["text"], label)) for label in row["labels"]]
        return [{"label": label, "score": score, "logit": math.log(score / (1 - score))} for label, score in scores]

    def run_rows(self, rows):
        return [self.run_row(row) for row in rows]


def make_engine(*, multitask_supported=True, in_sequence_multitask=False, max_tokens=512, **limits):
    capabilities = Capabilities(
        model=MODEL,
        aliases=["jev-latest"],
        default_thresholds={"classify": 0.5},
        limits={"max_tasks": 8, "max_labels_per_task": 20, "max_input_chars": 10_000, **limits},
        in_sequence_multitask=in_sequence_multitask,
        multitask_supported=multitask_supported,
    )
    return SystemOneEngine(ProcessEngine(capabilities, max_tokens=max_tokens))


def ask(questions, *, engine=None, state=STATE, **extra):
    model = FakeModel()
    body = {"model": MODEL, "state": state, "questions": questions, **extra}
    return (engine or make_engine()).process(body, model.run_rows), model


def error_of(body, engine=None):
    with pytest.raises(SystemOneError) as info:
        (engine or make_engine()).process(body, FakeModel().run_rows)
    return info.value


QUESTIONS = {
    "billing": {"type": "noul", "instructions": "refund is requested"},
    "tone": {
        "type": "choice",
        "instructions": "What is it about?",
        "criteria": {"refund": "money back", "sales": None},
    },
    "urgency": {"type": "score", "instructions": "How urgent?", "criteria": ["later", "soon", "crashes now"]},
}


# -- answers -------------------------------------------------------------------------


def test_response_has_the_system_one_shape():
    response, _ = ask(QUESTIONS)

    assert response["model"] == MODEL
    assert list(response["answers"]) == ["billing", "tone", "urgency"]
    assert response["answers"]["billing"] == {"type": "noul", "noul": 0.9}
    assert response["usage"]["input_tokens"] > 0 and response["usage"]["output_tokens"] == 0


def test_noul_without_criteria_scores_the_instructions_as_one_statement():
    response, model = ask({"q": {"type": "noul", "instructions": "refund  is requested"}})

    assert model.rows[0]["labels"] == ["refund is requested"] and model.rows[0]["prompt"] is None
    assert response["answers"]["q"]["noul"] == 0.9


def test_noul_with_criteria_returns_the_share_of_true():
    criteria = {"true": "refund wanted", "false": "nothing wanted"}
    question = {"type": "noul", "instructions": "Does the customer want money?", "criteria": criteria}
    response, model = ask({"q": question})

    assert model.rows[0]["labels"] == ["refund wanted", "nothing wanted"]
    assert model.rows[0]["prompt"] == "Does the customer want money?"
    assert response["answers"]["q"]["noul"] == pytest.approx(81 / 82)  # softmax of the logits of 0.9 and 0.1


def test_noul_with_only_a_false_criterion_returns_its_complement():
    response, _ = ask({"q": {"type": "noul", "criteria": {"true": None, "false": "refund wanted"}}})

    assert response["answers"]["q"]["noul"] == pytest.approx(0.1)


def test_choice_returns_the_top_name_with_probabilities_that_sum_to_one():
    criteria = {"refund": "money back", "sales": None, "praise": "happy customer"}
    response, model = ask({"q": {"type": "choice", "instructions": "Topic?", "criteria": criteria}})
    answer = response["answers"]["q"]

    assert model.rows[0]["labels"] == ["refund: money back", "sales", "praise: happy customer"]
    assert model.rows[0]["prompt"] == "Topic?"
    assert answer["choice"] == "refund"
    # A softmax over the logits normalizes the odds: 9, 1/9 and 1/9.
    assert answer["probabilities"] == pytest.approx({"refund": 81 / 83, "sales": 1 / 83, "praise": 1 / 83})
    assert sum(answer["probabilities"].values()) == pytest.approx(1.0)
    assert answer["confidence"] == pytest.approx((81 / 83 - 1 / 3) / (1 - 1 / 3))
    assert "choices" not in answer


def test_multi_label_choice_returns_every_name_at_or_above_the_threshold():
    criteria = {"refund": None, "app": "the app", "sales": None}
    response, _ = ask({"q": {"type": "choice", "criteria": criteria, "multi_label": True}})
    answer = response["answers"]["q"]

    assert answer == {
        "type": "choice",
        "choices": ["refund", "app"],
        "probabilities": {"refund": 0.9, "app": 0.9, "sales": 0.1},
        "threshold": 0.5,
    }


def test_multi_label_choice_takes_its_own_threshold_and_may_select_nothing():
    question = {"type": "choice", "criteria": {"refund": None, "sales": None}, "multi_label": True, "threshold": 0.95}
    response, _ = ask({"q": question})

    assert response["answers"]["q"]["choices"] == [] and response["answers"]["q"]["threshold"] == 0.95


def test_score_is_the_weighted_mean_of_the_levels_with_a_legend():
    levels = ["later", {"when": "soon"}, "crashes now"]
    response, model = ask({"q": {"type": "score", "criteria": levels}})
    answer = response["answers"]["q"]

    assert model.rows[0]["labels"] == ["later", '{"when": "soon"}', "crashes now"]
    assert answer["probabilities"] == pytest.approx({"0": 1 / 83, "1": 1 / 83, "2": 81 / 83})
    assert answer["score"] == pytest.approx((1 + 2 * 81) / 83)
    assert answer["legend"] == {"0": "later", "1": {"when": "soon"}, "2": "crashes now"}
    assert 0.0 < answer["confidence"] < 1.0


def test_distributions_are_a_softmax_over_the_raw_logits_of_a_row():
    logits = {"refund": 2.0, "sales": 0.0, "praise": -1.0, "later": 30.0, "soon": 31.0}

    def run_rows(rows):
        return [[{"label": label, "score": 0.5, "logit": logits[label]} for label in row["labels"]] for row in rows]

    questions = {
        "topic": {"type": "choice", "criteria": {"refund": None, "sales": None, "praise": None}},
        "when": {"type": "score", "criteria": ["later", "soon"]},
        "wanted": {"type": "noul", "criteria": {"true": "refund", "false": "sales"}},
    }
    answers = make_engine().process({"model": MODEL, "state": "x", "questions": questions}, run_rows)["answers"]
    total = math.exp(2.0) + 1.0 + math.exp(-1.0)

    assert answers["topic"]["probabilities"] == pytest.approx(
        {"refund": math.exp(2.0) / total, "sales": 1.0 / total, "praise": math.exp(-1.0) / total}
    )
    # Logits this high all have a sigmoid of 1.0: only the logits tell the levels apart.
    assert answers["when"]["probabilities"] == pytest.approx({"0": 1 / (1 + math.e), "1": math.e / (1 + math.e)})
    assert answers["wanted"]["noul"] == pytest.approx(math.exp(2.0) / (math.exp(2.0) + 1.0))


def test_confidence_formulas_match_the_documented_examples():
    assert choice_confidence([0.35, 0.11, 0.54]) == pytest.approx(0.31)
    assert choice_confidence([0.6, 0.3, 0.1]) == pytest.approx(0.4)
    assert choice_confidence([1.0]) == 1.0
    assert score_confidence([0.0, 0.52, 0.48]) == pytest.approx(0.28)
    assert score_confidence([0.0, 0.5, 0.5]) == pytest.approx(0.25)
    assert score_confidence([0.5, 0.0, 0.5]) == 0.0


def test_structured_state_is_rendered_as_text_and_dollar_type_is_plain_data():
    response, model = ask(
        {"q": {"type": "noul", "instructions": "refund"}}, state={"message": "send a refund", "$type": "ticket"}
    )

    assert "send a refund" in model.rows[0]["text"] and "ticket" in model.rows[0]["text"]
    assert response["answers"]["q"]["noul"] == 0.9


# -- multi-tasking ---------------------------------------------------------------------


def test_questions_run_one_row_each_by_default():
    response, model = ask(QUESTIONS)

    assert len(model.rows) == 3 and not any("tasks" in row for row in model.rows)
    assert response["usage"]["rows"] == 3 and response["usage"]["multitask"] is False


def test_multitask_option_packs_the_questions_into_one_row():
    response, model = ask(QUESTIONS, options={"multitask": True})

    assert len(model.rows) == 1
    assert model.rows[0]["tasks"] == [
        {"description": "", "labels": ["refund is requested"]},
        {"description": "What is it about?", "labels": ["refund: money back", "sales"]},
        {"description": "How urgent?", "labels": ["later", "soon", "crashes now"]},
    ]
    assert response["usage"]["rows"] == 1 and response["usage"]["multitask"] is True
    separate, _ = ask(QUESTIONS)
    assert response["answers"] == separate["answers"]  # the fake model scores labels independently


def test_multitask_false_overrides_a_deployment_that_packs_by_default():
    engine = make_engine(in_sequence_multitask=True)

    assert ask(QUESTIONS, engine=engine)[0]["usage"]["multitask"] is True
    response, model = ask(QUESTIONS, engine=engine, options={"multitask": False})
    assert len(model.rows) == 3 and response["usage"]["multitask"] is False


def test_multitask_on_an_unsupported_checkpoint_falls_back_to_one_row_per_question():
    response, model = ask(QUESTIONS, engine=make_engine(multitask_supported=False), options={"multitask": True})

    assert len(model.rows) == 3 and response["usage"]["multitask"] is False


def test_process_api_takes_the_same_multitask_option():
    engine = make_engine().engine
    body = {
        "model": MODEL,
        "input": STATE,
        "tasks": {
            "a": {"type": "classify", "labels": ["refund", "sales"]},
            "b": {"type": "classify", "labels": ["app", "web"], "multi_label": True},
        },
        "options": {"multitask": True, "include_usage": True},
    }
    model = FakeModel()
    response = engine.process(body, model.run_rows)

    assert len(model.rows) == 1 and response["usage"] == {**response["usage"], "rows": 1, "multitask": True}
    assert response["results"]["a"]["value"] == "refund" and response["results"]["b"]["value"] == ["app"]


def test_adapter_option_reaches_every_row():
    _, model = ask(QUESTIONS, options={"adapter_id": "news"})

    assert {row["adapter_id"] for row in model.rows} == {"news"}


def test_async_path_gives_the_same_answers():
    model = FakeModel()

    async def run_row(row):
        await asyncio.sleep(0)
        return model.run_row(row)

    body = {"model": "jev-latest", "state": STATE, "questions": QUESTIONS, "options": {"multitask": True}}
    response = asyncio.run(make_engine().process_async(body, run_row))

    assert response["answers"] == ask(QUESTIONS)[0]["answers"] and response["model"] == MODEL


# -- errors ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "loc"),
    [
        ({"instructions": "x"}, ["type"]),
        ({"type": "rank"}, ["type"]),
        ({"type": "box", "instructions": "the logo"}, ["type"]),
        ({"type": "noul"}, ["instructions"]),
        ({"type": "noul", "instructions": "x", "criteria": {"yes": "y"}}, ["criteria"]),
        ({"type": "noul", "instructions": "x", "multi_label": True}, ["multi_label"]),
        ({"type": "choice"}, ["criteria"]),
        ({"type": "choice", "criteria": {}}, ["criteria"]),
        ({"type": "choice", "criteria": ["a", "b"]}, ["criteria"]),
        ({"type": "choice", "criteria": {"a": None}, "threshold": 0.5}, ["threshold"]),
        ({"type": "choice", "criteria": {"a": None}, "multi_label": True, "threshold": 2}, ["threshold"]),
        ({"type": "choice", "criteria": {"a": None}, "multi_label": "yes"}, ["multi_label"]),
        ({"type": "choice", "criteria": {"a": "same", "a: same": None}}, ["criteria"]),
        ({"type": "score", "criteria": []}, ["criteria"]),
        ({"type": "score", "criteria": [str(i) for i in range(11)]}, ["criteria"]),
        ({"type": "score", "criteria": ["low", 3]}, ["criteria", 1]),
    ],
)
def test_invalid_questions_are_rejected_with_422_and_a_location(question, loc):
    error = error_of({"model": MODEL, "state": "x", "questions": {"q": question}})

    assert error.status == 422
    assert error.detail[0]["loc"] == ["body", "questions", "q", *loc]
    assert set(error.detail[0]) == {"loc", "msg", "type"}


@pytest.mark.parametrize(
    ("body", "loc"),
    [
        ({"state": "x", "questions": {"q": {"type": "noul", "instructions": "x"}}}, ["model"]),
        ({"model": MODEL, "questions": {"q": {"type": "noul", "instructions": "x"}}}, ["state"]),
        ({"model": MODEL, "state": "x"}, ["questions"]),
        ({"model": MODEL, "state": 3, "questions": {"q": {"type": "noul", "instructions": "x"}}}, ["state"]),
        ({"model": MODEL, "state": "x", "questions": {}}, ["questions"]),
        (
            {
                "model": MODEL,
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
                "assets": {"a": {}},
            },
            ["assets"],
        ),
        (
            {
                "model": MODEL,
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
                "options": {"multitask": "yes"},
            },
            ["options", "multitask"],
        ),
        (
            {
                "model": MODEL,
                "state": "x",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
                "options": {"fast": True},
            },
            ["options", "fast"],
        ),
    ],
)
def test_invalid_requests_are_rejected_with_422(body, loc):
    error = error_of(body)

    assert error.status == 422 and error.detail[0]["loc"] == ["body", *loc]


def test_request_rules_are_rejected_with_400():
    question = {"q": {"type": "noul", "instructions": "x"}}
    nested = "x"
    for _ in range(70):
        nested = [nested]

    assert error_of({"model": "other", "state": "x", "questions": question}).status == 400
    assert error_of({"model": MODEL, "state": nested, "questions": question}).status == 400
    assert error_of({"model": MODEL, "state": {"n": float("inf")}, "questions": question}).status == 400
    too_long = error_of({"model": MODEL, "state": "word " * 50, "questions": question}, make_engine(max_tokens=20))
    assert too_long.status == 400 and too_long.detail["code"] == "max_tokens_exceeded"


def test_unknown_adapter_and_runner_failure_keep_the_detail_shape():
    def resolve(adapter_id):
        if adapter_id is not None:
            raise KeyError(f"Unknown LoRA adapter id: {adapter_id}")

    engine = make_engine()
    engine.engine.resolve_adapter = resolve
    body = {"model": MODEL, "state": "x", "questions": {"q": {"type": "noul", "instructions": "x"}}}
    unknown = error_of({**body, "options": {"adapter_id": "nope"}}, engine)
    assert unknown.status == 400 and "nope" in unknown.detail

    def broken(rows):
        raise RuntimeError("boom")

    with pytest.raises(SystemOneError) as info:
        make_engine().process(body, broken)
    assert info.value.status == 500 and info.value.to_dict() == {"detail": info.value.detail}


def test_rows_without_logits_are_an_internal_error():
    def run_rows(rows):
        return [[{"label": label, "score": 0.5} for label in row["labels"]] for row in rows]

    body = {"model": MODEL, "state": "x", "questions": {"q": {"type": "choice", "criteria": {"a": None, "b": None}}}}
    with pytest.raises(SystemOneError) as info:
        make_engine().process(body, run_rows)
    assert info.value.status == 500


def test_models_are_listed_in_the_system_one_shape():
    models = make_engine().models()

    assert [model["name"] for model in models] == [MODEL, "jev-latest"]
    assert set(models[0]) == {"name", "description", "release_date"}


# -- softmax temperature -------------------------------------------------------------


def softmax_t(logits, temperature):
    weights = [math.exp(logit / temperature) for logit in logits]
    return [w / sum(weights) for w in weights]


CALIBRATED = {
    "tone": QUESTIONS["tone"],
    "urgency": QUESTIONS["urgency"],
    "billing": {
        "type": "noul",
        "instructions": "Is it about billing?",
        "criteria": {"true": "refund requested", "false": "nothing about money"},
    },
    "single": {"type": "noul", "instructions": "refund is requested"},
}


@pytest.mark.parametrize("where", ["deployment", "request"])
def test_temperature_divides_the_logits_of_every_softmax_answer(where):
    engine = make_engine() if where == "request" else SystemOneEngine(make_engine().engine, softmax_temperature=2.0)
    extra = {"options": {"temperature": 2.0}} if where == "request" else {}
    plain, _ = ask(CALIBRATED)
    warm, _ = ask(CALIBRATED, engine=engine, **extra)
    hi, lo = math.log(9), math.log(1 / 9)  # FakeModel logits of 0.9 / 0.1

    assert warm["usage"]["temperature"] == 2.0 and plain["usage"]["temperature"] == 1.0
    tone = warm["answers"]["tone"]
    assert tone["choice"] == plain["answers"]["tone"]["choice"] == "refund"
    assert tone["probabilities"]["refund"] == pytest.approx(softmax_t([hi, lo], 2.0)[0])
    assert tone["confidence"] < plain["answers"]["tone"]["confidence"]
    urgency = softmax_t([lo, lo, hi], 2.0)  # "crashes" occurs in the state
    assert [warm["answers"]["urgency"]["probabilities"][k] for k in "012"] == pytest.approx(urgency)
    assert warm["answers"]["urgency"]["score"] == pytest.approx(urgency[1] + 2 * urgency[2])
    assert warm["answers"]["billing"]["noul"] == pytest.approx(softmax_t([hi, lo], 2.0)[0])
    # a single statement is an independent sigmoid score: no softmax, no temperature
    assert warm["answers"]["single"]["noul"] == pytest.approx(plain["answers"]["single"]["noul"])


def test_request_temperature_overrides_the_deployment_and_null_keeps_it():
    engine = SystemOneEngine(make_engine().engine, softmax_temperature=2.0)
    response, _ = ask(QUESTIONS, engine=engine, options={"temperature": 1})
    assert response["usage"]["temperature"] == 1.0
    response, _ = ask(QUESTIONS, engine=engine, options={"temperature": None})
    assert response["usage"]["temperature"] == 2.0


@pytest.mark.parametrize("value", [0, -1, "2", True, float("inf")])
def test_invalid_temperature_is_rejected_with_422(value):
    body = {"model": MODEL, "state": STATE, "questions": QUESTIONS, "options": {"temperature": value}}
    error = error_of(body)
    assert error.status == 422


def test_deployment_temperature_must_be_positive():
    with pytest.raises(ValueError):
        SystemOneEngine(make_engine().engine, softmax_temperature=0)
