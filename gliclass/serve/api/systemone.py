"""System One compatible API (``POST /v1/systemone``) on top of the process engine.

The request and response follow the TypeSafe System One contract
(https://docs.typesafe.ai/api/system-one): one ``state``, a map of named
``questions``, and one answer per question::

    {"model": ..., "state": ..., "questions": {name: {"type": ..., ...}}}
    {"model": ..., "answers": {name: {"type": ..., ...}}, "usage": {...}}

Question types and how GLiClass runs them (every question is one task of the
process engine, so questions share rows and model batches the same way):

* ``noul`` -- a yes/no question. Without ``criteria`` the ``instructions`` are
  scored as one statement and ``noul`` is its score. With ``criteria``
  (``{"true": ..., "false": ...}``) those are the labels, the ``instructions``
  are the task prompt, and ``noul`` is the share of the "true" score.
* ``choice`` -- pick one of the named ``criteria`` (1-255). ``probabilities``
  sum to 1; ``confidence`` is ``(p_max - 1/n) / (1 - 1/n)``.
* ``score`` -- an ordered rubric (``criteria``: 1-10 levels). ``score`` is the
  probability-weighted mean of the level numbers; ``confidence`` is one minus
  the spread around the most likely level, relative to a uniform distribution.
* ``box`` questions and ``assets`` are rejected.

Images: on a multi-modal checkpoint the ``state`` may hold ``image_url`` parts with base64 data URLs::

    "state": ["Product photo:", {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}]

They are shown to the model before the text, in state order (see ``images.py``), and every question sees all of
them. Their tokens count towards the model window and ``usage.input_tokens``. A text-only deployment rejects them.

The model scores every label independently. The distribution of a ``choice`` or
``score`` question is a softmax over the raw logits of its labels, divided by the
softmax temperature (``options.temperature``), and ``noul`` with both criteria
is the softmax share of "true". A single statement and
multi-label criteria keep their independent sigmoid scores. So the row runner
must return the ``logit`` of every label next to its ``score``.

Extensions (a System One client never sends them):

* ``options.multitask`` (``true`` / ``false`` / ``null``) -- whether the questions
  share one model row as ``<<TASK>>`` blocks. ``null`` keeps the deployment's
  default; ``true`` on a checkpoint that cannot do it runs one row per question.
  ``usage.multitask`` reports what ran.
* ``options.adapter_id`` -- the LoRA adapter of every question.
* ``options.loop`` (``true`` / ``false`` / ``null``) -- ``false`` answers without the deployment's
  anchored looping of encoder layers; ``usage.loop`` reports whether it ran.
* ``options.temperature`` (a number > 0, or ``null``) -- the softmax temperature of this request: the
  ``choice`` / ``score`` distributions and two-criteria ``noul`` are ``softmax(logits / T)``. ``null`` keeps
  the deployment's (``--softmax-temperature``, else ``softmax_temperature`` in the checkpoint's config,
  else 1). It changes no choice, only the probabilities and the values computed from them (``score``,
  ``confidence``); ``usage.temperature`` reports the one applied. Single statements and multi-label
  criteria keep their independent sigmoid scores.
* ``choice`` with ``multi_label: true`` -- every criterion is judged on its own.
  The answer has ``choices`` (the names at or above ``threshold``, possibly
  none), independent ``probabilities`` that do not sum to 1, and the
  ``threshold`` applied (the question's, else the deployment's default); it has
  no ``choice`` and no ``confidence``.

Errors use the System One shape: ``{"detail": ...}`` with status 400 (the request
breaks a rule, e.g. it is longer than the model window) or 422 (validation; a
list of ``{"loc", "msg", "type"}``).
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any
from dataclasses import field, dataclass

from .errors import APIError
from .images import ImageError, ImageSupport, split_images, load_state_images
from .labels import Label, render_label
from .render import render_value
from .request import Options, TaskSpec, ParsedRequest

if TYPE_CHECKING:
    from collections.abc import Callable, Awaitable

    from .engine import Row, Plan, RowOutput, ProcessEngine

QUESTION_TYPES = ("noul", "choice", "score", "box")
OPTION_KEYS = frozenset({"multitask", "adapter_id", "loop", "temperature"})
NOUL_IDS = ("true", "false")
MAX_NESTING = 64
MAX_CHOICES = 255
MAX_LEVELS = 10
DEFAULT_CRITERION_TEMPLATE = "{title}: {description}"


class SystemOneError(Exception):
    """A rejected System One request: an HTTP status and the ``detail`` of its body."""

    def __init__(self, status: int, detail: Any) -> None:
        super().__init__(detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False))
        self.status = status
        self.detail = detail

    def __reduce__(self):
        # Keep the error picklable, so it can cross Ray process boundaries.
        return (type(self), (self.status, self.detail))

    def to_dict(self) -> dict[str, Any]:
        return {"detail": self.detail}

    @classmethod
    def from_api_error(cls, exc: APIError) -> SystemOneError:
        if exc.code == "INPUT_TOO_LONG":
            return cls(400, {"code": "max_tokens_exceeded", "message": exc.message})
        if exc.code == "INTERNAL":
            return cls(500, exc.message)
        if exc.code in ("MODEL_NOT_FOUND", "UNKNOWN_ADAPTER", "PAYLOAD_TOO_LARGE"):
            return cls(exc.status if exc.code == "PAYLOAD_TOO_LARGE" else 400, exc.message)
        loc = [token.replace("~1", "/").replace("~0", "~") for token in (exc.path or "").split("/") if token]
        return _invalid(exc.message, *loc)


def _invalid(message: str, *loc: Any, kind: str = "value_error") -> SystemOneError:
    return SystemOneError(422, [{"loc": ["body", *loc], "msg": message, "type": kind}])


def _missing(*loc: Any) -> SystemOneError:
    return _invalid("Field required", *loc, kind="missing")


def _check_json(value: Any, name: str, depth: int = 1) -> None:
    """The request rules for ``state``, ``instructions`` and ``criteria``: nesting and finite numbers."""
    if isinstance(value, float) and not math.isfinite(value):
        raise SystemOneError(400, f"'{name}' has a non-finite number; send large identifiers as strings")
    if isinstance(value, (dict, list)):
        if depth > MAX_NESTING:
            raise SystemOneError(400, f"'{name}' is nested deeper than {MAX_NESTING} levels")
        for item in value.values() if isinstance(value, dict) else value:
            _check_json(item, name, depth + 1)


def _is_content(value: Any) -> bool:
    return isinstance(value, (str, dict, list))


def _text(value: Any) -> str | None:
    """One line of text for instructions and criteria: strings as they are, structure as JSON."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return " ".join(value.split()) or None


@dataclass
class Question:
    name: str
    type: str
    task: TaskSpec
    multi_label: bool = False
    temperature: float = 1.0  # softmax temperature of choice / score / two-criteria noul
    legend: list[Any] = field(default_factory=list)  # score: the criteria as sent, by level


def item_logit(item: dict[str, Any], name: str) -> float:
    """The raw logit of one row output item."""
    logit = item.get("logit")
    if isinstance(logit, bool) or not isinstance(logit, (int, float)) or not math.isfinite(logit):
        raise SystemOneError(500, f"The model returned no logits for the criteria of '{name}'")
    return float(logit)


def softmax(logits: list[float], temperature: float = 1.0) -> list[float]:
    if temperature != 1.0:
        logits = [logit / temperature for logit in logits]
    top = max(logits)
    weights = [math.exp(logit - top) for logit in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def choice_confidence(probabilities: list[float]) -> float:
    """``(p_max - 1/n) / (1 - 1/n)``: 0 for a uniform distribution, 1 for a certain choice."""
    count = len(probabilities)
    if count < 2:
        return 1.0
    return max(0.0, (max(probabilities) - 1.0 / count) / (1.0 - 1.0 / count))


def score_confidence(probabilities: list[float]) -> float:
    """One minus the mean distance from the most likely level, relative to a uniform distribution."""
    count = len(probabilities)
    if count < 2:
        return 1.0
    mode = max(range(count), key=probabilities.__getitem__)  # the first of equally likely levels
    spread = sum(probability * abs(level - mode) for level, probability in enumerate(probabilities))
    uniform = sum(abs(level - (count - 1) / 2.0) for level in range(count)) / count
    return max(0.0, 1.0 - spread / uniform)


def check_temperature(value: Any) -> float:
    """A softmax temperature: a finite number > 0. Raises ``ValueError`` otherwise."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"The softmax temperature must be a finite number > 0, not {value!r}")
    return float(value)


class SystemOneEngine:
    """Validate System One requests, run them through a ``ProcessEngine`` and assemble the answers."""

    def __init__(
        self,
        engine: ProcessEngine,
        *,
        criterion_template: str = DEFAULT_CRITERION_TEMPLATE,
        softmax_temperature: float = 1.0,
        images: ImageSupport | None = None,
    ) -> None:
        self.engine = engine
        self.capabilities = engine.capabilities
        self.criterion_template = criterion_template
        self.images = images
        self.softmax_temperature = check_temperature(softmax_temperature)

    # -- public -----------------------------------------------------------------------

    def process(self, body: Any, run_rows: Callable[[list[Row]], list[RowOutput]]) -> dict[str, Any]:
        """One request; raises ``SystemOneError`` when it is rejected or fails."""
        plan, questions = self.plan(body)
        self.engine.execute([(0, plan)], run_rows)
        return self.finish(plan, questions)

    async def process_async(self, body: Any, run_row: Callable[[Row], Awaitable[RowOutput]]) -> dict[str, Any]:
        plan, questions = self.plan(body)
        await self.engine.execute_async([(0, plan)], run_row)
        return self.finish(plan, questions)

    def models(self) -> list[dict[str, Any]]:
        """Entries of ``GET /v1/models`` in the System One shape."""
        return [
            {"name": name, "description": "GLiClass zero-shot classification model.", "release_date": None}
            for name in self.capabilities.model_ids()
        ]

    # -- planning ---------------------------------------------------------------------

    def plan(self, body: Any) -> tuple[Plan, list[Question]]:
        parsed, questions = self.parse(body)
        try:
            return self.engine.plan(parsed), questions
        except APIError as exc:
            raise SystemOneError.from_api_error(exc) from exc

    def parse(self, body: Any) -> tuple[ParsedRequest, list[Question]]:
        if not isinstance(body, dict):
            raise _invalid("The request body must be a JSON object")
        for key in ("model", "state", "questions"):
            if key not in body:
                raise _missing(key)
        model = body["model"]
        if not isinstance(model, str) or not model:
            raise _invalid("'model' must be a non-empty string", "model")
        if model not in self.capabilities.model_ids():
            raise SystemOneError(400, f"Model {model!r} is not served here; see GET /v1/models")
        if body.get("assets") is not None:
            raise _invalid("'assets' are not supported; send images as 'image_url' parts of 'state'", "assets")
        state = body["state"]
        if not _is_content(state):
            raise _invalid("'state' must be a string, an object or an array", "state")
        _check_json(state, "state")
        options = self.parse_options(body.get("options"))
        temperature = self.parse_temperature(body.get("options"))
        raw_questions = body["questions"]
        if not isinstance(raw_questions, dict) or not raw_questions:
            raise _invalid("'questions' must be a non-empty object", "questions")
        max_tasks = self.capabilities.limit("max_tasks")
        if max_tasks and len(raw_questions) > max_tasks:
            raise _invalid(f"At most {max_tasks} questions are allowed per request", "questions")
        questions = [self.parse_question(name, raw, options) for name, raw in raw_questions.items()]
        for question in questions:
            question.temperature = temperature

        state, image_parts = split_images(state)
        images = self.load_images(image_parts)
        rendered = render_value(state)
        limit = self.capabilities.limit("max_input_chars")
        if limit and len(rendered.text) > limit:
            raise SystemOneError(
                400,
                {
                    "code": "max_tokens_exceeded",
                    "message": f"The state renders to {len(rendered.text)} characters; the limit is {limit}",
                },
            )
        if images:
            self.check_reserved_tokens(rendered.text, questions)
        parsed = ParsedRequest(
            model=self.capabilities.model,
            rendered=rendered,
            tasks=[q.task for q in questions],
            options=options,
            images=images,
            image_tokens=sum(self.images.count_tokens(image) for image in images) if images else 0,
        )
        return parsed, questions

    def load_images(self, parts: list[tuple[tuple, Any]]) -> list[Any]:
        """The decoded images of the state's ``image_url`` parts."""
        if not parts:
            return []
        if self.images is None:
            raise _invalid("Images are not supported: this deployment is text-only", "state", *parts[0][0])
        try:
            return load_state_images(parts, self.images)
        except ImageError as exc:
            raise _invalid(str(exc), "state", *exc.path) from exc

    def check_reserved_tokens(self, text: str, questions: list[Question]) -> None:
        """Reject media tokens written out in a request with images: the model would look for their image."""
        places = [(text, ("state",))]
        for question in questions:
            where = ("questions", question.name)
            places.append((question.task.instruction or "", (*where, "instructions")))
            places += [(label.text, where) for label in question.task.labels]
        for value, loc in places:
            for token in self.images.reserved_tokens:
                if token in value:
                    raise _invalid(f"The text must not contain the reserved token {token!r}", *loc)

    @staticmethod
    def parse_options(raw: Any) -> Options:
        options = Options()
        if raw is None:
            return options
        if not isinstance(raw, dict):
            raise _invalid("'options' must be an object", "options")
        for key in raw:
            if key not in OPTION_KEYS:
                raise _invalid(f"Unknown option '{key}'", "options", key)
        multitask = raw.get("multitask")
        if multitask is not None:
            if not isinstance(multitask, bool):
                raise _invalid("'multitask' must be a boolean or null", "options", "multitask")
            options.multitask = multitask
        adapter_id = raw.get("adapter_id")
        if adapter_id is not None:
            if not isinstance(adapter_id, str):
                raise _invalid("'adapter_id' must be a string or null", "options", "adapter_id")
            options.adapter_id = adapter_id
        loop = raw.get("loop")
        if loop is not None:
            if not isinstance(loop, bool):
                raise _invalid("'loop' must be a boolean or null", "options", "loop")
            options.loop = loop
        return options

    def parse_temperature(self, raw: Any) -> float:
        """``options.temperature``, else the deployment's."""
        value = raw.get("temperature") if isinstance(raw, dict) else None
        if value is None:
            return self.softmax_temperature
        try:
            return check_temperature(value)
        except ValueError:
            raise _invalid("'temperature' must be a number greater than 0, or null", "options", "temperature") from None

    def parse_question(self, name: str, raw: Any, options: Options) -> Question:
        loc = ("questions", name)
        if not name:
            raise _invalid("Question names must be non-empty", *loc)
        if not isinstance(raw, dict):
            raise _invalid("A question must be an object", *loc)
        if "type" not in raw:
            raise _missing(*loc, "type")
        kind = raw["type"]
        if kind not in QUESTION_TYPES:
            raise _invalid(f"Unknown question type {kind!r}; expected one of {', '.join(QUESTION_TYPES)}", *loc, "type")
        if kind == "box":
            raise _invalid("'box' questions are not supported", *loc, "type")
        instructions = raw.get("instructions")
        if instructions is not None and not _is_content(instructions):
            raise _invalid("'instructions' must be a string, an object, an array or null", *loc, "instructions")
        _check_json(instructions, "instructions")
        criteria = raw.get("criteria")
        _check_json(criteria, "criteria")
        if kind != "choice":
            for key in ("multi_label", "threshold"):
                if raw.get(key) is not None:
                    raise _invalid(f"'{key}' is only valid for 'choice' questions", *loc, key)

        task = TaskSpec(
            name=name,
            type=kind,
            path="/questions/" + name.replace("~", "~0").replace("/", "~1"),
            labels=[],
            instruction=_text(instructions),
            adapter_id=options.adapter_id,
            adapter_path="/options/adapter_id",
        )
        question = Question(name=name, type=kind, task=task)
        getattr(self, f"parse_{kind}")(question, raw, criteria, loc)

        limit = self.capabilities.limit("max_labels_per_task")
        if limit and len(task.labels) > limit:
            raise _invalid(f"At most {limit} criteria are allowed per question here", *loc, "criteria")
        seen: dict[str, str] = {}
        for label in task.labels:
            if label.text in seen:
                raise _invalid(
                    f"Criteria {seen[label.text]!r} and {label.id!r} read the same to the model: {label.text!r}",
                    *loc,
                    "criteria",
                )
            seen[label.text] = label.id
        return question

    def parse_noul(self, question: Question, raw: dict[str, Any], criteria: Any, loc: tuple) -> None:
        task = question.task
        given: dict[str, str] = {}
        if criteria is not None:
            if not isinstance(criteria, dict) or set(criteria) - set(NOUL_IDS):
                raise _invalid("'noul' criteria must be an object with 'true' and 'false'", *loc, "criteria")
            for key in NOUL_IDS:
                value = criteria.get(key)
                if value is not None and not _is_content(value):
                    raise _invalid("A criterion must be a string, an object, an array or null", *loc, "criteria", key)
                text = _text(value)
                if text is not None:
                    given[key] = text
        if given:
            task.labels = [Label(id=key, text=text) for key, text in given.items()]
            return
        if task.instruction is None:
            raise _invalid(
                "A 'noul' question needs 'instructions' (the yes/no question) or 'criteria'", *loc, "instructions"
            )
        # The instructions are the statement to check, so they are the label and not a prompt.
        task.labels = [Label(id="true", text=task.instruction)]
        task.instruction = None

    def parse_choice(self, question: Question, raw: dict[str, Any], criteria: Any, loc: tuple) -> None:
        task = question.task
        if "criteria" not in raw:
            raise _missing(*loc, "criteria")
        if not isinstance(criteria, dict) or not criteria:
            raise _invalid("'choice' criteria must be a non-empty object of name -> description", *loc, "criteria")
        if len(criteria) > MAX_CHOICES:
            raise _invalid(f"A 'choice' takes at most {MAX_CHOICES} criteria", *loc, "criteria")
        for name, description in criteria.items():
            if not name.strip():
                raise _invalid("Choice names must be non-empty", *loc, "criteria", name)
            if description is not None and not _is_content(description):
                raise _invalid("A criterion must be a string, an object, an array or null", *loc, "criteria", name)
            text = render_label(name, None, _text(description), self.criterion_template)
            task.labels.append(Label(id=name, text=text))

        multi_label = raw.get("multi_label")
        if multi_label is not None and not isinstance(multi_label, bool):
            raise _invalid("'multi_label' must be a boolean", *loc, "multi_label")
        question.multi_label = task.multi_label = bool(multi_label)
        threshold = raw.get("threshold")
        if threshold is not None:
            if not question.multi_label:
                raise _invalid("'threshold' needs 'multi_label': true", *loc, "threshold")
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not 0.0 <= float(threshold) <= 1.0  # also rejects NaN
            ):
                raise _invalid("'threshold' must be a number between 0 and 1", *loc, "threshold")
        if question.multi_label:
            default = self.capabilities.default_thresholds.get("classify", 0.5)
            task.threshold = float(default if threshold is None else threshold)

    def parse_score(self, question: Question, raw: dict[str, Any], criteria: Any, loc: tuple) -> None:
        if "criteria" not in raw:
            raise _missing(*loc, "criteria")
        if not isinstance(criteria, list) or not criteria:
            raise _invalid("'score' criteria must be a non-empty array, lowest level first", *loc, "criteria")
        if len(criteria) > MAX_LEVELS:
            raise _invalid(f"A 'score' takes at most {MAX_LEVELS} levels", *loc, "criteria")
        for level, criterion in enumerate(criteria):
            text = _text(criterion) if _is_content(criterion) else None
            if text is None:
                raise _invalid("A level must be a non-empty string, an object or an array", *loc, "criteria", level)
            question.task.labels.append(Label(id=str(level), text=text))
        question.legend = list(criteria)

    # -- assembly ---------------------------------------------------------------------

    def finish(self, plan: Plan, questions: list[Question]) -> dict[str, Any]:
        if plan.error is not None:
            raise SystemOneError.from_api_error(plan.error)
        answers: dict[str, Any] = {}
        for question, ref, output in zip(questions, plan.refs, plan.outputs or [], strict=True):
            count = len(question.task.labels)
            start = ref.offset or 0  # row outputs are in label order; shared rows hold the tasks in turn
            items = (output or [])[start : start + count]
            if len(items) != count:
                raise SystemOneError(500, f"The model returned no scores for all criteria of '{question.name}'")
            scores = [min(1.0, max(0.0, float(item.get("score", 0.0)))) for item in items]
            logits = [item_logit(item, question.name) for item in items]
            answers[question.name] = getattr(self, f"{question.type}_answer")(question, scores, logits)
        return {
            "model": plan.parsed.model,
            "answers": answers,
            "usage": {
                "input_tokens": sum(ref.tokens for ref in plan.refs),
                "output_tokens": 0,
                "rows": len({id(ref.row) for ref in plan.refs}),
                "multitask": any(ref.offset is not None for ref in plan.refs),
                "loop": self.engine.uses_loop(plan.parsed),
                "temperature": questions[0].temperature if questions else self.softmax_temperature,
            },
        }

    @staticmethod
    def noul_answer(question: Question, scores: list[float], logits: list[float]) -> dict[str, Any]:
        ids = [label.id for label in question.task.labels]
        by_id = dict(zip(ids, scores, strict=True))
        if "true" in by_id and "false" in by_id:
            value = softmax(logits, question.temperature)[ids.index("true")]
        elif "true" in by_id:
            value = by_id["true"]
        else:
            value = 1.0 - by_id["false"]
        return {"type": "noul", "noul": value}

    @staticmethod
    def choice_answer(question: Question, scores: list[float], logits: list[float]) -> dict[str, Any]:
        names = [label.id for label in question.task.labels]
        if question.multi_label:
            threshold = question.task.threshold
            return {
                "type": "choice",
                "choices": [name for name, score in zip(names, scores, strict=True) if score >= threshold],
                "probabilities": dict(zip(names, scores, strict=True)),
                "threshold": threshold,
            }
        probabilities = softmax(logits, question.temperature)
        best = max(range(len(names)), key=probabilities.__getitem__)  # ties keep the request's order
        return {
            "type": "choice",
            "choice": names[best],
            "confidence": choice_confidence(probabilities),
            "probabilities": dict(zip(names, probabilities, strict=True)),
        }

    @staticmethod
    def score_answer(question: Question, scores: list[float], logits: list[float]) -> dict[str, Any]:  # noqa: ARG004
        probabilities = softmax(logits, question.temperature)
        return {
            "type": "score",
            "score": sum(level * probability for level, probability in enumerate(probabilities)),
            "confidence": score_confidence(probabilities),
            "legend": {str(level): criterion for level, criterion in enumerate(question.legend)},
            "probabilities": {str(level): probability for level, probability in enumerate(probabilities)},
        }
