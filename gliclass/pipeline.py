from abc import ABC, abstractmethod
from typing import Any, Dict, List

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from .model import GLiClassModel, GLiClassBiEncoder
from .utils import retrieval_augmented_text
from .multimodal import is_processor, collate_media, get_tokenizer, process_multimodal_with_budget
from .data_processing import (
    TASK_TOKEN,
    LabelTask,
    TaskLabels,
    format_labels,
    format_decoder_kv_labels,
    format_decoder_kv_context,
    format_decoder_kv_sequence,
)

TASK_SPEC_KEYS = frozenset({"labels", "description", "classification_type", "threshold"})


def is_task_spec(value: Any) -> bool:
    """Whether a value of a labels dict is a task spec: {"labels": ..., and only task options}."""
    return isinstance(value, dict) and "labels" in value and set(value) <= TASK_SPEC_KEYS


def strip_task_specs(labels: Any) -> Any:
    """A labels dict with every top-level task spec replaced by its labels."""
    if not isinstance(labels, dict):
        return labels
    return {key: value["labels"] if is_task_spec(value) else value for key, value in labels.items()}


def flatten_hierarchical_labels(
    labels: List[str] | Dict[str, Any], prefix: str = "", separator: str = "."
) -> List[str]:
    """
    Flatten hierarchical labels into dot notation.

    Supports arbitrary nesting depth. Examples:

    Input: {"sentiment": ["positive", "negative", "neutral"], "topic": ["product", "service", "shipping"]}
    Output: ["sentiment.positive", "sentiment.negative", "sentiment.neutral",
             "topic.product", "topic.service", "topic.shipping"]

    Input: {
        "category": {
            "electronics": ["phone", "laptop"],
            "clothing": ["shirt", "pants"]
        }
    }
    Output: [
        "category.electronics.phone",
        "category.electronics.laptop",
        "category.clothing.shirt",
        "category.clothing.pants"
    ]

    Input: ["label1", "label2"]  # Already flat
    Output: ["label1", "label2"]

    Args:
        labels: Either a list of string labels or a hierarchical dict
        prefix: Current prefix for recursion (internal use)
        separator: Separator to use between hierarchy levels (default: ".")

    Returns:
        List of flattened label strings with dot notation
    """
    if isinstance(labels, list):
        if prefix:
            return [f"{prefix}{separator}{label}" for label in labels]
        return labels

    elif isinstance(labels, dict):
        flattened = []
        for key, value in labels.items():
            new_prefix = f"{prefix}{separator}{key}" if prefix else key
            flattened.extend(flatten_hierarchical_labels(value, new_prefix, separator))
        return flattened

    elif isinstance(labels, str):
        if prefix:
            return [f"{prefix}{separator}{labels}"]
        return [labels]

    else:
        raise ValueError(f"Unsupported label type: {type(labels)}. Expected list, dict, or str.")


def build_hierarchical_output(
    predictions: List[Dict[str, float]],
    original_labels: List[str] | Dict[str, Any],
    separator: str = ".",
    all_scores: Dict[str, float] | None = None,
) -> Dict[str, float] | Dict[str, Any]:
    """
    Build hierarchical output structure matching the input labels structure.

    Args:
        predictions: List of prediction dicts with 'label' and 'score'
        original_labels: Original hierarchical labels structure
        separator: Separator used in flattened labels
        all_scores: Optional dict of all label scores (for complete output)

    Returns:
        Hierarchical structure with scores matching the input format

    Example:
        Input predictions: [
            {'label': 'sentiment.positive', 'score': 0.85},
            {'label': 'topic.product', 'score': 0.72}
        ]
        Input original_labels: {
            "sentiment": ["positive", "negative", "neutral"],
            "topic": ["product", "service", "shipping"]
        }
        Output: {
            "sentiment": {"positive": 0.85, "negative": 0.0, "neutral": 0.0},
            "topic": {"product": 0.72, "service": 0.0, "shipping": 0.0}
        }
    """
    score_lookup = {pred["label"]: pred["score"] for pred in predictions}

    if all_scores:
        for k, v in all_scores.items():
            if k not in score_lookup:
                score_lookup[k] = v

    def _build_recursive(structure: List[str] | Dict[str, Any], prefix: str = "") -> Dict[str, float] | Dict[str, Any]:
        if isinstance(structure, list):
            result = {}
            for label in structure:
                full_label = f"{prefix}{separator}{label}" if prefix else label
                result[label] = score_lookup.get(full_label, 0.0)
            return result

        elif isinstance(structure, dict):
            result = {}
            for key, value in structure.items():
                new_prefix = f"{prefix}{separator}{key}" if prefix else key
                result[key] = _build_recursive(value, new_prefix)
            return result

        elif isinstance(structure, str):
            full_label = f"{prefix}{separator}{structure}" if prefix else structure
            return {structure: score_lookup.get(full_label, 0.0)}

        return {}

    if isinstance(original_labels, list):
        return {label: score_lookup.get(label, 0.0) for label in original_labels}

    return _build_recursive(strip_task_specs(original_labels))


def format_examples_prompt(
    examples: List[Dict[str, Any]], example_token: str = "<<EXAMPLE>>", sep_token: str = "<<SEP>>"
) -> str:
    r"""
    Format few-shot examples into a prompt string using <<EXAMPLE>> token.

    Format matches training: <<EXAMPLE>>text \nLabels:\n label1, label2
    with a single <<SEP>> after all examples.

    Args:
        examples: List of example dicts with 'text' and 'labels'/'true_labels' keys
        example_token: Token to mark examples (default: "<<EXAMPLE>>")
        sep_token: Separator token after all examples (default: "<<SEP>>")

    Returns:
        Formatted examples string
    """
    if not examples:
        return ""

    formatted_parts = []
    for example in examples:
        text = example.get("text", "")
        labels = example.get("labels", example.get("true_labels", []))

        if isinstance(labels, list):
            labels_str = ", ".join(labels)
        else:
            labels_str = str(labels)

        # Match training format: " \nLabels:\n " instead of "\nLabels: "
        formatted_parts.append(f"{example_token}{text} \nLabels:\n {labels_str}")

    # Add single SEP token after all examples (matching training)
    formatted_parts.append(sep_token)

    return "".join(formatted_parts)


class BaseZeroShotClassificationPipeline(ABC):
    def __init__(
        self,
        model,
        tokenizer,
        max_classes=25,
        max_length=1024,
        classification_type="multi-label",
        device="cuda:0",
        progress_bar=True,
        label_separator: str = ".",
        multi_task: bool | None = None,
    ):
        self.model = model
        if isinstance(tokenizer, str):
            if getattr(model.config, "multimodal", False):
                from transformers import AutoProcessor

                self.tokenizer = AutoProcessor.from_pretrained(tokenizer)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        else:
            self.tokenizer = tokenizer
        self.max_classes = max_classes
        self.classification_type = classification_type
        self.max_length = max_length
        self.progress_bar = progress_bar
        self.label_separator = label_separator
        self._max_labels_alloc = getattr(model.config, "max_labels_alloc", "dynamic")
        # Optional callable mapping one adapter id per batch row to model keyword arguments,
        # called right before each forward pass (e.g. PolyLoRA cache slots as ``weight_indices``).
        # By default the ids are passed as ``adapter_ids``.
        self.adapter_model_kwargs = None

        self.example_token = "<<EXAMPLE>>"
        self.label_token = "<<LABEL>>"
        self.sep_token = "<<SEP>>"
        self.task_token = TASK_TOKEN
        self.multi_task = self._resolve_multi_task(multi_task)

        if not isinstance(device, torch.device):
            if torch.cuda.is_available() and "cuda" in device:
                self.device = torch.device(device)
            else:
                self.device = torch.device("cpu")
        else:
            self.device = device

        if self.model.device != self.device:
            self.model.to(self.device)

        # Ensure model is in evaluation mode for inference
        self.model.eval()

    # Whether the pipeline can put several tasks in one prompt (labels attend to their task description).
    SUPPORTS_TASKS = False
    # Add the raw (calibrated) logit of its label to every prediction, as "logit".
    return_logits = False

    def _resolve_multi_task(self, multi_task: bool | None) -> bool:
        """Whether a labels dict is run as tasks in one sequence: <<TASK>>description + its labels, per key.

        None: yes when the checkpoint was trained with the <<TASK>> token. False keeps the dotted
        ``key.label`` labels of hierarchical labels on such a checkpoint.
        """
        task_token_index = getattr(self.model.config, "task_token_index", -1)
        supported = self.SUPPORTS_TASKS and isinstance(task_token_index, int) and task_token_index >= 0
        if multi_task is None:
            return supported
        if multi_task and not supported:
            raise ValueError(
                "multi_task=True needs a uni-encoder, encoder-decoder or decoder-kv checkpoint trained "
                f"with the {self.task_token} token (config.task_token_index >= 0)."
            )
        return bool(multi_task)

    def _task_labels(self, labels: Dict[str, Any]) -> TaskLabels:
        """A labels dict as tasks: every top-level key is one task and its description.

        A value is the task's labels (a list, or a nested dict that is flattened inside the task) or a
        spec {"labels": ..., "description": ..., "classification_type": ..., "threshold": ...}.
        Output label names stay ``key.label``.
        """
        tasks, names = [], []
        for key, value in labels.items():
            description, options = key, {}
            if is_task_spec(value):
                description = value.get("description") or key
                if value.get("classification_type") is not None:
                    options["classification_type"] = self._normalize_classification_type(value["classification_type"])
                if value.get("threshold") is not None:
                    options["threshold"] = float(value["threshold"])
                value = value["labels"]
            shown = flatten_hierarchical_labels(value, separator=self.label_separator)
            tasks.append(LabelTask(str(description), list(shown), **options))
            names.extend(f"{key}{self.label_separator}{label}" for label in shown)
        return TaskLabels(tasks, names)

    def _flatten_labels(self, labels: Dict[str, Any]) -> List[str]:
        if self.multi_task:
            return self._task_labels(labels)
        return flatten_hierarchical_labels(strip_task_specs(labels), separator=self.label_separator)

    def _normalize_classification_type(self, classification_type: str | None) -> str:
        if classification_type is None:
            return self.classification_type

        normalized = classification_type.strip().lower()
        if normalized in {"single", "single-label", "single_label"}:
            return "single-label"
        if normalized in {"multi", "multi-label", "multi_label"}:
            return "multi-label"
        raise ValueError("Unsupported classification type: choose 'single-label' or 'multi-label'")

    def _normalize_texts(self, texts: str | List[str]) -> List[str]:
        if isinstance(texts, str):
            return [texts]
        return texts

    def _normalize_thresholds(self, threshold: float | List[float], num_texts: int) -> List[float]:
        if isinstance(threshold, list):
            if len(threshold) != num_texts:
                raise ValueError("Length of threshold list must match number of texts.")
            return threshold
        return [threshold] * num_texts

    def _normalize_classification_types(
        self,
        classification_type: str | List[str] | None,
        num_texts: int,
    ) -> List[str]:
        if isinstance(classification_type, list):
            if len(classification_type) != num_texts:
                raise ValueError("Length of classification_type list must match number of texts.")
            return [self._normalize_classification_type(item) for item in classification_type]

        normalized = self._normalize_classification_type(classification_type)
        return [normalized] * num_texts

    @staticmethod
    def _normalize_media(media, num_texts: int) -> List[List]:
        """Per-text lists of media items; a single text may pass its items as a flat list."""
        if num_texts == 1 and not any(isinstance(item, (list, tuple)) or item is None for item in media):
            media = [media]
        if len(media) != num_texts:
            raise ValueError("images / audio must provide one list of items per text.")
        return [[] if item is None else list(item) if isinstance(item, (list, tuple)) else [item] for item in media]

    def _normalize_adapter_ids(self, adapter_ids: str | List[str] | None, num_texts: int) -> List[str] | None:
        if adapter_ids is None:
            return None
        if isinstance(adapter_ids, str):
            return [adapter_ids] * num_texts
        if len(adapter_ids) != num_texts:
            raise ValueError("Length of adapter_ids list must match number of texts.")
        return adapter_ids

    def _adapter_kwargs(self, adapter_ids: List[str] | None) -> Dict[str, Any]:
        """Model keyword arguments selecting one adapter per batch row."""
        if adapter_ids is None:
            return {}
        if self.adapter_model_kwargs is not None:
            return self.adapter_model_kwargs(adapter_ids)
        return {"adapter_ids": adapter_ids}

    @staticmethod
    def _postprocess_logits(
        logits: torch.Tensor,
        labels: List[str],
        classification_type: str,
        threshold: float,
        initial_logits: torch.Tensor | None = None,
        normalize_sigmoid: bool = False,
        return_logits: bool = False,
    ) -> tuple[List[Dict[str, Any]], Dict[str, float]]:
        """Convert one row of logits into predictions and a complete score map.

        With initial_logits (uncalibrated logits of a calibrated model), every prediction also carries
        "initial_score"; "score" and the threshold use the calibrated logits. With return_logits, every
        prediction carries the logit behind its score as "logit".

        ``TaskLabels`` are decided per task: a single-label task returns its own best label. Its scores
        are the label sigmoids normalized over the task. The model is trained per label (BCE), so a
        logit is the log-odds of its label; normalizing the sigmoids recovers the label distribution of
        a single-label task and keeps the ranking, where a softmax over the logits would normalize the
        odds and sharpen it.
        """
        if getattr(labels, "tasks", None) is not None:
            predictions, all_scores = [], {}
            for task, start, end in labels.slices():
                task_predictions, task_scores = BaseZeroShotClassificationPipeline._postprocess_logits(
                    logits[start:end],
                    labels[start:end],
                    task.classification_type or classification_type,
                    threshold if task.threshold is None else task.threshold,
                    initial_logits=None if initial_logits is None else initial_logits[start:end],
                    normalize_sigmoid=True,
                    return_logits=return_logits,
                )
                predictions.extend(task_predictions)
                all_scores.update(task_scores)
            return predictions, all_scores

        if classification_type != "single-label":
            activation = torch.sigmoid
        elif normalize_sigmoid:
            activation = lambda x: torch.softmax(torch.nn.functional.logsigmoid(x), dim=-1)  # noqa: E731
        else:
            activation = lambda x: torch.softmax(x, dim=-1)  # noqa: E731
        scores = activation(logits[: len(labels)].float()).tolist()
        initial_scores = None
        if initial_logits is not None:
            initial_scores = activation(initial_logits[: len(labels)].float()).tolist()

        def prediction(index):
            item = {"label": labels[index], "score": scores[index]}
            if return_logits:
                item["logit"] = float(logits[index])
            if initial_scores is not None:
                item["initial_score"] = initial_scores[index]
            return item

        all_scores = dict(zip(labels, scores, strict=True))
        if classification_type == "single-label":
            best = max(range(len(scores)), key=scores.__getitem__)
            return [prediction(best)], all_scores

        predictions = [prediction(i) for i, score in enumerate(scores) if score >= threshold]
        return predictions, all_scores

    def _process_labels(
        self, labels: List[str] | Dict[str, Any] | List[List[str]] | List[Dict[str, Any]]
    ) -> List[str] | List[List[str]]:
        """Process labels to handle hierarchical structures."""
        if not labels:
            return labels

        if isinstance(labels, dict):
            return self._flatten_labels(labels)

        if isinstance(labels, list):
            if len(labels) == 0:
                return labels

            first_elem = labels[0]

            if isinstance(first_elem, str):
                return labels

            if isinstance(first_elem, dict):
                return [self._flatten_labels(lbl) for lbl in labels]

            if isinstance(first_elem, list):
                if first_elem and isinstance(first_elem[0], dict):
                    return [flatten_hierarchical_labels(lbl, separator=self.label_separator) for lbl in labels]
                return labels

        return labels

    def _format_examples_for_input(self, examples: List[Dict[str, Any]] | None = None) -> str:
        """Format few-shot examples using <<EXAMPLE>> and <<SEP>> tokens."""
        if not examples:
            return ""
        examples = [example for example in examples if example is not None]
        if not examples:
            return ""
        return format_examples_prompt(examples, example_token=self.example_token, sep_token=self.sep_token)

    def _examples_are_per_text(self, examples) -> bool:
        """Detect whether examples are provided per text rather than shared."""
        if not isinstance(examples, list) or len(examples) == 0:
            return False
        if all(isinstance(example, dict) for example in examples):
            return False
        return all(example is None or isinstance(example, list) for example in examples)

    def _get_text_examples(self, examples, index: int):
        """Get examples for a single text from shared or per-text input."""
        if not examples:
            return None
        if self._examples_are_per_text(examples):
            return examples[index] if index < len(examples) else None
        return examples

    def _format_prompt(self, prompt: str | List[str] | None = None, index: int = 0) -> str:
        """Format the task description prompt."""
        if prompt is None:
            return ""

        if isinstance(prompt, str):
            return prompt

        if isinstance(prompt, list):
            if index < len(prompt):
                return prompt[index]
            return prompt[0] if prompt else ""

        return ""

    def _resolve_max_num_classes(self, batch_labels, same_labels: bool):
        if self._max_labels_alloc == "dynamic":
            return len(batch_labels) if same_labels else max(len(labels) for labels in batch_labels)
        if isinstance(self._max_labels_alloc, int):
            return self._max_labels_alloc
        return None  # 'fixed': model uses config.max_num_classes

    @abstractmethod
    def prepare_inputs(self, texts, labels, same_labels=False, examples=None, prompt=None):
        pass

    def _get_batch_examples(self, examples, start_idx, batch_size):
        """Get examples for current batch."""
        if not examples:
            return None
        if self._examples_are_per_text(examples):
            return examples[start_idx : start_idx + batch_size]
        return examples

    def _get_batch_prompt(self, prompt, start_idx, batch_size):
        """Get prompt for current batch."""
        if not prompt:
            return None
        if isinstance(prompt, list):
            return prompt[start_idx : start_idx + batch_size]
        return prompt

    @torch.no_grad()
    def get_embeddings(self, texts, labels, batch_size=8, examples=None, prompt=None):
        if isinstance(texts, str):
            texts = [texts]

        labels = self._process_labels(labels)

        if isinstance(labels[0], str):
            same_labels = True
        else:
            same_labels = False

        results = []

        iterable = range(0, len(texts), batch_size)
        if self.progress_bar:
            iterable = tqdm(iterable)

        for idx in iterable:
            batch_texts = texts[idx : idx + batch_size]
            batch_examples = self._get_batch_examples(examples, idx, len(batch_texts))
            batch_prompt = self._get_batch_prompt(prompt, idx, len(batch_texts))

            tokenized_inputs = self.prepare_inputs(
                batch_texts, labels, same_labels, examples=batch_examples, prompt=batch_prompt
            )
            max_num_classes = self._resolve_max_num_classes(labels, same_labels)
            model_output = self.model(
                **tokenized_inputs,
                max_num_classes=max_num_classes,
                output_text_embeddings=True,
                output_class_embeddings=True,
            )
            logits = model_output.logits
            text_embeddings = model_output.text_embeddings
            class_embeddings = model_output.class_embeddings
            batch_size_actual = logits.shape[0]

            for i in range(batch_size_actual):
                result = {
                    "logits": logits[i].cpu().numpy(),
                    "text_embedding": text_embeddings[i].cpu().numpy(),
                    "class_embeddings": class_embeddings[i].cpu().numpy(),
                }
                results.append(result)

        return results

    @torch.no_grad()
    def __call__(
        self,
        texts: str | List[str],
        labels: List[str] | Dict[str, Any] | List[List[str]] | List[Dict[str, Any]],
        threshold: float | List[float] = 0.5,
        batch_size: int = 8,
        classification_type: str | List[str] | None = None,
        rac_examples: List | None = None,
        examples: List[Dict[str, Any]] | None = None,
        prompt: str | List[str] | None = None,
        return_hierarchical: bool = False,
        adapter_ids: str | List[str] | None = None,
        images: List | None = None,
        audio: List | None = None,
    ):
        """
        Perform zero-shot classification.

        Args:
            texts: Single text or list of texts to classify
            labels: Labels in various formats (flat list or hierarchical dict)
            threshold: Classification threshold for multi-label, either one
                value for all texts or one value per text
            batch_size: Batch size for processing
            classification_type: Override classification mode globally or per text.
                If None, uses the pipeline's configured classification_type
            rac_examples: Retrieval augmented examples (legacy)
            examples: Few-shot examples with 'text' and 'labels'/'true_labels' keys
            prompt: Task description - string (same for all) or list (per-text)
            return_hierarchical: If True, return hierarchical structure with all scores
            adapter_ids: Optional LoRA adapter id for all texts or one adapter id per text.
            images: Multi-modal decoder-kv only: per text, a list of images (paths, URLs or PIL images).
            audio: Multi-modal decoder-kv only: per text, a list of audio clips (paths, URLs or arrays).

        Returns:
            List of classification results or hierarchical dict structure.
        """
        original_labels = labels

        texts = self._normalize_texts(texts)
        media = {
            key: self._normalize_media(value, len(texts))
            for key, value in (("images", images), ("audio", audio))
            if value is not None
        }
        thresholds = self._normalize_thresholds(threshold, len(texts))
        classification_types = self._normalize_classification_types(classification_type, len(texts))
        adapter_ids = self._normalize_adapter_ids(adapter_ids, len(texts))

        if rac_examples:
            if len(texts) == 1 and not isinstance(rac_examples[0], list):
                texts = [retrieval_augmented_text(texts[0], rac_examples)]
            else:
                texts = [retrieval_augmented_text(text, ex) for text, ex in zip(texts, rac_examples)]

        processed_labels = self._process_labels(labels)

        if isinstance(processed_labels[0], str):
            same_labels = True
        else:
            same_labels = False

        results = []
        all_scores_list = []

        iterable = range(0, len(texts), batch_size)
        if self.progress_bar:
            iterable = tqdm(iterable)

        for idx in iterable:
            batch_texts = texts[idx : idx + batch_size]
            if not same_labels:
                batch_labels = processed_labels[idx : idx + batch_size]
            else:
                batch_labels = processed_labels

            batch_examples = self._get_batch_examples(examples, idx, len(batch_texts))
            batch_prompt = self._get_batch_prompt(prompt, idx, len(batch_texts))
            batch_adapter_ids = adapter_ids[idx : idx + len(batch_texts)] if adapter_ids is not None else None

            batch_media = {key: value[idx : idx + len(batch_texts)] for key, value in media.items()}

            tokenized_inputs = self.prepare_inputs(
                batch_texts, batch_labels, same_labels, examples=batch_examples, prompt=batch_prompt, **batch_media
            )
            max_num_classes = self._resolve_max_num_classes(batch_labels, same_labels)
            model_output = self.model(
                **tokenized_inputs,
                max_num_classes=max_num_classes,
                **self._adapter_kwargs(batch_adapter_ids),
            )
            logits = model_output.logits
            initial_logits = getattr(model_output, "uncalibrated_logits", None)

            for i in range(len(batch_texts)):
                global_idx = idx + i
                item_classification_type = classification_types[global_idx]
                item_threshold = thresholds[global_idx]

                if same_labels:
                    curr_labels = batch_labels
                else:
                    curr_labels = batch_labels[i]

                predictions, all_scores = self._postprocess_logits(
                    logits[i],
                    curr_labels,
                    item_classification_type,
                    item_threshold,
                    initial_logits=None if initial_logits is None else initial_logits[i],
                    return_logits=self.return_logits,
                )
                results.append(predictions)
                if return_hierarchical:
                    all_scores_list.append(all_scores)

        if return_hierarchical:
            hierarchical_results = []
            for i, (result, all_scores) in enumerate(zip(results, all_scores_list)):
                if same_labels:
                    orig_lbl = original_labels
                else:
                    orig_lbl = original_labels[i] if i < len(original_labels) else original_labels

                hierarchical_results.append(
                    build_hierarchical_output(result, orig_lbl, self.label_separator, all_scores)
                )
            return hierarchical_results

        return results


class UniEncoderZeroShotClassificationPipeline(BaseZeroShotClassificationPipeline):
    SUPPORTS_TASKS = True

    def __init__(
        self,
        model,
        tokenizer,
        max_classes=25,
        max_length=1024,
        classification_type="multi-label",
        device="cuda:0",
        progress_bar=True,
        label_separator: str = ".",
        multi_task: bool | None = None,
    ):
        super().__init__(
            model,
            tokenizer,
            max_classes,
            max_length,
            classification_type,
            device,
            progress_bar,
            label_separator,
            multi_task=multi_task,
        )

    def prepare_input(self, text, labels, examples=None, prompt=None):
        """
        Prepare input matching training format from data_processing.py:
        Order: Labels → SEP → Prompt → Text → Examples.
        """
        input_parts = []

        # 1. Add labels (one <<TASK>>description block per task for TaskLabels)
        input_parts.append(format_labels(labels, label_token=self.label_token, task_token=self.task_token))
        input_parts.append(self.sep_token)

        # 2. Add task description prompt
        if prompt:
            input_parts.append(prompt)

        # 3. Format examples to go after text
        examples_str = ""
        if examples:
            examples_str = self._format_examples_for_input(examples)

        if self.model.config.prompt_first:
            return "".join(input_parts) + text + examples_str
        else:
            return text + "".join(input_parts) + examples_str

    def prepare_inputs(self, texts, labels, same_labels=False, examples=None, prompt=None):
        inputs = []

        if same_labels:
            for i, text in enumerate(texts):
                text_examples = self._get_text_examples(examples, i)
                text_prompt = self._format_prompt(prompt, i)
                inputs.append(self.prepare_input(text, labels, text_examples, text_prompt))
        else:
            for i, (text, labels_) in enumerate(zip(texts, labels)):
                text_examples = self._get_text_examples(examples, i)
                text_prompt = self._format_prompt(prompt, i)
                inputs.append(self.prepare_input(text, labels_, text_examples, text_prompt))

        tokenized_inputs = self.tokenizer(
            inputs, truncation=True, max_length=self.max_length, padding="longest", return_tensors="pt"
        ).to(self.device)

        return tokenized_inputs


class EncoderDecoderZeroShotClassificationPipeline(BaseZeroShotClassificationPipeline):
    SUPPORTS_TASKS = True

    def __init__(
        self,
        model,
        tokenizer,
        max_classes=25,
        max_length=1024,
        classification_type="multi-label",
        device="cuda:0",
        progress_bar=True,
        label_separator: str = ".",
        multi_task: bool | None = None,
    ):
        super().__init__(
            model,
            tokenizer,
            max_classes,
            max_length,
            classification_type,
            device,
            progress_bar,
            label_separator,
            multi_task=multi_task,
        )

    def prepare_labels_prompt(self, labels, prompt=None):
        """Match training format: Labels → SEP → Prompt."""
        input_parts = [format_labels(labels, label_token=self.label_token, task_token=self.task_token)]
        input_parts.append(self.sep_token)

        if prompt:
            input_parts.append(prompt)

        return "".join(input_parts)

    def prepare_inputs(self, texts, labels, same_labels=False, examples=None, prompt=None):
        prompts = []
        processed_texts = []

        if same_labels:
            for i, text in enumerate(texts):
                text_examples = self._get_text_examples(examples, i)
                text_prompt = self._format_prompt(prompt, i)
                prompts.append(self.prepare_labels_prompt(labels, text_prompt))
                examples_str = self._format_examples_for_input(text_examples) if text_examples else ""
                processed_texts.append(text + examples_str)
        else:
            for i, labels_ in enumerate(labels):
                text_examples = self._get_text_examples(examples, i)
                text_prompt = self._format_prompt(prompt, i)
                prompts.append(self.prepare_labels_prompt(labels_, text_prompt))
                examples_str = self._format_examples_for_input(text_examples) if text_examples else ""
                processed_texts.append(texts[i] + examples_str)

        tokenized_inputs = self.tokenizer(
            processed_texts, truncation=True, max_length=self.max_length, padding="longest", return_tensors="pt"
        ).to(self.device)

        tokenized_classes = self.tokenizer(
            prompts, max_length=self.max_length, truncation=True, padding="longest", return_tensors="pt"
        ).to(self.device)

        tokenized_inputs["class_input_ids"] = tokenized_classes["input_ids"]
        tokenized_inputs["class_attention_mask"] = tokenized_classes["attention_mask"]

        return tokenized_inputs


class BiEncoderZeroShotClassificationPipeline(BaseZeroShotClassificationPipeline):
    def __init__(
        self,
        model,
        tokenizer,
        max_classes=25,
        max_length=1024,
        classification_type="multi-label",
        device="cuda:0",
        progress_bar=True,
        label_separator: str = ".",
        multi_task: bool | None = None,
    ):
        super().__init__(
            model,
            tokenizer,
            max_classes,
            max_length,
            classification_type,
            device,
            progress_bar,
            label_separator,
            multi_task=multi_task,
        )
        self.labels_tokenizer = AutoTokenizer.from_pretrained(model.config.label_model_name)

    def prepare_input(self, text, labels, examples=None, prompt=None):
        input_parts = []

        if prompt:
            input_parts.append(prompt)
            input_parts.append(" ")

        for _label in labels:
            input_parts.append(self.label_token)
        input_parts.append(self.sep_token)

        examples_str = ""
        if examples:
            examples_str = self._format_examples_for_input(examples)

        if self.model.config.prompt_first:
            return "".join(input_parts) + text + examples_str
        else:
            return text + "".join(input_parts) + examples_str

    def prepare_inputs(self, texts, labels, same_labels=False, examples=None, prompt=None):
        if self.model.config.architecture_type == "bi-encoder-fused":
            inputs = []
            if same_labels:
                for i, text in enumerate(texts):
                    text_examples = self._get_text_examples(examples, i)
                    text_prompt = self._format_prompt(prompt, i)
                    inputs.append(self.prepare_input(text, labels, text_examples, text_prompt))
            else:
                for i, (text, labels_) in enumerate(zip(texts, labels)):
                    text_examples = self._get_text_examples(examples, i)
                    text_prompt = self._format_prompt(prompt, i)
                    inputs.append(self.prepare_input(text, labels_, text_examples, text_prompt))
        else:
            inputs = []
            for i, text in enumerate(texts):
                text_prompt = self._format_prompt(prompt, i)
                if text_prompt:
                    inputs.append(f"{text_prompt} {text}")
                else:
                    inputs.append(text)

        if same_labels:
            tokenized_inputs = self.tokenizer(
                inputs, truncation=True, max_length=self.max_length, padding="longest", return_tensors="pt"
            ).to(self.device)

            tokenized_labels = self.labels_tokenizer(
                labels, truncation=True, max_length=self.max_length, padding="longest", return_tensors="pt"
            ).to(self.device)

            tokenized_inputs["class_input_ids"] = tokenized_labels["input_ids"].expand(len(texts), -1, -1)
            tokenized_inputs["class_attention_mask"] = tokenized_labels["attention_mask"].expand(len(texts), -1, -1)

            labels_mask = [[1 for _ in range(len(labels))] for _ in range(len(texts))]
            tokenized_inputs["labels_mask"] = torch.tensor(labels_mask).to(self.device)
        else:
            tokenized_inputs = self.tokenizer(
                inputs, truncation=True, max_length=self.max_length, padding="longest", return_tensors="pt"
            ).to(self.device)

            class_input_ids = []
            class_attention_mask = []

            for labels_set in labels:
                tokenized_labels = self.labels_tokenizer(
                    labels_set, truncation=True, max_length=self.max_length, padding="max_length", return_tensors="pt"
                ).to(self.device)
                class_input_ids.append(tokenized_labels["input_ids"])
                class_attention_mask.append(tokenized_labels["attention_mask"])

            tokenized_inputs["class_input_ids"] = torch.stack(class_input_ids)
            tokenized_inputs["class_attention_mask"] = torch.stack(class_attention_mask)

            labels_mask = [[1 for _ in range(len(labels[j]))] for j in range(len(texts))]
            tokenized_inputs["labels_mask"] = torch.tensor(labels_mask).to(self.device)
        return tokenized_inputs


class DecoderKVZeroShotClassificationPipeline(BaseZeroShotClassificationPipeline):
    """Classic (non-streaming) pipeline for decoder-kv architecture.

    Formats input as: [prompt][examples<<SEP>>]text<<SEP>>label1<<LABEL>>...<<SEP>>
    Runs a single batched forward pass per batch — no KV cache reuse.
    """

    SUPPORTS_TASKS = True

    def prepare_input(self, text: str, labels: list[str], examples=None, prompt: str | None = None) -> str:
        examples_text = self._format_examples_for_input(examples) if examples else ""
        return format_decoder_kv_sequence(
            text,
            labels,
            prompt=prompt or "",
            examples=examples_text,
            label_token=self.label_token,
            sep_token=self.sep_token,
            task_token=self.task_token,
        )

    def _build_context_and_labels(self, texts, labels, same_labels, examples, prompt):
        contexts = []
        label_sequences = []
        for i, text in enumerate(texts):
            item_labels = labels if same_labels else labels[i]
            examples_text = self._format_examples_for_input(self._get_text_examples(examples, i))
            text_prompt = self._format_prompt(prompt, i) or ""
            contexts.append(format_decoder_kv_context(text, text_prompt, examples_text))
            label_sequences.append(
                format_decoder_kv_labels(
                    item_labels, label_token=self.label_token, sep_token=self.sep_token, task_token=self.task_token
                )
            )
        return contexts, label_sequences

    def prepare_inputs(self, texts, labels, same_labels=False, examples=None, prompt=None, images=None, audio=None):
        tokenizer = get_tokenizer(self.tokenizer)
        contexts, label_sequences = self._build_context_and_labels(texts, labels, same_labels, examples, prompt)

        label_token_ids = tokenizer(label_sequences, add_special_tokens=False)["input_ids"]

        if images is not None or audio is not None:
            return self._prepare_multimodal_inputs(
                texts, labels, same_labels, examples, prompt, label_token_ids, images, audio
            )

        input_ids_list = []
        for context, label_ids in zip(contexts, label_token_ids, strict=True):
            context_budget = max(1, self.max_length - len(label_ids))
            context_ids = tokenizer(
                context,
                truncation=True,
                max_length=context_budget,
                add_special_tokens=False,
            )["input_ids"]
            input_ids_list.append(context_ids + label_ids)

        return self._pad_inputs({"input_ids": input_ids_list})

    def _prepare_multimodal_inputs(self, texts, labels, same_labels, examples, prompt, label_token_ids, images, audio):
        """Process [prompt][examples]<media>text with the processor and append the label section ids."""
        if not is_processor(self.tokenizer):
            raise ValueError("images / audio require building the pipeline with the model's processor (AutoProcessor).")

        sequences = {"input_ids": [], "mm_token_type_ids": []}
        samples = []
        for i, (text, label_ids) in enumerate(zip(texts, label_token_ids, strict=True)):
            examples_text = self._format_examples_for_input(self._get_text_examples(examples, i))
            text_prompt = self._format_prompt(prompt, i) or ""
            sample = process_multimodal_with_budget(
                self.tokenizer,
                lambda text, media, text_prompt=text_prompt, examples_text=examples_text: format_decoder_kv_context(
                    text, text_prompt, examples_text, media
                ),
                text,
                images[i] if images else [],
                audio[i] if audio else [],
                self.max_length,
                reserved=len(label_ids),
            )
            context_ids = sample["input_ids"].tolist()
            mm_token_type_ids = sample.get("mm_token_type_ids")
            mm_token_type_ids = [0] * len(context_ids) if mm_token_type_ids is None else mm_token_type_ids.tolist()
            sequences["input_ids"].append(context_ids + label_ids)
            sequences["mm_token_type_ids"].append(mm_token_type_ids + [0] * len(label_ids))
            samples.append(sample)

        inputs = self._pad_inputs(sequences)
        inputs.update({key: value.to(self.device) for key, value in collate_media(samples).items()})
        return inputs

    def _pad_inputs(self, sequences: dict) -> dict:
        """Right-pad id sequences (the model locates the label section from the attention mask's length)."""
        tokenizer = get_tokenizer(self.tokenizer)
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id or 0

        input_ids_list = sequences["input_ids"]
        max_len = max(len(ids) for ids in input_ids_list)
        inputs = {
            "input_ids": [ids + [pad_token_id] * (max_len - len(ids)) for ids in input_ids_list],
            "attention_mask": [[1] * len(ids) + [0] * (max_len - len(ids)) for ids in input_ids_list],
        }
        for key, values in sequences.items():
            if key != "input_ids":
                inputs[key] = [ids + [0] * (max_len - len(ids)) for ids in values]
        return {key: torch.tensor(value, device=self.device) for key, value in inputs.items()}


class ZeroShotClassificationPipeline:
    """
    Main pipeline class for zero-shot classification with GLiClass models.

    Supports:
    - Hierarchical labels with dot notation (e.g., {"sentiment": ["positive", "negative"]})
    - Few-shot examples with <<EXAMPLE>> token
    - Task description prompts
    - Hierarchical output format matching input structure

    Example usage:

    ```python
    from gliclass import ZeroShotClassificationPipeline

    pipeline = ZeroShotClassificationPipeline(model, tokenizer)

    # === Hierarchical Labels for Review Classification ===
    hierarchical_labels = {
        "sentiment": ["positive", "negative", "neutral"],
        "topic": ["product", "service", "shipping"],
    }

    # Basic classification
    results = pipeline("The product quality is amazing but delivery was slow", hierarchical_labels)
    # Results: [
    #     {'label': 'sentiment.positive', 'score': 0.89},
    #     {'label': 'topic.product', 'score': 0.92},
    #     {'label': 'topic.shipping', 'score': 0.76}
    # ]

    # === With Task Description Prompt ===
    results = pipeline(
        "The product quality is amazing but delivery was slow",
        hierarchical_labels,
        prompt="Classify this customer review by sentiment and topic:",
    )

    # === With Few-Shot Examples (uses <<EXAMPLE>> token) ===
    examples = [
        {"text": "Love this item, great quality!", "labels": ["sentiment.positive", "topic.product"]},
        {"text": "Customer support was unhelpful and rude", "labels": ["sentiment.negative", "topic.service"]},
        {"text": "Package arrived damaged after 2 weeks", "labels": ["sentiment.negative", "topic.shipping"]},
    ]

    results = pipeline(
        "Fast delivery and the item works perfectly!",
        hierarchical_labels,
        examples=examples,
        prompt="Classify customer feedback:",
    )

    # === Hierarchical Output (matches input structure) ===
    results = pipeline(
        "The product quality is amazing but delivery was slow", hierarchical_labels, return_hierarchical=True
    )
    # Returns:
    # {
    #     "sentiment": {
    #         "positive": 0.89,
    #         "negative": 0.05,
    #         "neutral": 0.12
    #     },
    #     "topic": {
    #         "product": 0.92,
    #         "service": 0.15,
    #         "shipping": 0.76
    #     }
    # }

    # === Per-Text Prompts ===
    results = pipeline(
        ["Electronics review text", "Clothing review text"],
        hierarchical_labels,
        prompt=["Analyze this electronics review:", "Analyze this clothing review:"],
    )
    ```
    """

    def __init__(
        self,
        model,
        tokenizer,
        max_classes: int = 25,
        max_length: int = 1024,
        classification_type: str = "multi-label",
        device: str = "cuda:0",
        progress_bar: bool = True,
        label_separator: str = ".",
        multi_task: bool | None = None,
    ):
        """
        Initialize the classification pipeline.

        Args:
            model: GLiClass model or path to model
            tokenizer: Tokenizer or path to tokenizer
            max_classes: Maximum number of classes to process
            max_length: Maximum sequence length
            classification_type: 'single-label' or 'multi-label'
            device: Device to run inference on
            progress_bar: Whether to show progress bar
            label_separator: Separator for hierarchical label notation (default: ".")
            multi_task: Run a labels dict as several tasks in one sequence: every top-level key is a
                task description followed by its labels, and single-label decisions are made per task.
                None (default): on when the checkpoint was trained with the <<TASK>> token.
        """
        if isinstance(model, str):
            model = GLiClassBiEncoder.from_pretrained(model)

        self.label_separator = label_separator

        if model.config.architecture_type == "uni-encoder":
            self.pipe = UniEncoderZeroShotClassificationPipeline(
                model,
                tokenizer,
                max_classes,
                max_length,
                classification_type,
                device,
                progress_bar,
                label_separator,
                multi_task=multi_task,
            )
        elif model.config.architecture_type in {"encoder-decoder", "encoder-decoder-cls"}:
            self.pipe = EncoderDecoderZeroShotClassificationPipeline(
                model,
                tokenizer,
                max_classes,
                max_length,
                classification_type,
                device,
                progress_bar,
                label_separator,
                multi_task=multi_task,
            )
        elif model.config.architecture_type in {"bi-encoder", "bi-encoder-fused"}:
            self.pipe = BiEncoderZeroShotClassificationPipeline(
                model,
                tokenizer,
                max_classes,
                max_length,
                classification_type,
                device,
                progress_bar,
                label_separator,
                multi_task=multi_task,
            )
        elif model.config.architecture_type == "decoder-kv":
            self.pipe = DecoderKVZeroShotClassificationPipeline(
                model,
                tokenizer,
                max_classes,
                max_length,
                classification_type,
                device,
                progress_bar,
                label_separator,
                multi_task=multi_task,
            )
        else:
            raise NotImplementedError("This architecture is not implemented")

    @property
    def multi_task(self) -> bool:
        """Whether labels dicts run as tasks in one sequence."""
        return self.pipe.multi_task

    def flatten_labels(self, labels: List[str] | Dict[str, Any]) -> List[str]:
        """
        Flatten hierarchical labels to dot notation.

        Example:
            >>> pipeline.flatten_labels(
            ...     {"sentiment": ["positive", "negative", "neutral"], "topic": ["product", "service", "shipping"]}
            ... )
            ["sentiment.positive", "sentiment.negative", "sentiment.neutral",
             "topic.product", "topic.service", "topic.shipping"]
        """
        return flatten_hierarchical_labels(labels, separator=self.label_separator)

    def get_embeddings(self, *args, **kwargs):
        """Get embeddings for texts and labels."""
        return self.pipe.get_embeddings(*args, **kwargs)

    def __call__(
        self,
        texts: str | List[str],
        labels: List[str] | Dict[str, Any] | List[List[str]] | List[Dict[str, Any]],
        threshold: float | List[float] = 0.5,
        batch_size: int = 8,
        classification_type: str | List[str] | None = None,
        rac_examples: List | None = None,
        examples: List[Dict[str, Any]] | None = None,
        prompt: str | List[str] | None = None,
        return_hierarchical: bool = False,
        adapter_ids: str | List[str] | None = None,
        images: List | None = None,
        audio: List | None = None,
    ):
        """
        Perform zero-shot classification.

        Args:
            texts: Single text or list of texts to classify
            labels: Labels - flat list or hierarchical dict
                Examples:
                - ["positive", "negative"] - flat labels
                - {"sentiment": ["positive", "negative"], "topic": ["product", "service"]}
            threshold: Classification threshold for multi-label, either one
                value for all texts or one value per text
            batch_size: Batch size for processing
            classification_type: Override classification mode globally or per text.
                If None, uses the pipeline's configured classification_type
            rac_examples: Retrieval augmented examples (legacy)
            examples: Few-shot examples, each with 'text' and 'labels' keys
            prompt: Task description - string or list of strings (per-text)
            return_hierarchical: If True, return structure matching input labels
            adapter_ids: Optional LoRA adapter id for all texts or one adapter id per text.
            images: Multi-modal decoder-kv only: per text, a list of images (paths, URLs or PIL images).
            audio: Multi-modal decoder-kv only: per text, a list of audio clips (paths, URLs or arrays).

        Returns:
            List of predictions (flat) or hierarchical dicts with all scores
        """
        media = {key: value for key, value in (("images", images), ("audio", audio)) if value is not None}
        return self.pipe(
            texts,
            labels,
            threshold=threshold,
            batch_size=batch_size,
            classification_type=classification_type,
            rac_examples=rac_examples,
            examples=examples,
            prompt=prompt,
            return_hierarchical=return_hierarchical,
            adapter_ids=adapter_ids,
            **media,
        )


class ZeroShotClassificationWithChunkingPipeline(BaseZeroShotClassificationPipeline):
    """Pipeline with long text chunking support."""

    def __init__(
        self,
        model,
        tokenizer,
        max_classes: int = 25,
        max_length: int = 1024,
        classification_type: str = "multi-label",
        device: str = "cuda:0",
        progress_bar: bool = True,
        text_chunk_size: int = 8192,
        text_chunk_overlap: int = 256,
        labels_chunk_size: int = 8,
        label_separator: str = ".",
    ):
        if isinstance(model, str):
            model = GLiClassModel.from_pretrained(model)
        super().__init__(
            model, tokenizer, max_classes, max_length, classification_type, device, progress_bar, label_separator
        )

        self.text_chunk_size = text_chunk_size
        self.text_chunk_overlap = text_chunk_overlap
        self.labels_chunk_size = labels_chunk_size

    def chunk_text(self, text, chunk_size=None, overlap=None):
        """Split text into overlapping chunks."""
        if chunk_size is None:
            chunk_size = self.text_chunk_size
        if overlap is None:
            overlap = self.text_chunk_overlap

        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk)

            if end >= len(text):
                break

            start = end - overlap

        return chunks

    def prepare_input(self, text, labels, examples=None, prompt=None):
        """
        Prepare input matching training format from data_processing.py:
        Order: Labels → SEP → Prompt → Text → Examples.
        """
        input_parts = []

        # 1. Add labels
        for label in labels:
            label_tag = f"{self.label_token}{label}"
            input_parts.append(label_tag)
        input_parts.append(self.sep_token)

        # 2. Add task description prompt
        if prompt:
            input_parts.append(prompt)

        # 3. Format examples to go after text
        examples_str = ""
        if examples:
            examples_str = self._format_examples_for_input(examples)

        if self.model.config.prompt_first:
            return "".join(input_parts) + text + examples_str
        else:
            return text + "".join(input_parts) + examples_str

    def prepare_inputs(self, texts, labels, same_labels=False, examples=None, prompt=None):
        inputs = []

        if same_labels:
            for i, text in enumerate(texts):
                text_examples = self._get_text_examples(examples, i)
                text_prompt = self._format_prompt(prompt, i)
                inputs.append(self.prepare_input(text, labels, text_examples, text_prompt))
        else:
            for i, (text, labels_) in enumerate(zip(texts, labels)):
                text_examples = self._get_text_examples(examples, i)
                text_prompt = self._format_prompt(prompt, i)
                inputs.append(self.prepare_input(text, labels_, text_examples, text_prompt))

        tokenized_inputs = self.tokenizer(
            inputs, truncation=True, max_length=self.max_length, padding="longest", return_tensors="pt"
        ).to(self.device)
        return tokenized_inputs

    def aggregate_chunk_scores(self, chunk_scores: List[Dict[str, float]], labels: List[str]) -> Dict[str, float]:
        """Aggregate scores across text chunks using max pooling."""
        aggregated = dict.fromkeys(labels, 0.0)

        for scores in chunk_scores:
            for label, score in scores.items():
                aggregated[label] = max(aggregated[label], score)

        return aggregated

    @torch.no_grad()
    def process_single_text(self, text, labels, threshold=0.5, examples=None, prompt=None):
        """Process a single long text through chunks."""
        text_chunks = self.chunk_text(text)

        all_chunk_scores = []

        for text_chunk in text_chunks:
            chunk_logits = []
            all_labels = []

            for labels_idx in range(0, len(labels), self.labels_chunk_size):
                curr_labels = labels[labels_idx : labels_idx + self.labels_chunk_size]
                if labels_idx == 0:
                    all_labels = []
                all_labels.extend(curr_labels)

                tokenized_inputs = self.prepare_inputs(
                    [text_chunk], curr_labels, same_labels=True, examples=examples, prompt=prompt
                )
                max_num_classes = self._resolve_max_num_classes(curr_labels, same_labels=True)
                model_output = self.model(**tokenized_inputs, max_num_classes=max_num_classes)
                logits = model_output.logits

                chunk_logits.extend(logits[0][: len(curr_labels)].tolist())

            text_logits = torch.tensor(chunk_logits)

            if self.classification_type == "single-label":
                scores = torch.softmax(text_logits, dim=-1)
            else:
                scores = torch.sigmoid(text_logits)

            chunk_score_dict = {label: scores[i].item() for i, label in enumerate(all_labels)}
            all_chunk_scores.append(chunk_score_dict)

        aggregated_scores = self.aggregate_chunk_scores(all_chunk_scores, labels)

        if self.classification_type == "single-label":
            total = sum(aggregated_scores.values())
            if total > 0:
                aggregated_scores = {k: v / total for k, v in aggregated_scores.items()}

            best_label = max(aggregated_scores, key=aggregated_scores.get)
            return [{"label": best_label, "score": aggregated_scores[best_label]}], aggregated_scores

        else:
            text_results = []
            for label, score in aggregated_scores.items():
                if score >= threshold:
                    text_results.append({"label": label, "score": score})
            text_results.sort(key=lambda x: x["score"], reverse=True)
            return text_results, aggregated_scores

    @torch.no_grad()
    def __call__(
        self,
        texts,
        labels,
        threshold=0.5,
        batch_size=8,
        labels_chunk_size=None,
        text_chunk_size=None,
        text_chunk_overlap=None,
        rac_examples=None,
        examples=None,
        prompt=None,
        return_hierarchical: bool = False,
    ):
        """Classification with chunking for long texts."""
        original_labels = labels

        if labels_chunk_size is not None:
            self.labels_chunk_size = labels_chunk_size
        if text_chunk_size is not None:
            self.text_chunk_size = text_chunk_size
        if text_chunk_overlap is not None:
            self.text_chunk_overlap = text_chunk_overlap

        if isinstance(texts, str):
            if rac_examples:
                texts = retrieval_augmented_text(texts, rac_examples)
            texts = [texts]
        elif rac_examples:
            texts = [retrieval_augmented_text(text, ex) for text, ex in zip(texts, rac_examples)]

        labels = self._process_labels(labels)

        short_texts, short_indices = [], []
        long_texts, long_indices = [], []

        for i, text in enumerate(texts):
            if len(text) <= self.text_chunk_size:
                short_texts.append(text)
                short_indices.append(i)
            else:
                long_texts.append(text)
                long_indices.append(i)

        results = [None] * len(texts)
        all_scores_list = [None] * len(texts)

        if short_texts:
            iterable = range(0, len(short_texts), batch_size)
            if self.progress_bar:
                iterable = tqdm(iterable, desc="Processing short texts")

            for idx in iterable:
                batch_texts = short_texts[idx : idx + batch_size]
                batch_indices = short_indices[idx : idx + batch_size]

                all_logits = [[] for _ in range(len(batch_texts))]
                all_labels = []

                for labels_idx in range(0, len(labels), self.labels_chunk_size):
                    curr_labels = labels[labels_idx : labels_idx + self.labels_chunk_size]
                    if labels_idx == 0:
                        all_labels = []
                    all_labels.extend(curr_labels)

                    batch_prompt = self._get_batch_prompt(prompt, idx, len(batch_texts))
                    tokenized_inputs = self.prepare_inputs(
                        batch_texts, curr_labels, same_labels=True, examples=examples, prompt=batch_prompt
                    )
                    max_num_classes = self._resolve_max_num_classes(curr_labels, same_labels=True)
                    model_output = self.model(**tokenized_inputs, max_num_classes=max_num_classes)
                    logits = model_output.logits

                    for i in range(len(batch_texts)):
                        all_logits[i].extend(logits[i][: len(curr_labels)].tolist())

                for i, orig_idx in enumerate(batch_indices):
                    text_logits = torch.tensor(all_logits[i])

                    if self.classification_type == "single-label":
                        score = torch.softmax(text_logits, dim=-1)
                        pred_idx = torch.argmax(score).item()
                        pred_label = all_labels[pred_idx]
                        results[orig_idx] = [{"label": pred_label, "score": score[pred_idx].item()}]
                        all_scores_list[orig_idx] = {all_labels[j]: score[j].item() for j in range(len(all_labels))}

                    elif self.classification_type == "multi-label":
                        probs = torch.sigmoid(text_logits)
                        text_results = []
                        all_scores_list[orig_idx] = {all_labels[j]: probs[j].item() for j in range(len(all_labels))}
                        for j, prob in enumerate(probs):
                            score_val = prob.item()
                            if score_val >= threshold:
                                text_results.append({"label": all_labels[j], "score": score_val})
                        text_results.sort(key=lambda x: x["score"], reverse=True)
                        results[orig_idx] = text_results

        if long_texts:
            iterable = range(len(long_texts))
            if self.progress_bar:
                iterable = tqdm(iterable, desc="Processing long texts")

            for i in iterable:
                text = long_texts[i]
                orig_idx = long_indices[i]
                text_prompt = self._format_prompt(prompt, orig_idx)
                text_results, all_scores = self.process_single_text(
                    text, labels, threshold, examples=examples, prompt=text_prompt
                )
                results[orig_idx] = text_results
                all_scores_list[orig_idx] = all_scores

        if return_hierarchical:
            hierarchical_results = []
            for result, all_scores in zip(results, all_scores_list):
                hierarchical_results.append(
                    build_hierarchical_output(result, original_labels, self.label_separator, all_scores)
                )
            return hierarchical_results

        return results


# Utility functions


def parse_hierarchical_prediction(prediction: str, separator: str = ".") -> Dict[str, Any]:
    """Parse dot-notation prediction into hierarchy levels."""
    parts = prediction.split(separator)
    result = {"full": prediction}
    for i, part in enumerate(parts):
        result[f"level_{i}"] = part
    return result


def group_predictions_by_hierarchy(
    predictions: List[Dict[str, Any]], separator: str = "."
) -> Dict[str, List[Dict[str, Any]]]:
    """Group predictions by top-level category."""
    grouped = {}
    for pred in predictions:
        label = pred["label"]
        parts = label.split(separator)
        top_level = parts[0] if parts else label

        if top_level not in grouped:
            grouped[top_level] = []
        grouped[top_level].append(pred)

    for key in grouped:
        grouped[key].sort(key=lambda x: x["score"], reverse=True)

    return grouped


def get_best_per_category(predictions: List[Dict[str, Any]], separator: str = ".") -> Dict[str, Dict[str, Any]]:
    """Get best prediction per top-level category."""
    grouped = group_predictions_by_hierarchy(predictions, separator)
    return {category: preds[0] for category, preds in grouped.items() if preds}
