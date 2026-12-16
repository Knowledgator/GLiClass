import copy
import random
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from .multimodal import MEDIA_KEYS, is_processor, collate_media, get_tokenizer, process_multimodal_with_budget
from .loss_functions import DEFAULT_LOSS, LOSS_TYPE_IDS, normalize_loss_type

TASK_TOKEN = "<<TASK>>"


@dataclass
class LabelTask:
    """One classification task of a multi-task prompt: a description and the labels the model sees."""

    description: str
    labels: list[str]
    classification_type: str | None = None  # None: the classification type of the call
    threshold: float | None = None  # None: the threshold of the call


class TaskLabels(list):
    """Labels of a multi-task prompt.

    The list itself holds one output name per label, in prompt order (all labels of the first task, then
    the second, ...), so everything that works with a flat label list keeps working. ``tasks`` says how the
    labels are grouped and what the model is shown.
    """

    def __init__(self, tasks, names=None):
        tasks = list(tasks)
        shown = [label for task in tasks for label in task.labels]
        super().__init__(shown if names is None else names)
        if len(self) != len(shown):
            raise ValueError(f"{len(self)} label names were given for {len(shown)} task labels")
        self.tasks = tasks

    def slices(self):
        """(task, start, end) for every task; ``self[start:end]`` are the names of its labels."""
        start = 0
        for task in self.tasks:
            yield task, start, start + len(task.labels)
            start += len(task.labels)


def format_labels(
    labels: list[str],
    *,
    label_token: str = "<<LABEL>>",
    task_token: str = TASK_TOKEN,
    label_token_first: bool = True,
) -> str:
    """Format the labels of one prompt; ``TaskLabels`` become one block per task.

    label_token_first (encoder layouts): <<TASK>>description<<LABEL>>label1<<LABEL>>label2<<TASK>>...
    otherwise (decoder-kv, causal):      description<<TASK>>label1<<LABEL>>label2<<LABEL>>description<<TASK>>...

    A label belongs to the last <<TASK>> before it. Plain label lists have no <<TASK>> block.
    """
    tasks = getattr(labels, "tasks", None)
    if tasks is None:
        tasks = [LabelTask("", list(labels))]
        task_token = ""
    parts = []
    for task in tasks:
        description = str(task.description or "")
        parts.append(f"{task_token}{description}" if label_token_first else f"{description}{task_token}")
        for label in task.labels:
            parts.append(f"{label_token}{label!s}" if label_token_first else f"{label!s}{label_token}")
    return "".join(parts)


def format_decoder_kv_context(text: str, prompt: str = "", examples: str = "", media: str = "") -> str:
    """Format the persistent context portion of a decoder-KV sequence.

    media: image / audio placeholder tokens (see gliclass.multimodal.format_media_prefix), placed before the text.
    """
    return f"{prompt}{examples}{media}{text}"


def format_decoder_kv_labels(
    labels: list[str],
    *,
    label_token: str = "<<LABEL>>",
    sep_token: str = "<<SEP>>",
    task_token: str = TASK_TOKEN,
) -> str:
    """Format the transient label portion of a decoder-KV sequence (``TaskLabels``: one block per task)."""
    body = format_labels(labels, label_token=label_token, task_token=task_token, label_token_first=False)
    return f"{sep_token}{body}{sep_token}"


def format_decoder_kv_sequence(
    text: str,
    labels: list[str],
    *,
    prompt: str = "",
    examples: str = "",
    label_token: str = "<<LABEL>>",
    sep_token: str = "<<SEP>>",
    media: str = "",
    task_token: str = TASK_TOKEN,
) -> str:
    """Format a complete decoder-KV sequence for training or classic inference."""
    return format_decoder_kv_context(text, prompt, examples, media) + format_decoder_kv_labels(
        labels,
        label_token=label_token,
        sep_token=sep_token,
        task_token=task_token,
    )


TASK_TYPE_KEYS = ("classification_type", "task_type")
TASK_TYPE_ALIASES = {"single": "single-label", "multi": "multi-label"}


def normalize_task_type(task_type) -> str:
    """Canonical task type: lower case with '-' (so 'single_label' and 'Single-Label' are 'single-label')."""
    key = str(task_type).strip().lower().replace("_", "-")
    return TASK_TYPE_ALIASES.get(key, key)


def record_labels(example) -> list[str]:
    """Every label of a training record: its ``all_labels``, or those of all its ``tasks``."""
    if "tasks" in example:
        return [label for task in example["tasks"] for label in task.get("all_labels", [])]
    return example.get("all_labels", [])


@dataclass
class AugmentationConfig:
    """Configuration for data augmentation."""

    enabled: bool = True

    # Probability for each augmentation type
    random_label_removal_prob: float = 0.15
    random_label_addition_prob: float = 0.10
    random_text_addition_prob: float = 0.05
    random_add_description_prob: float = 0.25
    random_add_synonyms_prob: float = 0.1
    random_add_examples_prob: float = 0.25
    max_num_examples: int = 5

    # Multi-task prompts (need a model with the <<TASK>> token); off by default.
    # A flat record becomes a one-task record: its prompt is the task description.
    random_task_format_prob: float = 0.0
    # Task records get up to max_added_tasks more tasks: the label sets (and prompts) of other
    # records that share no label with them, with every label negative.
    random_add_tasks_prob: float = 0.0
    max_added_tasks: int = 2
    # Added tasks (descriptions + labels) may add at most this many characters to a record; None = no limit.
    # Without a limit a short record can grow to max_length, which breaks length-grouped batching.
    max_added_task_chars: int | None = None
    # A task loses its description.
    random_task_description_removal_prob: float = 0.0


class DataAugmenter:
    def __init__(self, config, examples, labels, label2description=None):
        self.config = config
        self.examples = examples
        self.labels = sorted(labels)
        self.max_examples = self.config.max_num_examples
        self.label2description = label2description or {}

    def remove_labels(self, true_labels, all_labels):
        if len(all_labels) <= 1:
            return true_labels, all_labels
        k = random.randint(1, len(all_labels))
        all_labels = random.sample(all_labels, k=k)
        true_labels = [lbl for lbl in true_labels if lbl in all_labels]
        return true_labels, all_labels

    def add_random_labels(self, all_labels):
        if not self.labels:
            return all_labels
        num_add = len(all_labels) + 1
        k = random.randint(1, min(num_add, len(self.labels)))
        add_labels = random.sample(self.labels, k=k)
        all_labels.extend(add_labels)
        return all_labels

    def add_random_text(self, text, all_labels):
        if not self.examples:
            return text
        example = random.sample(self.examples, k=1)[0]
        curr_labels = record_labels(example)
        joint_labels = set(all_labels) & set(curr_labels)
        if len(joint_labels):
            return text
        else:
            if random.randint(0, 1):
                text = example["text"] + " " + text
            else:
                text = text + " " + example["text"]
            return text

    def add_random_synonyms(self, all_labels):
        """Replace some labels with their synonyms if available."""
        if not self.label2description:
            return all_labels

        augmented_labels = []
        for label in all_labels:
            if label in self.label2description:
                label_info = self.label2description[label]
                synonyms = label_info.get("synonyms", [])

                if synonyms and random.random() < 0.5:
                    augmented_labels.append(random.choice(synonyms))
                else:
                    augmented_labels.append(label)
            else:
                augmented_labels.append(label)

        return augmented_labels

    def add_random_descriptions(self, item):
        """Add descriptions to labels in the text or metadata."""
        if not self.label2description or not item["all_labels"]:
            return item

        max_labels = min(3, len(item["all_labels"]))
        labels_to_describe = random.sample(item["all_labels"], k=random.randint(1, max_labels))

        descriptions = []
        for label in labels_to_describe:
            if label in self.label2description:
                label_info = self.label2description[label]
                desc_list = label_info.get("descriptions", [])
                if desc_list:
                    descriptions.append(f"{label}: {random.choice(desc_list)}")

        if descriptions:
            desc_text = " ".join(descriptions)
            if random.random() < 0.5:
                item["text"] = desc_text + " " + item["text"]
            else:
                item["text"] = item["text"] + " " + desc_text

        return item

    def add_random_examples(self, item):
        """Add example texts with similar labels."""
        if not item["all_labels"]:
            return item

        candidate_examples = item.get("examples", [])

        item_label_set = set(item["all_labels"])

        if not candidate_examples:
            for example in self.examples:
                example_label_set = set(example.get("true_labels", ()))
                example_text = example["text"]

                overlap = item_label_set & example_label_set

                # Only consider examples with at least one overlapping label
                if overlap:
                    candidate_examples.append({"text": example_text, "labels": list(example_label_set)})

        if not candidate_examples:
            return item

        # Sort by overlap and select top examples
        random.shuffle(candidate_examples)
        top_candidates = candidate_examples[: self.max_examples]

        num_examples = random.randint(1, min(2, len(top_candidates)))
        selected_examples = random.sample(top_candidates, k=num_examples)

        item["examples"] = selected_examples

        return item

    def to_task_item(self, item):
        """A flat record as a one-task record; its prompt becomes the task description."""
        item = dict(item)
        task = {
            "description": item.pop("prompt", ""),
            "all_labels": item.pop("all_labels"),
            "true_labels": item.pop("true_labels"),
        }
        item["tasks"] = [task]
        return item

    def add_random_tasks(self, item):
        """Add the label sets of other records as extra tasks whose labels are all negative.

        Only label sets that share no label with the record are used, so a negative is never a label
        the text was annotated with.
        """
        if not self.examples:
            return item
        used = set(record_labels(item))
        budget = self.config.max_added_task_chars
        for _ in range(random.randint(1, max(1, self.config.max_added_tasks))):
            source = random.choice(self.examples)
            if "tasks" in source:
                if not source["tasks"]:
                    continue
                source = random.choice(source["tasks"])
                description = source.get("description", source.get("prompt", ""))
            else:
                description = source.get("prompt", "")
            labels = list(dict.fromkeys(source.get("all_labels", [])))
            if not labels or used & set(labels):
                continue
            if budget is not None:
                budget -= len(str(description)) + sum(len(str(label)) for label in labels)
                if budget < 0:
                    break
            item["tasks"].append({"description": description, "all_labels": labels, "true_labels": []})
            used.update(labels)
        return item

    def augment_tasks(self, item):
        """Augment a task record: labels are removed / added per task, tasks are added, descriptions dropped."""
        for task in item["tasks"]:
            if random.random() < self.config.random_label_removal_prob:
                task["true_labels"], task["all_labels"] = self.remove_labels(task["true_labels"], task["all_labels"])
            if random.random() < self.config.random_label_addition_prob:
                known = set(task["all_labels"])
                added = [label for label in self.add_random_labels([]) if label not in known]
                task["all_labels"] = task["all_labels"] + list(dict.fromkeys(added))
        if random.random() < self.config.random_add_tasks_prob:
            item = self.add_random_tasks(item)
        for task in item["tasks"]:
            if random.random() < self.config.random_task_description_removal_prob:
                task["description"] = ""
                task.pop("prompt", None)
        return item

    def augment(self, item):
        if not self.config.enabled:
            return item

        if "tasks" in item:
            return self.augment_tasks(copy.deepcopy(item))

        text = copy.deepcopy(item["text"])
        true_labels = copy.deepcopy(item["true_labels"])
        all_labels = copy.deepcopy(item["all_labels"])

        # Create augmented item
        aug_item = {"text": text, "true_labels": true_labels, "all_labels": all_labels}

        # Copy any additional fields
        for key in item:
            if key not in aug_item:
                aug_item[key] = copy.deepcopy(item[key])

        if random.random() < self.config.random_label_removal_prob:
            aug_item["true_labels"], aug_item["all_labels"] = self.remove_labels(
                aug_item["true_labels"], aug_item["all_labels"]
            )

        if random.random() < self.config.random_label_addition_prob:
            aug_item["all_labels"] = self.add_random_labels(aug_item["all_labels"])

        if random.random() < self.config.random_text_addition_prob:
            aug_item["text"] = self.add_random_text(aug_item["text"], aug_item["all_labels"])

        if random.random() < self.config.random_add_synonyms_prob:
            aug_item["all_labels"] = self.add_random_synonyms(aug_item["all_labels"])

        if random.random() < self.config.random_add_description_prob:
            aug_item = self.add_random_descriptions(aug_item)

        if random.random() < self.config.random_add_examples_prob:
            aug_item = self.add_random_examples(aug_item)

        if random.random() < self.config.random_task_format_prob:
            aug_item = self.to_task_item(aug_item)
            if random.random() < self.config.random_add_tasks_prob:
                aug_item = self.add_random_tasks(aug_item)
            for task in aug_item["tasks"]:
                if random.random() < self.config.random_task_description_removal_prob:
                    task["description"] = ""

        return aug_item


class GLiClassDataset(Dataset):
    MAX_MEDIA_RETRIES = 10

    def __init__(
        self,
        examples,
        tokenizer,
        augment_config,
        label2description={},
        max_length=512,
        problem_type="multi_label_classification",
        architecture_type="uni-encoder",
        add_description=True,
        prompt_first=False,
        get_negatives=False,
        max_labels=50,
        labels_tokenizer=None,
        shuffle_labels=True,
        task_type_losses=None,
        default_loss=DEFAULT_LOSS,
    ):
        """task_type_losses: {task type: loss}, e.g. {"single-label": "ce", "multi-label": "focal"}, picks the
        loss of every record / task from its ``classification_type`` (or ``task_type``) field; a ``loss``
        field on the record or task names its loss directly. Everything else gets default_loss.
        Losses: focal (focal loss with the model's focal_loss_alpha / gamma), bce (binary cross-entropy),
        ce (cross-entropy of a softmax over the labels of one task). See ``task_typed_loss``.
        """
        self.tokenizer = tokenizer
        self.labels_tokenizer = labels_tokenizer
        self.label2description = label2description
        self.augment_config = augment_config
        self.max_length = max_length
        self._data = examples
        self.add_description = add_description
        self.problem_type = problem_type
        self.architecture_type = architecture_type
        self.prompt_first = prompt_first
        self.dataset_labels = self.collect_dataset_labels()
        self.get_negatives = get_negatives
        self.max_labels = max_labels
        self.shuffle_labels = shuffle_labels
        self.default_loss = normalize_loss_type(default_loss)
        self.task_type_losses = {
            normalize_task_type(task_type): normalize_loss_type(loss)
            for task_type, loss in (task_type_losses or {}).items()
        }
        self.typed_losses = self._use_typed_losses()

        self.sep_token = "<<SEP>>"
        self.label_token = "<<LABEL>>"
        self.example_token = "<<EXAMPLE>>"
        self.task_token = TASK_TOKEN
        self.augmenter = DataAugmenter(augment_config, examples, self.dataset_labels, label2description)
        print("Total labels: ", len(self.dataset_labels))

    def _use_typed_losses(self):
        """Per-label loss types are sent to the model only when some record can get a loss other than focal."""
        explicit = any(
            "loss" in example or any("loss" in task for task in example.get("tasks", ())) for example in self._data
        )
        wanted = (
            explicit
            or self.default_loss != DEFAULT_LOSS
            or any(loss != DEFAULT_LOSS for loss in self.task_type_losses.values())
        )
        if wanted and self.problem_type != "multi_label_classification":
            print("Per-task loss types need problem_type='multi_label_classification'; ignoring them.")
            return False
        return wanted

    def resolve_loss(self, item, parent=None) -> str:
        """Loss of a task (item) of a record (parent), or of a flat record: the most specific setting wins.

        For item and then parent: an explicit ``loss`` field, then the loss task_type_losses gives its
        ``classification_type`` / ``task_type``. Otherwise default_loss.
        """
        for source in (item, parent):
            if not source:
                continue
            if source.get("loss"):
                return normalize_loss_type(source["loss"])
            for key in TASK_TYPE_KEYS:
                task_type = source.get(key)
                if task_type is not None and normalize_task_type(task_type) in self.task_type_losses:
                    return self.task_type_losses[normalize_task_type(task_type)]
        return self.default_loss

    def get_diversity(self):
        return [item.get("_diversity", {}).get("overall_diversity", 0.5) for item in self._data]

    def estimate_lengths(self, batch_size=1000):
        """Approximate token length of every sample (text + labels + media tokens).

        Only the text is truncated to max_length.

        Used for length-grouped batching; much cheaper than preprocessing every sample (no image decoding).
        """
        if getattr(self, "_estimated_lengths", None) is not None:
            return self._estimated_lengths
        tokenizer = get_tokenizer(self.tokenizer)
        # tokenizing millions of records takes very long: estimate from the UTF-8 size instead
        approximate = len(self._data) > self.MAX_TOKENIZED_LENGTHS
        lengths = []
        for start in range(0, len(self._data), batch_size):
            chunk = self._data[start : start + batch_size]
            # longer texts are truncated to max_length anyway; bound the tokenizer work
            texts = [str(example["text"])[: self.max_length * 16] for example in chunk]
            # the rest (prompt, examples, tasks, labels) is never truncated
            others = [
                " ".join(
                    [
                        str(example.get("prompt", "")),
                        str(example.get("examples") or ""),
                        *(str(task.get("description", task.get("prompt", ""))) for task in example.get("tasks", [])),
                        *map(str, record_labels(example)),
                    ]
                )
                for example in chunk
            ]
            if approximate:
                text_lengths, other_lengths = map(self._approximate_token_counts, (texts, others))
            else:
                text_lengths, other_lengths = (
                    [len(ids) for ids in tokenizer(strings, add_special_tokens=False)["input_ids"]]
                    for strings in (texts, others)
                )
            for example, text_length, other_length in zip(chunk, text_lengths, other_lengths):
                length = other_length + 2 * len(record_labels(example)) + len(example.get("tasks", [])) + 4
                length += sum(self._estimate_image_tokens(image) for image in example.get("images") or [])
                length += self.ESTIMATED_AUDIO_TOKENS * len(example.get("audio") or [])
                lengths.append(max(length, min(length + text_length, self.max_length)))
        self._estimated_lengths = lengths
        return lengths

    @staticmethod
    def _approximate_token_counts(strings):
        """Token counts from UTF-8 sizes: a digit or punctuation mark is about one token, other bytes 1 / 4.5."""
        counts = []
        for string in strings:
            data = string.encode("utf-8", "ignore")
            words = len(data.translate(None, b"0123456789"))
            letters = len(data.translate(None, b"0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"))
            counts.append(int(letters / 4.5 + 0.8 * (words - letters) + (len(data) - words)) + 1)
        return counts

    ESTIMATED_AUDIO_TOKENS = 256
    MAX_TOKENIZED_LENGTHS = 1_000_000

    def _estimate_image_tokens(self, image, default=256):
        """Image tokens from the image size; reads only the file header. Exact for Qwen-VL image processors."""
        image_processor = getattr(self.tokenizer, "image_processor", None)
        if image_processor is None or not hasattr(image_processor, "get_number_of_image_patches"):
            return default
        try:
            if isinstance(image, str):
                from PIL import Image

                with Image.open(image) as opened:
                    size = opened.size
            elif hasattr(image, "size"):
                size = image.size
            else:
                return default
            patches = image_processor.get_number_of_image_patches(size[1], size[0], {})
        except Exception:
            return default
        return patches // getattr(image_processor, "merge_size", 1) ** 2

    def collect_dataset_labels(self):
        dataset_labels = set()
        for example in self._data:
            dataset_labels.update(set(record_labels(example)))
        return dataset_labels

    def resolve_tasks(self, example):
        """Turn a task record into the flat form the tokenizers below work with.

        Record: {"text", "tasks": [{"description", "all_labels", "true_labels"}, ...]}. Its labels become
        one ``TaskLabels`` list in prompt order with one target per label slot, so a label text may appear
        in several tasks with a different target in each. Every task is scored per label (BCE / focal loss).
        """
        if self.problem_type != "multi_label_classification":
            raise ValueError("Records with 'tasks' need problem_type='multi_label_classification'.")
        records = list(example["tasks"])
        if self.shuffle_labels:
            random.shuffle(records)
        tasks, targets, loss_types, groups = [], [], [], []
        for group, record in enumerate(records):
            labels = list(record["all_labels"])
            if self.shuffle_labels:
                random.shuffle(labels)
            true_labels = record.get("true_labels", [])
            if isinstance(true_labels, dict):
                targets.extend(float(true_labels.get(label, 0.0)) for label in labels)
            else:
                targets.extend(1.0 if label in true_labels else 0.0 for label in labels)
            tasks.append(LabelTask(str(record.get("description", record.get("prompt", "")) or ""), labels))
            loss_types.extend([LOSS_TYPE_IDS[self.resolve_loss(record, example)]] * len(labels))
            groups.extend([group] * len(labels))
        example = dict(example)
        example["all_labels"] = TaskLabels(tasks)
        example["label_targets"] = targets
        example["label_loss_types"] = loss_types
        example["label_groups"] = groups
        return example

    def shuffle_example_labels(self, example):
        # the labels of a task record are shuffled within their tasks by resolve_tasks
        if self.shuffle_labels and "label_targets" not in example:
            random.shuffle(example["all_labels"])

    def prepare_labels(self, example, label2idx, problem_type):
        if "label_targets" in example:
            return torch.tensor(example["label_targets"])
        if problem_type == "single_label_classification":
            labels = label2idx[example["true_labels"][0]]
        elif problem_type == "multi_label_classification":
            if isinstance(example["true_labels"], dict):
                labels = [example["true_labels"].get(label, 0.0) for label in example["all_labels"]]
            else:
                labels = [1.0 if label in example["true_labels"] else 0.0 for label in example["all_labels"]]
        else:
            raise NotImplementedError(f"{problem_type} is not implemented.")
        return torch.tensor(labels)

    def prepare_prompt(self, item, label_token_first=True):
        prompt_texts = [
            format_labels(
                item["all_labels"],
                label_token=self.label_token,
                task_token=self.task_token,
                label_token_first=label_token_first,
            )
        ]
        prompt_texts.append(self.sep_token)
        prompt = item.get("prompt", "")
        prompt_texts.append(prompt)
        return prompt_texts

    def format_examples(self, item):
        examples = item.get("examples", [])
        if not examples:
            return ""
        examples = random.sample(examples, k=random.randint(1, len(examples)))
        parts = []
        for example in examples:
            parts.append(self.example_token)
            parts.append(example.get("text", ""))
            parts.append(" \nLabels:\n ")
            parts.append(", ".join(example.get("labels", example.get("true_labels", []))))
        parts.append(self.sep_token)
        return "".join(parts)

    def tokenize(self, texts):
        tokenized_inputs = self.tokenizer(texts, truncation=True, max_length=self.max_length, padding="longest")
        return tokenized_inputs

    def tokenize_labels(self, labels):
        tokenized_inputs = self.labels_tokenizer(labels, truncation=True, max_length=self.max_length, padding="longest")
        return tokenized_inputs

    def tokenize_and_prepare_labels_for_uniencoder(self, example):
        self.shuffle_example_labels(example)
        input_text = self.prepare_prompt(example)
        examples_text = self.format_examples(example)
        if self.prompt_first:
            input_text = "".join(input_text) + str(example["text"]) + examples_text
        else:
            input_text = str(example["text"]) + "".join(input_text) + examples_text
        label2idx = {label: idx for idx, label in enumerate(example["all_labels"])}

        tokenized_inputs = self.tokenize(input_text)
        tokenized_inputs["labels"] = self.prepare_labels(example, label2idx, self.problem_type)
        tokenized_inputs["labels_text"] = example["all_labels"]
        tokenized_inputs["input_texts"] = example["text"]
        return tokenized_inputs

    def tokenize_and_prepare_labels_for_decoder_kv(self, example):
        """
        Prepare input for decoder-kv architecture.

        Format: [prompt][examples]text<<SEP>>label1<<LABEL>>label2<<LABEL>>...<<SEP>>
        """
        self.shuffle_example_labels(example)

        prompt = example.get("prompt", "")
        examples_text = self.format_examples(example)
        text = str(example["text"])

        def build(text, media=""):
            return format_decoder_kv_sequence(
                text,
                example["all_labels"],
                prompt=prompt,
                examples=examples_text,
                label_token=self.label_token,
                sep_token=self.sep_token,
                media=media,
                task_token=self.task_token,
            )

        label2idx = {label: idx for idx, label in enumerate(example["all_labels"])}

        if is_processor(self.tokenizer):
            tokenized_inputs = process_multimodal_with_budget(
                self.tokenizer, build, text, example.get("images") or [], example.get("audio") or [], self.max_length
            )
        else:
            tokenized_inputs = self.tokenize(build(self.fit_text(text, build)))
        tokenized_inputs["labels"] = self.prepare_labels(example, label2idx, self.problem_type)
        tokenized_inputs["labels_text"] = list(example["all_labels"])
        tokenized_inputs["input_texts"] = example["text"]
        return tokenized_inputs

    def fit_text(self, text, build):
        """Shorten the text so that build(text) fits max_length.

        The labels end a decoder-kv sequence, so truncating the sequence would cut labels (and with
        several tasks, whole tasks) instead of text.
        """
        tokenizer = get_tokenizer(self.tokenizer)
        overflow = len(tokenizer(build(text))["input_ids"]) - self.max_length
        if overflow <= 0:
            return text
        text_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        return tokenizer.decode(text_ids[: max(0, len(text_ids) - overflow)])

    def tokenize_and_prepare_labels_for_encoder_decoder(self, example):
        self.shuffle_example_labels(example)
        class_texts = self.prepare_prompt(example, label_token_first=True)
        class_texts = "".join(class_texts)
        examples_text = self.format_examples(example)

        label2idx = {label: idx for idx, label in enumerate(example["all_labels"])}

        input_text = str(example["text"]) + examples_text
        tokenized_inputs = self.tokenize(input_text)
        tokenized_classes = self.tokenize(class_texts)
        tokenized_inputs["class_input_ids"] = tokenized_classes["input_ids"]
        tokenized_inputs["class_attention_mask"] = tokenized_classes["attention_mask"]
        tokenized_inputs["labels"] = self.prepare_labels(example, label2idx, self.problem_type)
        return tokenized_inputs

    def tokenize_and_prepare_labels_for_biencoder(self, example):
        self.shuffle_example_labels(example)

        def prepare_prompt(labels):
            prompt_texts = []
            for _label in labels:
                label_tag = "<<LABEL>>"
                prompt_texts.append(label_tag)
            prompt_texts.append("<<SEP>>")
            return "".join(prompt_texts)

        input_text = example["text"]
        class_texts = example["all_labels"]

        if self.architecture_type == "bi-encoder-fused":
            prompt = prepare_prompt(class_texts)
            if self.prompt_first:
                input_text = f"{prompt} {input_text}"
            else:
                input_text = f"{input_text} {prompt}"

        tokenized_inputs = self.tokenize(input_text)
        tokenized_classes = self.tokenize_labels(class_texts)

        tokenized_inputs["class_input_ids"] = torch.tensor(tokenized_classes["input_ids"])
        tokenized_inputs["class_attention_mask"] = torch.tensor(tokenized_classes["attention_mask"])

        label2idx = {label: idx for idx, label in enumerate(example["all_labels"])}

        tokenized_inputs["labels_mask"] = torch.ones(len(class_texts))
        tokenized_inputs["labels"] = self.prepare_labels(example, label2idx, self.problem_type)
        return tokenized_inputs

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        # A sample whose image / audio file cannot be loaded is replaced by a random other sample
        for _ in range(self.MAX_MEDIA_RETRIES):
            example = self._data[idx]
            if not (example.get("images") or example.get("audio")):
                return self._prepare(example)
            try:
                return self._prepare(example)
            except Exception as error:
                media = (example.get("images") or []) + (example.get("audio") or [])
                print(f"Skipping sample {idx}, could not load its media {media}: {error!r}")
                idx = random.randrange(len(self._data))
        raise RuntimeError(f"Could not load media for {self.MAX_MEDIA_RETRIES} samples in a row")

    def _prepare(self, example):
        example = self.augmenter.augment(example)
        if "tasks" in example:
            example = self.resolve_tasks(example)

        if self.architecture_type == "uni-encoder":
            model_inputs = self.tokenize_and_prepare_labels_for_uniencoder(example)
        elif self.architecture_type in {"encoder-decoder", "encoder-decoder-cls"}:
            model_inputs = self.tokenize_and_prepare_labels_for_encoder_decoder(example)
        elif self.architecture_type in {"bi-encoder", "bi-encoder-fused"}:
            model_inputs = self.tokenize_and_prepare_labels_for_biencoder(example)
        elif self.architecture_type == "decoder-kv":
            model_inputs = self.tokenize_and_prepare_labels_for_decoder_kv(example)
        else:
            raise NotImplementedError("This architecture type is not implemented.")
        if self.typed_losses:
            self.add_loss_types(example, model_inputs)
        return model_inputs

    def add_loss_types(self, example, model_inputs):
        """Loss type id and task index of every label slot (a flat record is one task)."""
        if "label_loss_types" in example:
            loss_types, groups = example["label_loss_types"], example["label_groups"]
        else:
            num_labels = len(example["all_labels"])
            loss_types = [LOSS_TYPE_IDS[self.resolve_loss(example)]] * num_labels
            groups = [0] * num_labels
        model_inputs["label_loss_types"] = torch.tensor(loss_types, dtype=torch.long)
        model_inputs["label_groups"] = torch.tensor(groups, dtype=torch.long)


def pad_2d_tensor(key_data):
    """
    Pad a list of 2D tensors to have the same size along both dimensions.

    :param key_data: List of 2D tensors to pad.
    :return: Tensor of padded tensors stacked along a new batch dimension.
    """
    if not key_data:
        raise ValueError("The input list 'key_data' should not be empty.")

    # Determine the maximum size along both dimensions
    max_rows = max(tensor.shape[0] for tensor in key_data)
    max_cols = max(tensor.shape[1] for tensor in key_data)

    tensors = []

    for tensor in key_data:
        rows, cols = tensor.shape
        row_padding = max_rows - rows
        col_padding = max_cols - cols
        # Pad the tensor along both dimensions
        padded_tensor = torch.nn.functional.pad(tensor, (0, col_padding, 0, row_padding), mode="constant", value=0)
        tensors.append(padded_tensor)

    # Stack the tensors into a single tensor along a new batch dimension
    padded_tensors = torch.stack(tensors)

    return padded_tensors


class DataCollatorWithPadding:
    def __init__(self, device="cuda:0", config=None):
        self.device = device
        self._max_labels_alloc = getattr(config, "max_labels_alloc", "dynamic") if config is not None else "dynamic"

    def _resolve_max_num_classes(self, batch):
        if self._max_labels_alloc == "dynamic":
            first = batch[0]
            if "labels_text" in first:
                return max(len(item["labels_text"]) for item in batch)
            if "labels_mask" in first:
                return max(item["labels_mask"].shape[0] for item in batch)
            first_labels = first.get("labels")
            if isinstance(first_labels, torch.Tensor) and first_labels.dim() >= 1:
                return max(item["labels"].shape[0] for item in batch)
            return None
        if isinstance(self._max_labels_alloc, int):
            return self._max_labels_alloc
        return None  # 'fixed': model uses config.max_num_classes

    def __call__(self, batch):
        # Media tensors are indexed by image / audio item and only present in samples that have media
        keys = [key for key in batch[0] if key not in MEDIA_KEYS]
        padded_batch = {key: [] for key in keys}

        for key in keys:
            key_data = [item[key] for item in batch]
            if isinstance(key_data[0], torch.Tensor):
                if key_data[0].dim() == 0:
                    padded_batch[key] = torch.stack(key_data)
                elif key_data[0].dim() == 1:
                    padded_batch[key] = pad_sequence(key_data, batch_first=True)
                elif key_data[0].dim() == 2:
                    padded_batch[key] = pad_2d_tensor(key_data)
            elif isinstance(key_data[0], list):
                data_el = "string"
                if len(key_data[0]):
                    data_el = key_data[0][0]
                if isinstance(data_el, str):
                    padded_batch[key] = key_data
                else:
                    max_length = max(len(seq) for seq in key_data)
                    padded_batch[key] = torch.tensor([seq + [0] * (max_length - len(seq)) for seq in key_data])
            elif type(key_data[0]) in {int, float}:
                padded_batch[key] = torch.tensor(key_data)
            elif isinstance(key_data[0], str):
                padded_batch[key] = key_data
            else:
                raise TypeError(f"Unsupported data type: {type(key_data[0])}")

        padded_batch.update(collate_media(batch))
        padded_batch["max_num_classes"] = self._resolve_max_num_classes(batch)
        return padded_batch
