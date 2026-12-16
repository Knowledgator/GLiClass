"""Tests for per-task loss types: task_typed_loss, the models' loss paths and the dataset fields."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from gliclass.data_processing import AugmentationConfig, DataCollatorWithPadding, GLiClassDataset
from gliclass.loss_functions import (
    LOSS_TYPE_IDS,
    align_label_slots,
    focal_loss_with_logits,
    normalize_loss_type,
    task_typed_loss,
)
from gliclass.model import GLiClassBaseModel, GLiClassDecoderKV

FOCAL, BCE, CE = (LOSS_TYPE_IDS[name] for name in ("focal", "bce", "ce"))


def test_normalize_loss_type_accepts_aliases_and_rejects_unknown():
    assert normalize_loss_type("Cross-Entropy") == "ce"
    assert normalize_loss_type("softmax") == "ce"
    assert normalize_loss_type("binary_cross_entropy") == "bce"
    assert normalize_loss_type("focal") == "focal"
    with pytest.raises(ValueError):
        normalize_loss_type("hinge")


def test_all_focal_matches_plain_focal_loss():
    torch.manual_seed(0)
    logits = torch.randn(3, 5)
    targets = (torch.rand(3, 5) > 0.5).float()
    valid = torch.ones(3, 5, dtype=torch.bool)
    valid[2, 3:] = False
    loss_sum, units = task_typed_loss(
        logits, targets, valid, torch.full((3, 5), FOCAL), torch.zeros(3, 5, dtype=torch.long), 0.25, 2
    )
    expected = focal_loss_with_logits(logits, targets, 0.25, 2, "none") * valid
    torch.testing.assert_close(loss_sum, expected.sum(-1))
    torch.testing.assert_close(units, valid.sum(-1).float())


def test_bce_ignores_focal_parameters():
    logits = torch.tensor([[2.0, -1.0, 0.5]])
    targets = torch.tensor([[1.0, 0.0, 0.0]])
    loss_sum, units = task_typed_loss(
        logits, targets, torch.ones(1, 3, dtype=torch.bool), torch.full((1, 3), BCE), torch.zeros(1, 3), 0.25, 2
    )
    torch.testing.assert_close(loss_sum, F.binary_cross_entropy_with_logits(logits, targets, reduction="sum")[None])
    assert units.item() == 3


def test_ce_is_softmax_cross_entropy_per_task_group():
    # two tasks in one record: labels 0-2 and 3-4; padding slot 5
    logits = torch.tensor([[1.0, 2.0, 0.5, -1.0, 3.0, 9.0]])
    targets = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0]])
    valid = torch.tensor([[True] * 5 + [False]])
    groups = torch.tensor([[0, 0, 0, 1, 1, 0]])
    loss_sum, units = task_typed_loss(logits, targets, valid, torch.full((1, 6), CE), groups)
    expected = F.cross_entropy(logits[:, :3], torch.tensor([1])) + F.cross_entropy(logits[:, 3:5], torch.tensor([0]))
    torch.testing.assert_close(loss_sum, expected[None])
    assert units.item() == 2  # one term per task


def test_ce_group_without_positive_falls_back_to_focal():
    logits = torch.tensor([[1.0, -2.0, 0.3, 0.7]])
    targets = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    groups = torch.tensor([[0, 0, 1, 1]])  # task 1 (an added negative task) has no positive
    valid = torch.ones(1, 4, dtype=torch.bool)
    loss_sum, units = task_typed_loss(logits, targets, valid, torch.full((1, 4), CE), groups, 0.25, 2)
    focal = focal_loss_with_logits(logits[:, 2:], targets[:, 2:], 0.25, 2, "none").sum()
    expected = F.cross_entropy(logits[:, :2], torch.tensor([0])) + focal
    torch.testing.assert_close(loss_sum, expected[None])
    assert units.item() == 3


def test_mixed_types_in_one_batch_and_gradients_flow():
    logits = torch.randn(2, 4, requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    types = torch.tensor([[CE, CE, CE, CE], [FOCAL, FOCAL, BCE, BCE]])
    loss_sum, units = task_typed_loss(logits, targets, torch.ones(2, 4, dtype=torch.bool), types, torch.zeros(2, 4))
    (loss_sum.sum() / units.sum()).backward()
    assert units.tolist() == [1.0, 4.0]
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_align_label_slots():
    tensor = torch.tensor([[1, 2, 3]])
    assert align_label_slots(tensor, 2).tolist() == [[1, 2]]
    assert align_label_slots(tensor, 5).tolist() == [[1, 2, 3, 0, 0]]
    assert align_label_slots(None, 5) is None


def base_model_stub(reduction=None):
    return SimpleNamespace(
        config=SimpleNamespace(
            problem_type="multi_label_classification",
            focal_loss_alpha=0.25,
            focal_loss_gamma=2,
            focal_loss_reduction=reduction,
            contrastive_loss_coef=0,
            ignore_index=-100,
        ),
        num_labels=-1,
    )


def test_base_model_get_loss_without_types_is_unchanged():
    logits = torch.tensor([[0.3, -1.0, 2.0]])
    labels = torch.tensor([[1.0, 0.0, 0.0]])
    plain = GLiClassBaseModel.get_loss(base_model_stub(), logits, labels)
    typed = GLiClassBaseModel.get_loss(
        base_model_stub(), logits, labels, label_loss_types=torch.full((1, 3), FOCAL)
    )
    torch.testing.assert_close(plain, typed)


def test_base_model_get_loss_uses_ce_for_ce_slots_and_masks_padding():
    logits = torch.tensor([[0.3, -1.0, 2.0, 5.0]])
    labels = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    loss = GLiClassBaseModel.get_loss(
        base_model_stub(),
        logits,
        labels,
        classes_embedding_mask=mask,
        label_loss_types=torch.full((1, 4), CE),
        label_groups=torch.zeros(1, 4, dtype=torch.long),
    )
    torch.testing.assert_close(loss, F.cross_entropy(logits[:, :3], torch.tensor([0])))


def decoder_kv_stub():
    config = SimpleNamespace(
        problem_type="multi_label_classification",
        focal_loss_alpha=0.25,
        focal_loss_gamma=2,
        ignore_index=-100,
        recurrent_improvement_coef=0.0,
        recurrent_improvement_margin=0.0,
    )
    stub = SimpleNamespace(config=config)
    for name in ("get_loss", "_per_sample_loss", "_per_sample_entropy", "get_recurrent_loss"):
        setattr(stub, name, getattr(GLiClassDecoderKV, name).__get__(stub))
    return stub


def test_decoder_kv_loss_is_mean_of_per_example_typed_losses():
    stub = decoder_kv_stub()
    logits = torch.tensor([[1.0, 2.0, 0.0], [0.5, -0.5, 0.0]])
    labels = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    valid = torch.tensor([[True, True, True], [True, True, False]])
    types = torch.tensor([[CE, CE, CE], [FOCAL, FOCAL, FOCAL]])
    loss = stub.get_loss(logits, labels, valid, types, torch.zeros(2, 3, dtype=torch.long))
    first = F.cross_entropy(logits[:1], torch.tensor([1]))
    second = focal_loss_with_logits(logits[1, :2], labels[1, :2], 0.25, 2, "none").mean()
    torch.testing.assert_close(loss, (first + second) / 2)


def test_decoder_kv_recurrent_loss_accepts_types():
    stub = decoder_kv_stub()
    step_logits = [torch.randn(1, 3), torch.randn(1, 3)]
    labels = torch.tensor([[0.0, 1.0, 0.0]])
    types = torch.full((1, 3), CE)
    loss, step_losses, _ = stub.get_recurrent_loss(step_logits, labels, None, types, torch.zeros(1, 3))
    expected = torch.stack([F.cross_entropy(logits, torch.tensor([1])) for logits in step_logits])
    torch.testing.assert_close(step_losses, expected)
    torch.testing.assert_close(loss, expected.mean())


def fake_tokenizer(texts, **kwargs):
    return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}


def make_dataset(records, **kwargs):
    return GLiClassDataset(
        records,
        fake_tokenizer,
        AugmentationConfig(enabled=False),
        shuffle_labels=False,
        **kwargs,
    )


RECORDS = [
    {"text": "a", "all_labels": ["x", "y"], "true_labels": ["x"], "classification_type": "single-label"},
    {"text": "b", "all_labels": ["x", "y", "z"], "true_labels": ["x", "z"], "classification_type": "multi-label"},
    {"text": "c", "all_labels": ["x", "y"], "true_labels": ["y"]},
    {
        "text": "d",
        "classification_type": "single-label",
        "tasks": [
            {"description": "t1", "all_labels": ["p", "q"], "true_labels": ["p"]},
            {"description": "t2", "all_labels": ["r", "s", "u"], "true_labels": ["r", "u"],
             "classification_type": "multi_label"},
            {"description": "t3", "all_labels": ["v"], "true_labels": [], "loss": "bce"},
        ],
    },
]


def test_dataset_without_settings_sends_no_loss_types():
    dataset = make_dataset([dict(record) for record in RECORDS[:3]])
    assert not dataset.typed_losses
    assert "label_loss_types" not in dataset[0]


def test_dataset_maps_task_types_to_losses():
    dataset = make_dataset(RECORDS, task_type_losses={"single_label": "ce", "Multi-Label": "focal"})
    assert dataset.typed_losses
    assert dataset[0]["label_loss_types"].tolist() == [CE, CE]
    assert dataset[1]["label_loss_types"].tolist() == [FOCAL] * 3
    assert dataset[2]["label_loss_types"].tolist() == [FOCAL] * 2  # untyped record: default loss
    task_item = dataset[3]
    # per task: own type, then own loss field, then the record's type
    assert task_item["label_loss_types"].tolist() == [CE, CE, FOCAL, FOCAL, FOCAL, BCE]
    assert task_item["label_groups"].tolist() == [0, 0, 1, 1, 1, 2]
    assert task_item["labels"].tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_dataset_default_loss_and_collation():
    dataset = make_dataset(RECORDS[:3], default_loss="bce", task_type_losses={"single-label": "ce"})
    batch = DataCollatorWithPadding(device="cpu")([dataset[0], dataset[1]])
    # 'multi-label' is not mapped, so record 1 gets the default; record 0 is padded with 0 to 3 slots
    assert batch["label_loss_types"].tolist() == [[CE, CE, 0], [BCE, BCE, BCE]]
    assert batch["label_groups"].shape == (2, 3)


def test_dataset_ignores_loss_types_for_single_label_problem():
    dataset = make_dataset(
        RECORDS[:3], task_type_losses={"single-label": "ce"}, problem_type="single_label_classification"
    )
    assert not dataset.typed_losses
