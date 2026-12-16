import torch
import torch.nn.functional as F


def sequence_contrastive_loss(embeddings, mask):
    # embeddings shape: (B, L, D)
    # mask shape: (B, L)
    B, L, _D = embeddings.shape

    # Normalize embeddings
    embeddings = F.normalize(embeddings, p=2, dim=-1)

    # Compute similarity matrix
    sim_matrix = torch.matmul(embeddings, embeddings.transpose(1, 2))  # / self.temperature

    # Create labels for cross entropy (diagonal indices)
    labels = torch.arange(L, device=embeddings.device).unsqueeze(0).expand(B, -1)

    # Compute loss for each element in the batch
    loss = F.cross_entropy(sim_matrix.reshape(B * L, L), labels.reshape(-1), reduction="none")

    # Apply mask to loss
    loss = loss.view(B, L) * mask

    # Compute mean loss over non-padded elements
    loss = loss.sum() / mask.sum()

    return loss


def focal_loss_with_logits(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2,
    reduction: str = "none",
    label_smoothing: float = 0.0,
    ignore_index: int = -100,  # default value for ignored index
) -> torch.Tensor:
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.

    Args:
        inputs (Tensor): A float tensor of arbitrary shape.
                The predictions for each example.
        targets (Tensor): A float tensor with the same shape as inputs. Stores the binary
                classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha (float): Weighting factor in range (0,1) to balance
                positive vs negative examples or -1 for ignore. Default: ``0.25``.
        gamma (float): Exponent of the modulating factor (1 - p_t) to
                balance easy vs hard examples. Default: ``2``.
        reduction (string): ``'none'`` | ``'mean'`` | ``'sum'``
                ``'none'``: No reduction will be applied to the output.
                ``'mean'``: The output will be averaged.
                ``'sum'``: The output will be summed. Default: ``'none'``.
        label_smoothing (float): Specifies the amount of smoothing when computing the loss,
                                                                where 0.0 means no smoothing.
        ignore_index (int): Specifies a target value that is ignored and does not contribute
                            to the input gradient. Default: ``-100``.

    Returns:
        Loss tensor with the reduction option applied.
    """
    # Create a mask to ignore specified index
    valid_mask = targets != ignore_index

    # Apply label smoothing if needed
    if label_smoothing != 0:
        with torch.no_grad():
            targets = targets * (1 - label_smoothing) + 0.5 * label_smoothing

    # Apply sigmoid activation to inputs
    p = torch.sigmoid(inputs)

    # Compute the binary cross-entropy loss without reduction
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    # Apply the valid mask to the loss
    loss = loss * valid_mask

    # Apply focal loss modulation if gamma is greater than 0
    if gamma > 0:
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = loss * ((1 - p_t) ** gamma)

    # Apply alpha weighting if alpha is specified
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    # Apply reduction method
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.sum() / valid_mask.sum()  # Normalize by the number of valid (non-ignored) elements
    elif reduction == "sum":
        return loss.sum()
    else:
        raise ValueError(
            f"Invalid value for argument 'reduction': '{reduction}'. Supported reduction modes: 'none', 'mean', 'sum'"
        )


# Per-label loss types: every label slot of a batch is trained with one of these losses.
LOSS_TYPES = ("focal", "bce", "ce")
LOSS_TYPE_IDS = {name: index for index, name in enumerate(LOSS_TYPES)}
LOSS_TYPE_ALIASES = {
    "focal_loss": "focal",
    "binary_cross_entropy": "bce",
    "sigmoid": "bce",
    "cross_entropy": "ce",
    "softmax": "ce",
}
DEFAULT_LOSS = "focal"


def normalize_loss_type(name) -> str:
    """Canonical name of a loss type ('focal', 'bce' or 'ce')."""
    key = str(name).strip().lower().replace("-", "_")
    key = LOSS_TYPE_ALIASES.get(key, key)
    if key not in LOSS_TYPE_IDS:
        raise ValueError(f"Unknown loss type {name!r}: choose one of {', '.join(LOSS_TYPES)}")
    return key


def task_typed_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    loss_types: torch.Tensor,
    groups: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Loss of every example when each label slot has its own loss type.

    Args:
        logits, targets: (batch, num_labels); targets are 0 / 1 (or soft) per label.
        valid: (batch, num_labels) bool, the real label slots.
        loss_types: (batch, num_labels) ids of LOSS_TYPES per slot:
            focal - focal loss with ``alpha`` / ``gamma`` (a sigmoid per label)
            bce   - plain binary cross-entropy (a sigmoid per label)
            ce    - cross-entropy of a softmax over the slots of the same group (task) that are 'ce';
                    the targets are normalized to a distribution. A group without a positive label
                    cannot be trained with a softmax: its slots get the focal loss instead.
        groups: (batch, num_labels) task index of every slot.

    Returns:
        (loss_sum, units), both (batch,): the summed loss of each example and how many terms it has
        (one per focal / bce slot, one per 'ce' group), so callers can sum or average.
    """
    logits = logits.float()
    targets = targets.float()
    valid = valid.bool()
    loss_types = loss_types.to(logits.device).long()
    groups = groups.to(logits.device).long().clamp_min(0)

    ce_slots = valid & loss_types.eq(LOSS_TYPE_IDS["ce"])
    loss_sum = logits.new_zeros(logits.shape[0])
    units = logits.new_zeros(logits.shape[0])

    if ce_slots.any():
        num_groups = int(groups[ce_slots].max().item()) + 1
        group_ids = torch.arange(num_groups, device=logits.device).view(1, -1, 1)
        member = ce_slots.unsqueeze(1) & groups.unsqueeze(1).eq(group_ids)  # (batch, groups, labels)
        group_targets = targets.unsqueeze(1) * member
        positive_mass = group_targets.sum(-1)  # (batch, groups)
        trainable = positive_mass > 0
        group_logits = logits.unsqueeze(1).masked_fill(~member, float("-inf"))
        log_norm = torch.logsumexp(group_logits, dim=-1, keepdim=True)
        log_probs = (logits.unsqueeze(1) - log_norm).masked_fill(~member, 0.0)
        group_loss = -(group_targets * log_probs).sum(-1) / positive_mass.clamp_min(1e-12)
        group_loss = torch.where(trainable, group_loss, torch.zeros_like(group_loss))
        loss_sum = loss_sum + group_loss.sum(-1)
        units = units + trainable.sum(-1)
        # 'ce' slots of groups without a positive label fall back to the focal loss
        fallback = (member & ~trainable.unsqueeze(-1)).any(1)
        ce_slots = ce_slots & ~fallback
    else:
        fallback = torch.zeros_like(valid)

    focal_slots = (valid & loss_types.eq(LOSS_TYPE_IDS["focal"])) | fallback
    bce_slots = valid & loss_types.eq(LOSS_TYPE_IDS["bce"])
    if focal_slots.any():
        focal = focal_loss_with_logits(logits, targets, alpha, gamma, "none")
        loss_sum = loss_sum + (focal * focal_slots).sum(-1)
        units = units + focal_slots.sum(-1)
    if bce_slots.any():
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        loss_sum = loss_sum + (bce * bce_slots).sum(-1)
        units = units + bce_slots.sum(-1)
    return loss_sum, units


def align_label_slots(tensor: torch.Tensor | None, num_labels: int) -> torch.Tensor | None:
    """Cut or zero-pad a (batch, labels) per-slot tensor to num_labels slots."""
    if tensor is None or tensor.shape[-1] == num_labels:
        return tensor
    if tensor.shape[-1] > num_labels:
        return tensor[..., :num_labels]
    return F.pad(tensor, (0, num_labels - tensor.shape[-1]))
