import os
import math
from typing import Any, Dict, List, Tuple, Callable
from dataclasses import field, dataclass

import numpy as np
import torch
import transformers
import torch.nn.functional as F
from tqdm import tqdm
from torch import nn
from transformers import ZeroShotClassificationPipeline as TransformersClassificationPipeline
from torch.utils.data import Dataset, DataLoader
from transformers.trainer import (
    get_parameter_names,
    is_sagemaker_mp_enabled,
)
from torch.optim.optimizer import Optimizer

from .utils import default_f1_reward, is_module_available
from .pipeline import ZeroShotClassificationPipeline
from .multimodal import get_tokenizer
from .bidirectional import backward_gates
from .data_processing import TASK_TOKEN

if is_module_available("apex"):
    from apex import amp

    _has_apex = True
else:
    _has_apex = False
    amp = None

ALL_LAYERNORM_LAYERS = [nn.LayerNorm, nn.RMSNorm]

_training_thread_pinned = []  # non-empty once pinned (a list, so no `global` is needed)


def pin_training_thread() -> None:
    """Pin the training thread to the CPU core in GLICLASS_PIN_CORE (unset: no pinning).

    The forward pass (this thread) and the backward pass (the autograd thread, which inherits the affinity when it
    starts) take turns. On separate cores each one idles half of the time, and a power-saving CPU governor keeps
    both at a low clock: launching GPU kernels gets 3-4x slower. Sharing one core keeps that core at full speed.
    Call it before the first backward pass.
    """
    core = os.environ.get("GLICLASS_PIN_CORE")
    if _training_thread_pinned or not core or not hasattr(os, "sched_setaffinity"):
        return
    _training_thread_pinned.append(True)
    all_cores = os.sched_getaffinity(0)
    # DataLoader workers forked later (e.g. for evaluation) must not crowd onto the same core
    os.register_at_fork(after_in_child=lambda: os.sched_setaffinity(0, all_cores))
    os.sched_setaffinity(0, {int(core)})
    print(f"Training thread pinned to CPU core {core}")


class EWC:
    """Elastic Weight Consolidation for preventing catastrophic forgetting in GLiClass models."""

    def __init__(
        self,
        model: nn.Module,
        dataset: Dataset,
        data_collator: Any | None = None,
        device: str = "cpu",
        ewc_lambda: float = 100.0,
        batch_size: int = 8,
        num_samples: int | None = None,
        fisher_estimation_method: str = "empirical",
        normalize_fisher: bool = True,
    ):
        """Initialize EWC.

        Args:
            model: The GLiClass model to apply EWC to
            dataset: Dataset from previous task to compute Fisher information
            data_collator: Data collator for batching (required for GLiClass)
            device: Device to use for computation
            ewc_lambda: Importance weight for EWC penalty (higher = more regularization)
            batch_size: Batch size for Fisher computation
            num_samples: Number of samples to use for Fisher estimation (None = use all)
            fisher_estimation_method: Method for Fisher estimation ('empirical' or 'diagonal')
            normalize_fisher: Whether to normalize Fisher information values
        """
        self.model = model
        self.device = device
        self.ewc_lambda = ewc_lambda
        self.batch_size = batch_size
        self.num_samples = num_samples
        self.fisher_estimation_method = fisher_estimation_method
        self.normalize_fisher = normalize_fisher
        self.data_collator = data_collator

        # Store old parameters (deep copy to avoid reference issues)
        self.old_params: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.old_params[name] = param.data.clone().detach()

        # Compute Fisher information matrix
        self.fisher_info: Dict[str, torch.Tensor] = self._compute_fisher(dataset)

        # Optionally normalize Fisher information
        if self.normalize_fisher:
            self._normalize_fisher()

    def _compute_fisher(self, dataset: Dataset) -> Dict[str, torch.Tensor]:
        """Compute diagonal Fisher information matrix.

        The Fisher information measures how sensitive the loss is to changes
        in each parameter. Parameters with high Fisher information are important
        for the previous task.

        Args:
            dataset: Dataset to compute Fisher information from

        Returns:
            Dictionary mapping parameter names to Fisher information tensors
        """
        # Initialize Fisher information to zeros
        fisher: Dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                fisher[name] = torch.zeros_like(param, device=self.device)

        # Set model to evaluation mode for consistent behavior
        was_training = self.model.training
        self.model.eval()

        # Create dataloader
        if self.num_samples is not None and self.num_samples < len(dataset):
            # Subsample dataset for efficiency
            indices = torch.randperm(len(dataset))[: self.num_samples].tolist()
            subset = torch.utils.data.Subset(dataset, indices)
            loader = DataLoader(subset, batch_size=self.batch_size, shuffle=False, collate_fn=self.data_collator)
        else:
            loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, collate_fn=self.data_collator)

        num_batches = len(loader)

        print(f"Computing Fisher information from {len(loader.dataset)} samples...")

        # Compute Fisher information
        for batch in tqdm(loader, desc="Computing Fisher"):
            self.model.zero_grad()

            # Prepare inputs - handle GLiClass specific fields
            if isinstance(batch, dict):
                # Remove non-tensor fields that GLiClass might have
                inputs = {k: v for k, v in batch.items() if k not in ["labels_text", "input_texts"]}

                # Move tensors to device
                for k, v in inputs.items():
                    if isinstance(v, torch.Tensor):
                        inputs[k] = v.to(self.device)
            else:
                inputs = batch

            try:
                # Forward pass
                outputs = self.model(**inputs)

                if self.fisher_estimation_method == "empirical":
                    # Use the actual loss for empirical Fisher
                    if hasattr(outputs, "loss") and outputs.loss is not None:
                        loss = outputs.loss
                    else:
                        # Compute loss manually if not provided
                        logits = outputs.logits
                        labels = inputs.get("labels")
                        if labels is not None:
                            # Handle multi-label classification
                            if self.model.config.problem_type == "multi_label_classification":
                                loss = F.binary_cross_entropy_with_logits(logits.view(-1), labels.view(-1).float())
                            else:
                                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1))
                        else:
                            continue
                else:
                    # Diagonal Fisher: sample from model's predictive distribution
                    logits = outputs.logits

                    if self.model.config.problem_type == "multi_label_classification":
                        probs = torch.sigmoid(logits)
                        # Sample binary labels
                        sampled_labels = torch.bernoulli(probs)
                        loss = F.binary_cross_entropy_with_logits(logits.view(-1), sampled_labels.view(-1))
                    else:
                        probs = F.softmax(logits, dim=-1)
                        log_probs = F.log_softmax(logits, dim=-1)
                        sampled_labels = torch.multinomial(probs.view(-1, probs.size(-1)), 1).squeeze(-1)
                        loss = F.nll_loss(log_probs.view(-1, log_probs.size(-1)), sampled_labels)

                # Backward pass to compute gradients
                loss.backward()

                # Accumulate squared gradients (Fisher information)
                for name, param in self.model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        fisher[name] += param.grad.data**2 / num_batches

            except Exception as e:
                print(f"Warning: Error computing Fisher for batch: {e}")
                continue

        # Restore model training mode
        if was_training:
            self.model.train()

        return fisher

    def _normalize_fisher(self):
        """Normalize Fisher information values to prevent numerical issues."""
        # Compute max Fisher value across all parameters
        max_fisher = 0.0
        for _, fisher_val in self.fisher_info.items():
            max_fisher = max(max_fisher, fisher_val.max().item())

        if max_fisher > 0:
            # Normalize by max value
            for name in self.fisher_info:
                self.fisher_info[name] = self.fisher_info[name] / max_fisher

    def ewc_loss(self, batch_size: int | None = None) -> torch.Tensor:
        """Compute EWC penalty loss.

        The EWC loss penalizes changes to parameters that were important
        for the previous task (as measured by Fisher information).

        Args:
            batch_size: Batch size for normalization (optional)

        Returns:
            EWC penalty loss tensor
        """
        loss = torch.tensor(0.0, device=self.device)

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.fisher_info:
                # EWC penalty: F_i * (theta_i - theta_i^*)^2
                param_diff = param - self.old_params[name].to(param.device)
                fisher = self.fisher_info[name].to(param.device)
                loss += (fisher * param_diff**2).sum()

        # Optionally normalize by batch size
        if batch_size is not None:
            loss = loss / batch_size

        return self.ewc_lambda * loss

    def get_importance_scores(self) -> Dict[str, float]:
        """Get importance scores for each parameter group.

        Returns:
            Dictionary mapping parameter names to average importance scores
        """
        scores = {}
        for name, fisher in self.fisher_info.items():
            scores[name] = fisher.mean().item()
        return scores

    def update_lambda(self, new_lambda: float):
        """Update the EWC lambda value.

        Args:
            new_lambda: New lambda value for EWC penalty
        """
        self.ewc_lambda = new_lambda

    def consolidate(self, dataset: Dataset, alpha: float = 0.5):
        """Consolidate knowledge by updating Fisher information with new task.

        This allows for online EWC where multiple tasks are consolidated.

        Args:
            dataset: Dataset from new task
            alpha: Mixing coefficient (0 = keep old Fisher, 1 = use new Fisher only)
        """
        # Compute new Fisher information
        new_fisher = self._compute_fisher(dataset)

        # Mix old and new Fisher information
        for name in self.fisher_info:
            if name in new_fisher:
                self.fisher_info[name] = (1 - alpha) * self.fisher_info[name] + alpha * new_fisher[name]

        # Update old parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.old_params[name] = param.data.clone().detach()

        # Re-normalize if needed
        if self.normalize_fisher:
            self._normalize_fisher()


class CPUOffloadAdamW(Optimizer):
    """AdamW with fp32 master weights and optimizer state on the CPU, for backbones too large to fine-tune on one GPU.

    The GPU holds the large trainable weights in bf16 only. Per large parameter the CPU holds an fp32 master copy, an
    fp32 gradient accumulator and the Adam moments. An optimizer step moves the gradients to the CPU, runs fused AdamW
    on the masters and writes the masters back to the GPU rounded to bf16, so updates smaller than the bf16 resolution
    still add up in the masters. Parameters that are not bf16 (norms, small tensors, new heads) are stepped on the GPU
    by a regular AdamW.

    Gradients:
        offload_gradients=False  bf16 gradients accumulate on the GPU and move to the CPU once per optimizer step.
        offload_gradients=True   every parameter's gradient moves to the CPU accumulator (fp32) as soon as backward
                                 has produced it and is freed on the GPU: no gradient memory on the GPU, but one
                                 transfer of all gradients per backward pass. Gradient clipping then happens here
                                 (max_grad_norm), since the trainer no longer sees the gradients.

    The CPU masters and Adam moments are not part of state_dict() (hundreds of GB for a 35B backbone): a resumed run
    starts them again from the checkpoint's weights.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        offload_gradients: bool = False,
        max_grad_norm: float | None = None,
    ):
        # Optimizer.__init__ is skipped on purpose (as in torchao's CPUOffloadOptimizer): the two inner optimizers
        # own the parameter groups; subclassing keeps LR schedulers and accelerate working.
        groups = list(params)
        if groups and not isinstance(groups[0], dict):
            groups = [{"params": groups}]
        adam_kwargs = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        self.defaults = dict(adam_kwargs)
        self.offload_gradients = offload_gradients
        self.max_grad_norm = max_grad_norm

        self._host = {}  # device parameter -> fp32 master on the CPU (its .grad is the accumulator)
        self._stage = {}  # device parameter -> pinned CPU buffer in the device dtype, for both transfer directions
        self._pending = {}  # device parameter -> event of a gradient transfer that is not accumulated yet
        self._accumulated = set()  # device parameters whose accumulator holds gradients of the current step
        host_groups, device_groups = [], []
        for group in groups:
            options = {key: value for key, value in group.items() if key != "params"}
            host_params, device_params = [], []
            for param in group["params"]:
                if not param.requires_grad:
                    continue
                if param.is_cuda and param.dtype == torch.bfloat16:
                    host = param.detach().to("cpu", torch.float32)
                    host.grad = torch.zeros_like(host)
                    self._host[param] = host
                    self._stage[param] = torch.empty(param.shape, dtype=param.dtype).pin_memory()
                    host_params.append(host)
                    if offload_gradients:
                        param.register_post_accumulate_grad_hook(self._offload_hook)
                else:
                    device_params.append(param)
            if host_params:
                host_groups.append({**options, "params": host_params})
            if device_params:
                device_groups.append({**options, "params": device_params})
        if not host_groups:
            raise ValueError("CPUOffloadAdamW found no trainable bf16 CUDA parameters to offload.")

        self._stream = torch.cuda.Stream()
        self.host_optimizer = torch.optim.AdamW(host_groups, fused=True, **adam_kwargs)
        self.device_optimizer = torch.optim.AdamW(device_groups, **adam_kwargs) if device_groups else None
        offloaded = sum(host.numel() for host in self._host.values())
        print(
            f"CPUOffloadAdamW: {offloaded / 1e9:.2f}B parameters in {len(self._host)} tensors have fp32 masters and "
            f"Adam state on the CPU (~{offloaded * 18 / 1e9:.0f} GB RAM); gradients "
            + ("move to the CPU after every backward pass" if offload_gradients else "accumulate on the GPU")
        )

    @property
    def param_groups(self):
        groups = list(self.host_optimizer.param_groups)
        if self.device_optimizer is not None:
            groups += self.device_optimizer.param_groups
        return groups

    def _send_grad(self, param):
        """Start the asynchronous copy of param.grad into its pinned staging buffer."""
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            self._stage[param].copy_(param.grad, non_blocking=True)
        self._pending[param] = self._stream.record_event()

    def _accumulate(self, param):
        """Add a transferred gradient to the fp32 accumulator of the master."""
        event = self._pending.pop(param, None)
        if event is None:
            return
        event.synchronize()
        host = self._host[param]
        if param in self._accumulated:
            host.grad.add_(self._stage[param].float())
        else:
            host.grad.copy_(self._stage[param])
            self._accumulated.add(param)

    def _offload_hook(self, param):
        if param.grad is None:
            return
        self._accumulate(param)  # the staging buffer may still hold the previous backward pass
        self._send_grad(param)
        param.grad.record_stream(self._stream)
        param.grad = None

    def _clip(self):
        device_grads = []
        if self.device_optimizer is not None:
            device_grads = [
                p.grad for g in self.device_optimizer.param_groups for p in g["params"] if p.grad is not None
            ]
        total = sum(float(self._host[param].grad.norm()) ** 2 for param in self._accumulated)
        total += sum(float(grad.float().norm()) ** 2 for grad in device_grads)
        norm = total**0.5
        if norm > self.max_grad_norm:
            scale = self.max_grad_norm / (norm + 1e-6)
            for param in self._accumulated:
                self._host[param].grad.mul_(scale)
            for grad in device_grads:
                grad.mul_(scale)
        self.last_grad_norm = norm

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None

        if not self.offload_gradients:
            for param in self._host:
                if param.grad is not None:
                    self._send_grad(param)
        for param in list(self._pending):
            self._accumulate(param)
        if self.offload_gradients and self.max_grad_norm:
            self._clip()

        if self.device_optimizer is not None:
            self.device_optimizer.step()

        # A master without a gradient in this step must not move (weight decay, momentum): hide its accumulator
        skipped = [host for param, host in self._host.items() if param not in self._accumulated]
        saved = [host.grad for host in skipped]
        for host in skipped:
            host.grad = None
        self.host_optimizer.step()
        for host, grad in zip(skipped, saved):
            host.grad = grad

        for param in self._accumulated:
            stage = self._stage[param]
            stage.copy_(self._host[param])  # fp32 master -> bf16
            with torch.cuda.stream(self._stream):
                param.copy_(stage, non_blocking=True)
        self._stream.synchronize()  # weights are on the GPU before the next forward pass
        self._accumulated.clear()
        return loss

    def zero_grad(self, set_to_none: bool = True):
        # CPU accumulators are overwritten by the first gradient of the next step
        for param in self._host:
            param.grad = None
        if self.device_optimizer is not None:
            self.device_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"device": self.device_optimizer.state_dict() if self.device_optimizer is not None else None}

    def load_state_dict(self, state_dict):
        if self.device_optimizer is not None and state_dict.get("device") is not None:
            self.device_optimizer.load_state_dict(state_dict["device"])


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: str | None = field(default=None)
    optim: str = field(default="adamw_torch")
    # GLiClass models take **kwargs, so the forward signature cannot tell which columns are unused
    # (plain-dict samples, e.g. multi-modal ones, would otherwise lose every key)
    remove_unused_columns: bool = field(default=False)
    others_lr: float | None = None
    others_weight_decay: float | None = 0.0
    recurrent_lr: float | None = field(
        default=None, metadata={"help": "Learning rate for the decoder-kv scorer's recurrent reasoning cell."}
    )

    use_ewc: bool = field(
        default=False, metadata={"help": "Whether to use Elastic Weight Consolidation (EWC) for continual learning."}
    )
    ewc_lambda: float = field(
        default=100.0, metadata={"help": "Lambda parameter for EWC penalty. Higher values = more regularization."}
    )
    ewc_fisher_samples: int | None = field(
        default=None, metadata={"help": "Number of samples to use for Fisher information estimation. None = use all."}
    )
    ewc_normalize_fisher: bool = field(
        default=True, metadata={"help": "Whether to normalize Fisher information values."}
    )
    ewc_gamma: float = field(default=0.95, metadata={"help": "Decay factor for Online EWC."})

    save_optimizer_state: bool = field(
        default=True,
        metadata={
            "help": "Save optimizer/scheduler state in checkpoints. Set False for large models to save disk space."
        },
    )
    save_trainable_only: bool = field(
        default=False,
        metadata={"help": "Checkpoints hold only the parameters that train (trainable.safetensors), e.g. LoRA."},
    )
    cpu_offload_optimizer: bool = field(
        default=False,
        metadata={
            "help": "AdamW with fp32 master weights and state on the CPU for the bf16 parameters on the GPU "
            "(see CPUOffloadAdamW); `optim` is ignored."
        },
    )
    cpu_offload_gradients: bool = field(
        default=False,
        metadata={"help": "With cpu_offload_optimizer: move gradients to the CPU after every backward pass."},
    )


class Trainer(transformers.Trainer):
    """Extended Trainer with EWC support for continual learning."""

    def __init__(self, ewc: EWC | None = None, prev_dataset=None, *args, **kwargs):
        """Initialize Trainer with optional EWC support.

        Args:
            ewc: Pre-initialized EWC object (optional)
            prev_dataset: Previous dataset for EWC initialization (optional)
            *args: Arguments passed to parent Trainer
            **kwargs: Keyword arguments passed to parent Trainer
        """
        super().__init__(*args, **kwargs)

        # Ensure use_apex is set for compatibility with different transformers versions
        if not hasattr(self, "use_apex"):
            self.use_apex = False

        self.ewc = ewc
        self.prev_dataset = prev_dataset
        self._ewc_initialized = ewc is not None
        # running sums of per-step losses of recurrent scorers, flushed in log()
        self._recurrent_loss_sums = {}

    def _maybe_initialize_ewc(self):
        """Initialize EWC if needed and not already initialized."""
        if self._ewc_initialized or not self.args.use_ewc:
            return

        if self.prev_dataset is None:
            print("Warning: EWC is enabled but no previous dataset provided. Skipping EWC initialization.")
            return

        print(f"Initializing EWC with lambda={self.args.ewc_lambda}...")

        # Get the data collator
        data_collator = self.data_collator

        # Determine device
        device = (
            self.model.device
            if hasattr(self.model, "device")
            else (next(self.model.parameters()).device if list(self.model.parameters()) else "cpu")
        )

        # Create EWC instance
        ewc_kwargs = {
            "model": self.model,
            "dataset": self.prev_dataset,
            "data_collator": data_collator,
            "device": str(device),
            "ewc_lambda": self.args.ewc_lambda,
            "num_samples": self.args.ewc_fisher_samples,
            "normalize_fisher": self.args.ewc_normalize_fisher,
        }

        self.ewc = EWC(**ewc_kwargs)
        self._ewc_initialized = True
        print("EWC initialization complete.")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute loss with optional EWC penalty.

        Args:
            model: The model
            inputs: Input batch
            return_outputs: Whether to return model outputs
            **kwargs: Additional arguments

        Returns:
            Loss tensor, or tuple of (loss, outputs) if return_outputs=True
        """
        # Get base loss from parent
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        self._track_recurrent_losses(model, outputs)

        # Add EWC penalty if enabled
        if self.ewc is not None and self.args.use_ewc:
            batch_size = inputs.get("input_ids", inputs.get("labels")).shape[0] if isinstance(inputs, dict) else None
            ewc_loss = self.ewc.ewc_loss(batch_size=batch_size)
            loss = loss + ewc_loss

        if return_outputs:
            return loss, outputs
        return loss

    def _track_recurrent_losses(self, model, outputs):
        if not isinstance(outputs, dict) or not model.training:
            return
        for key, prefix in (("recurrent_losses", "loss_step"), ("recurrent_entropies", "entropy_step")):
            values = outputs.get(key)
            if values is None:
                continue
            for step, value in enumerate(values.tolist(), start=1):
                total, count = self._recurrent_loss_sums.get((prefix, step), (0.0, 0))
                self._recurrent_loss_sums[(prefix, step)] = (total + value, count + 1)

    def log(self, logs, *args, **kwargs):
        """Add mean per-step losses and label entropies of recurrent scorers to training logs."""
        if "loss" in logs and self._recurrent_loss_sums:
            for (prefix, step), (total, count) in sorted(self._recurrent_loss_sums.items()):
                logs[f"{prefix}_{step}"] = round(total / count, 4)
            self._recurrent_loss_sums = {}
        return super().log(logs, *args, **kwargs)

    def train(self, *args, **kwargs):
        """Train with EWC initialization."""
        # Initialize EWC before training starts
        self._maybe_initialize_ewc()
        return super().train(*args, **kwargs)

    def _get_train_sampler(self, train_dataset=None):
        """batch_rebalance: use the dataset's cheap length estimates instead of preprocessing every sample."""
        train_dataset = train_dataset if train_dataset is not None else self.train_dataset
        if getattr(self.args, "train_sampling_strategy", None) != "batch_rebalance" or not hasattr(
            train_dataset, "estimate_lengths"
        ):
            return super()._get_train_sampler(train_dataset)
        try:
            from transformers.trainer_pt_utils import BatchRebalanceSampler
        except ImportError as e:
            raise ImportError(
                "train_sampling_strategy='batch_rebalance' requires transformers>=5.17.0 "
                f"(installed: {transformers.__version__}). Upgrade with `uv pip install -U 'transformers>=5.17.0'`."
            ) from e

        lengths = train_dataset.estimate_lengths()
        world_size = max(1, self.args.world_size)
        grad_accum = self.args.gradient_accumulation_steps
        return BatchRebalanceSampler(
            lengths=lengths,
            effective_batch_size=self.args.train_batch_size * grad_accum * world_size,
            dp_size=world_size,
            grad_accum=grad_accum,
            rank=self.args.process_index if world_size > 1 else 0,
            seed=self.args.data_seed if self.args.data_seed is not None else self.args.seed,
            drop_last=self.args.dataloader_drop_last,
        )

    def training_step(self, model, inputs, *args, **kwargs) -> torch.Tensor:
        """
        Perform a training step on a batch of inputs.

        Subclass and override to inject custom behavior.

        Args:
            model (`nn.Module`):
                The model to train.
            inputs (`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument `labels`. Check your model's documentation for all accepted arguments.

        Return:
            `torch.Tensor`: The tensor with training loss on this batch.
        """
        pin_training_thread()
        model.train()
        try:
            if "labels_text" in inputs:
                inputs.pop("labels_text")
            if "input_texts" in inputs:
                inputs.pop("input_texts")
            inputs = self._prepare_inputs(inputs)

            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)

            if getattr(self.args, "train_sampling_strategy", None) == "batch_rebalance":
                # micro-batches differ in size: weight their mean losses so that every record counts the same
                loss = loss * (inputs["input_ids"].shape[0] / self.args.train_batch_size)

            del inputs

            kwargs = {}

            if self.args.n_gpu > 1:
                loss = loss.mean()  # mean() to average on multi-gpu parallel training

            if self.use_apex and _has_apex:
                with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                self.accelerator.backward(loss, **kwargs)

            return loss.detach() / self.args.gradient_accumulation_steps
        except Exception as e:
            print(f"Skipping iteration due to error: {e}")
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            return torch.tensor(0.0, requires_grad=True).to(model.device)

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, torch.Tensor | Any],
        prediction_loss_only: bool,
        ignore_keys: List[str] | None = None,
    ) -> Tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """
        Perform an evaluation step on model using inputs.
        Subclass and override to inject custom behavior.

        Args:
            model (nn.Module):
                The model to evaluate.
            inputs (Dict[str, Union[torch.Tensor, Any]]):
                The inputs and targets of the model.
                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument labels. Check your model's documentation for all accepted arguments.
            prediction_loss_only (bool):
                Whether or not to return the loss only.
            ignore_keys (List[str], *optional*):
                A list of keys in the output of your model (if it is a dictionary) that should be ignored when
                gathering predictions.

        Return:
            Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]: A tuple with the loss,
            logits and labels (each being optional).
        """
        try:
            with torch.no_grad():
                if "labels_text" in inputs:
                    inputs.pop("labels_text")
                if "input_texts" in inputs:
                    inputs.pop("input_texts")
                loss = None
                with self.compute_loss_context_manager():
                    try:
                        outputs = model(**inputs)
                    except Exception as e:
                        raise RuntimeError(f"Error during model forward pass: {e!s}") from e

                if not hasattr(outputs, "loss"):
                    raise AttributeError("Model output does not contain 'loss' attribute")
                loss = outputs.loss

                if not hasattr(outputs, "logits"):
                    raise AttributeError("Model output does not contain 'logits' attribute")
                logits = outputs.logits

                if "labels" not in inputs:
                    raise KeyError("'labels' not found in input dictionary")
                labels = inputs["labels"]

            if prediction_loss_only:
                return (loss, None, None)
            return (loss, logits, labels)

        except Exception as e:
            print(f"An error occurred during prediction step: {e!s}")
            return (None, None, None)

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        if not (self.args.save_trainable_only and _internal_call):
            return super().save_model(output_dir, _internal_call=_internal_call)
        from safetensors.torch import save_file

        os.makedirs(output_dir, exist_ok=True)
        trainable = {
            name: param.detach().cpu().contiguous()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        save_file(trainable, os.path.join(output_dir, "trainable.safetensors"))

    def _save_checkpoint(self, model, trial=None, **kwargs):
        super()._save_checkpoint(model, trial=trial, **kwargs)
        if not self.args.save_optimizer_state:
            import glob

            checkpoint_folder = f"checkpoint-{self.state.global_step}"
            output_dir = os.path.join(self.args.output_dir, checkpoint_folder)
            # remove optimizer / scheduler / scaler / accelerator state files
            for pattern in ["optimizer.pt", "scheduler.pt", "scaler.pt", "optimizer_*", "random_states_*"]:
                for f in glob.glob(os.path.join(output_dir, pattern)):
                    os.remove(f)
            # accelerator saves a subfolder for optimizer state
            accel_state = os.path.join(output_dir, "optimizer.bin")
            if os.path.exists(accel_state):
                os.remove(accel_state)

    def create_optimizer(self):
        """
        Setup the optimizer.

        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            # e.g. a partly frozen embedding matrix: decay would also shrink the frozen rows
            no_decay = getattr(opt_model, "no_weight_decay_param_names", set())
            decay_parameters = [name for name in decay_parameters if name not in no_decay]
            if self.args.others_lr is not None:
                # the pretrained backbone gets learning_rate, new heads get others_lr; decoder-kv names its
                # backbone decoder_model, and its scorer's scorer_encoder is a new head, not the backbone
                encoder_parameters = [
                    name
                    for name, _ in opt_model.named_parameters()
                    if ("encoder" in name or "decoder_model" in name) and "scorer" not in name
                ]
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n not in encoder_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.others_weight_decay,
                        "lr": self.args.others_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n not in encoder_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                        "lr": self.args.others_lr,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n in decay_parameters and n in encoder_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and n in encoder_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [
                            p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if (n not in decay_parameters and p.requires_grad)
                        ],
                        "weight_decay": 0.0,
                    },
                ]

            if getattr(self.args, "recurrent_lr", None) is not None:
                optimizer_grouped_parameters = self._split_recurrent_groups(opt_model, optimizer_grouped_parameters)

            optimizer_grouped_parameters = [group for group in optimizer_grouped_parameters if group["params"]]

            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            if self.is_deepspeed_enabled and self.accelerator.state.deepspeed_plugin.hf_ds_config.is_offload():
                # ZeRO offload keeps optimizer states on CPU, which needs DeepSpeed's CPU implementation of Adam
                from deepspeed.ops.adam import DeepSpeedCPUAdam

                optimizer_cls = DeepSpeedCPUAdam
                optimizer_kwargs = {
                    "lr": self.args.learning_rate,
                    "betas": (self.args.adam_beta1, self.args.adam_beta2),
                    "eps": self.args.adam_epsilon,
                    "adamw_mode": True,
                }

            if self.args.cpu_offload_optimizer:
                optimizer_cls = CPUOffloadAdamW
                optimizer_kwargs = {
                    "lr": self.args.learning_rate,
                    "betas": (self.args.adam_beta1, self.args.adam_beta2),
                    "eps": self.args.adam_epsilon,
                    "offload_gradients": self.args.cpu_offload_gradients,
                }
                if self.args.cpu_offload_gradients:
                    # the gradients leave the GPU during backward: the optimizer clips them on the CPU instead
                    optimizer_kwargs["max_grad_norm"] = self.args.max_grad_norm
                    self.args.max_grad_norm = 0.0

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            if "bitsandbytes" in str(optimizer_cls) and optimizer_kwargs.get("optim_bits") == 8:
                # mirror transformers.Trainer.create_optimizer: keep embedding optimizer states in 32-bit for stability
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        manager.register_module_override(module, "weight", {"optim_bits": 32})

        return self.optimizer

    def _split_recurrent_groups(self, model, groups):
        """Move reasoning-cell parameters into their own groups with args.recurrent_lr."""
        recurrent_ids = {id(p) for name, p in model.named_parameters() if "reasoning_cell" in name}
        split = []
        for group in groups:
            kept = [p for p in group["params"] if id(p) not in recurrent_ids]
            moved = [p for p in group["params"] if id(p) in recurrent_ids]
            split.append({**group, "params": kept})
            if moved:
                split.append({**group, "params": moved, "lr": self.args.recurrent_lr})
        return split


@dataclass
class RLTrainerConfig(TrainingArguments):
    cliprange: float = field(
        default=0.2,
        metadata={"help": "Clip range."},
    )
    num_rl_iters: int = field(
        default=3,
        metadata={"help": "Number of RL iterations."},
    )
    gamma: float = field(
        default=-1,
        metadata={"help": "Focal loss gamma."},
    )
    alpha: float = field(
        default=-1,
        metadata={"help": "Focal loss alpha."},
    )
    labels_smoothing: float = field(default=-1, metadata={"help": "Labels smoothing factor."})
    entropy_beta: float = field(default=-1, metadata={"help": "Coeficient of entropy factor."})
    kl_beta: float = field(default=-1, metadata={"help": "Coeficient of KL-divergence factor."})
    get_actions: str = field(
        default="bernoulli",
        metadata={"help": "How to get actions of a model, default is `bernoulli`, another option is `threshold`"},
    )
    threshold: float = field(
        default=0.5,
        metadata={"help": "Threshold value for predictions."},
    )


class RLTrainer(Trainer):
    def __init__(
        self,
        value_model: torch.nn.Module | None = None,
        reference_model: ZeroShotClassificationPipeline | TransformersClassificationPipeline | None = None,
        reward_components: List[Tuple[str, Callable]] | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if value_model is not None:
            self.value_model = value_model.to(self.model.device)
        self.reference_model = reference_model
        if reward_components is None:
            reward_components = [("f1", default_f1_reward)]
        self.reward_components = reward_components
        self._init_metrics()

    def _init_metrics(self):
        self.metrics = {
            "total_loss": [],
            "advantages": [],
        }
        # Initialize metrics for each reward component
        for name, _ in self.reward_components.items():
            self.metrics[f"reward_{name}"] = []

    def compute_rewards(
        self, probs: torch.Tensor, actions: torch.Tensor, original_targets: torch.Tensor, valid_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        rewards = {}
        total_reward = 0.0
        for name, reward_fn in self.reward_components.items():
            component = reward_fn(probs, actions, original_targets, valid_mask)
            rewards[name] = component
            total_reward += component
        rewards["total_reward"] = total_reward
        return rewards

    def get_reference_scores(self, input_texts, labels_text):
        if input_texts is None or labels_text is None:
            return None
        all_scores = []
        with torch.no_grad():
            if isinstance(self.reference_model, ZeroShotClassificationPipeline):
                results = self.reference_model(input_texts, labels_text, threshold=0.0)
                for id, result in enumerate(results):
                    label2score = {item["label"]: item["score"] for item in result}
                    label_scores = [label2score[label] for label in labels_text[id]]
                    all_scores.append(label_scores)
            elif isinstance(self.reference_model, TransformersClassificationPipeline):
                for text, labels in zip(input_texts, labels_text):
                    result = self.reference_model(text, labels)
                    label2score = dict(zip(result["labels"], result["scores"]))
                    label_scores = [label2score[label] for label in labels_text[id]]
                    all_scores.append(label_scores)
            else:
                raise NotImplementedError("This classification pipelines is not supported as a reference model.")
        max_length = max(len(seq) for seq in all_scores)
        all_scores = torch.FloatTensor([seq + [0] * (max_length - len(seq)) for seq in all_scores]).to(
            self.model.device
        )
        return all_scores

    def compute_loss(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        log_prob_prev: torch.Tensor | None = None,
        value_outputs: torch.Tensor | None = None,
        reference_probs: torch.Tensor | None = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        valid_mask = targets != -100
        original_targets = targets.clone()

        probs = torch.sigmoid(inputs)

        if self.args.get_actions == "bernoulli":
            actions = torch.bernoulli(probs).detach()
        else:
            actions = (probs > self.args.threshold).float().detach()

        with torch.no_grad():
            metrics = self.compute_rewards(probs, actions, original_targets, valid_mask)

        reward = metrics["total_reward"]

        if value_outputs is not None:
            state_values = value_outputs.logits[:, 0].unsqueeze(-1)  # Using first token logits as value prediction
            value_loss = torch.nn.functional.mse_loss(state_values, reward.detach())
        else:
            state_values = reward.mean()
            value_loss = torch.tensor(0.0).to(inputs.device)

        advantages = (reward - state_values).detach()
        self.metrics["advantages"].append(advantages.mean().item())

        for name, _ in self.reward_components.items():
            key = f"reward_{name}"
            self.metrics[key].append(metrics[name].mean().item())

        if self.args.label_smoothing_factor > 0:
            smoothed_actions = actions * (1 - self.args.label_smoothing_factor) + 0.5 * self.args.label_smoothing_factor
            log_prob_current = smoothed_actions * torch.log(probs + 1e-8) + (1 - smoothed_actions) * torch.log(
                1 - probs + 1e-8
            )
        else:
            log_prob_current = actions * torch.log(probs + 1e-8) + (1 - actions) * torch.log(1 - probs + 1e-8)

        if log_prob_prev is None:
            log_prob_prev = log_prob_current.detach()

        log_probs_diff = log_prob_current - log_prob_prev
        ratio = torch.exp(log_probs_diff)

        cliprange = self.args.cliprange
        per_label_loss1 = ratio * advantages
        per_label_loss2 = torch.clamp(ratio, 1 - cliprange, 1 + cliprange) * advantages
        loss_elements = -torch.min(per_label_loss1, per_label_loss2)

        loss_elements = loss_elements * valid_mask
        self.metrics["total_loss"].append(loss_elements.mean().item())

        if self.args.gamma > 0:
            p_t = probs * original_targets + (1 - probs) * (1 - original_targets)
            loss_elements = loss_elements * (p_t**self.args.gamma)

        if self.args.alpha >= 0:
            alpha_t = self.args.alpha * original_targets + (1 - self.args.alpha) * (1 - original_targets)
            loss_elements = alpha_t * loss_elements

        loss = loss_elements.sum() / valid_mask.shape[0] + value_loss

        if reference_probs is not None:
            ref_per_token_logps = torch.log(reference_probs + 1e-8)
            per_token_logps = log_prob_current
            per_label_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )
            per_label_kl = per_label_kl * valid_mask
            kl_loss = self.args.kl_beta * per_label_kl.mean()
            loss = loss + kl_loss

        if self.args.entropy_beta:
            entropy = -(probs * torch.log(probs + 1e-8) + (1 - probs) * torch.log(1 - probs + 1e-8))
            loss = loss + self.args.entropy_beta * entropy.mean()

        return loss, log_prob_current

    def _inner_training_loop(self, *args, **kwargs):
        self.create_optimizer()
        if self.value_model is not None:
            value_optimizer = torch.optim.Adam(self.value_model.parameters(), lr=self.args.learning_rate)
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        model = self.model
        dataloader = self.get_train_dataloader()
        device = accelerator.device

        num_local_steps = len(dataloader)
        num_iters = args.num_train_epochs * num_local_steps
        pbar = tqdm(total=num_iters, desc="Training iterations")
        self._init_metrics()

        for epoch in range(args.num_train_epochs):
            self._init_metrics()
            model.train()
            if self.value_model is not None:
                self.value_model.train()

            for step, inputs in enumerate(dataloader):
                global_step = step + epoch * num_local_steps

                inputs = self._prepare_inputs(inputs)
                labels = inputs.pop("labels").to(device)
                if "labels_text" in inputs:
                    labels_text = inputs.pop("labels_text")
                else:
                    labels_text = None
                if "input_texts" in inputs:
                    input_texts = inputs.pop("input_texts")
                else:
                    input_texts = None
                prev_logps = None
                for _iter in range(args.num_rl_iters):
                    try:
                        outputs = model(**inputs)
                        logits = outputs.logits
                        if self.value_model is not None:
                            value_outputs = self.value_model(**inputs)
                        else:
                            value_outputs = None
                        if self.reference_model is not None:
                            reference_probs = self.get_reference_scores(input_texts, labels_text)
                        else:
                            reference_probs = None
                        loss, current_logps = self.compute_loss(
                            logits,
                            labels,
                            log_prob_prev=prev_logps,
                            value_outputs=value_outputs,
                            reference_probs=reference_probs,
                        )
                    except Exception as e:
                        print(f"An error occurred during training step: {e!s}")
                        del inputs
                        model.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        break

                    accelerator.backward(loss)
                    if self.args.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), self.args.max_grad_norm)
                        if self.value_model is not None:
                            torch.nn.utils.clip_grad_norm_(self.value_model.parameters(), self.args.max_grad_norm)

                    optimizer.step()
                    optimizer.zero_grad()
                    if self.value_model is not None:
                        value_optimizer.step()
                        value_optimizer.zero_grad()

                    prev_logps = current_logps.detach()

                if global_step % args.logging_steps == 0:
                    self.log_metrics()

                if args.save_steps is not None and global_step % args.save_steps == 0:
                    self._save_checkpoint(model, step=global_step)

                pbar.set_postfix(epoch=epoch, step=step)
                pbar.update(1)

            if args.evaluation_strategy == "epoch":
                self.evaluate()

    def log_metrics(self):
        logged_metrics = {
            "loss": np.mean(self.metrics["total_loss"]),
            "advantages": np.mean(self.metrics["advantages"]),
        }
        # Add user reward components
        for name, _ in self.reward_components.items():
            key = f"reward_{name}"
            logged_metrics[key] = np.mean(self.metrics[key])
        self.log(logged_metrics)
        self._init_metrics()

    def _save_checkpoint(self, model, step=None):
        checkpoint_dir = f"checkpoint-{step}" if step else "final_model"
        output_dir = os.path.join(self.args.output_dir, checkpoint_dir)
        os.makedirs(output_dir, exist_ok=True)
        model.save_pretrained(output_dir)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)
        print(f"Checkpoint saved to {output_dir}")


# ----------------------------------------------------------------------------------------------------------------------
# Fine-tuning helpers for decoder-kv models: special tokens, freezing the backbone, LoRA adapters and memory-saving
# weight casts. train.py uses them; they work on any GLiClassModel built in Python as well:
#
#     from gliclass.training import add_lora, merge_lora
#     add_lora(model, rank=16, bf16=True)    # freeze the decoder, train adapters + scorer + special-token rows
#     ...                                    # train
#     merge_lora(model)                      # fold the adapters in; save_pretrained gives a plain GLiClass model
# ----------------------------------------------------------------------------------------------------------------------


def check_added_tokens(text_tokenizer, words):
    """Fail loudly when a tokenizer cannot add tokens, e.g. Qwen4's remote-code tokenizer (Qwen4Tokenizer): there
    len() does not grow and a second add_tokens call reuses the id of the first added token, so <<TASK>> would get
    the id of <<LABEL>>. Use the repository's conventional tokenizer (tokenizer-compat) instead.
    """
    ids = [text_tokenizer.convert_tokens_to_ids(word) for word in words]
    known = {
        word: text_tokenizer.convert_tokens_to_ids(word)
        for word in ("<<LABEL>>", "<<SEP>>", "<<EXAMPLE>>", TASK_TOKEN)
        if word in text_tokenizer.get_vocab()
    }
    if len(set(known.values())) < len(known) or any(i is None or i >= len(text_tokenizer) for i in ids):
        raise ValueError(
            f"{type(text_tokenizer).__name__} did not add {words} as distinct tokens "
            f"({known}, len {len(text_tokenizer)}). "
            "Load the backbone's conventional tokenizer, e.g. AutoTokenizer.from_pretrained(name, "
            "subfolder='tokenizer-compat') (gliclass.multimodal.load_processor picks it automatically)."
        )


SPECIAL_TOKEN_INIT_WORDS = {"<<LABEL>>": "label", "<<SEP>>": "text", "<<EXAMPLE>>": "example", "<<TASK>>": "task"}


def init_special_token_embeddings(embeddings, text_tokenizer, new_ids, num_pretrained_rows):
    """Initialize the rows of newly added special tokens from the embedding of a descriptive word.

    Rows of new tokens are either mean-initialized by resize_token_embeddings or, when the backbone
    has spare vocabulary rows (e.g. deberta-v2-xxlarge), left as never-trained pretrained rows that
    look like [PAD]. Either way <<LABEL>>, <<SEP>> and <<EXAMPLE>> start nearly identical to each other
    and with a much smaller norm than real tokens. Seeding each from a distinct word ("label", "text",
    "example") and rescaling to the median norm of the pretrained vocabulary keeps them distinguishable.
    """
    weight = embeddings.weight
    with torch.no_grad():
        target_norm = weight[:num_pretrained_rows].float().norm(dim=-1).median()
        for token, token_id in new_ids.items():
            word = SPECIAL_TOKEN_INIT_WORDS.get(token, token.strip("<>").lower())
            word_ids = [
                i for i in text_tokenizer(word, add_special_tokens=False)["input_ids"] if i < num_pretrained_rows
            ]
            if not word_ids:
                continue
            vector = weight[word_ids].float().mean(dim=0)
            weight[token_id] = (vector * target_norm / vector.norm()).to(weight.dtype)
            print(f'Initialized {token} (id {token_id}) from "{word}" embedding, norm {target_norm:.3f}')


def add_task_token(model, tokenizer):
    """Give the model the <<TASK>> token of multi-task prompts (see gliclass.data_processing.format_labels).

    A checkpoint trained without it gets one more embedding row, initialized like the other special tokens.
    """
    text_tokenizer = get_tokenizer(tokenizer)
    if TASK_TOKEN not in text_tokenizer.get_vocab():
        num_pretrained_rows = len(text_tokenizer)
        text_tokenizer.add_tokens([TASK_TOKEN], special_tokens=True)
        check_added_tokens(text_tokenizer, [TASK_TOKEN])
        embeddings = model.resize_token_embeddings(len(text_tokenizer))
        init_special_token_embeddings(
            embeddings,
            text_tokenizer,
            {TASK_TOKEN: text_tokenizer.convert_tokens_to_ids(TASK_TOKEN)},
            num_pretrained_rows,
        )
    model.config.task_token_index = text_tokenizer.convert_tokens_to_ids(TASK_TOKEN)
    print(f"Multi-task prompts enabled: {TASK_TOKEN} is token {model.config.task_token_index}")


def freeze_decoder(model, train_last_layers=None):
    """decoder-kv: freeze the decoder backbone, train only the scorer.

    Without train_last_layers the rows of the special tokens (<<LABEL>>, <<SEP>>, <<EXAMPLE>>) are new, so they
    stay trainable: their gradients pass through a row mask and the embedding matrix is kept out of weight decay,
    so every pretrained row stays exactly as loaded.

    With train_last_layers (a fraction) the last layers of the decoder and its final norm train too. The input of
    the first trainable layer is detached, so the backward pass stops there instead of running through all frozen
    layers; the special token rows then stay at their initial values.
    """
    decoder = getattr(model.model, "decoder_model", None)
    if decoder is None:
        raise ValueError("--freeze_decoder / --train_last_layers require --architecture_type decoder-kv")
    decoder.requires_grad_(False)
    # the gates of the right-to-left linear-attention passes are new parameters: a frozen backbone still learns
    # how much of them to use (see gliclass.bidirectional)
    for gate in backward_gates(decoder):
        gate.requires_grad_(True)

    if train_last_layers is not None:
        if not 0 < train_last_layers <= 1:
            raise ValueError(f"--train_last_layers must be in (0, 1], got {train_last_layers}")
        text_model = getattr(decoder, "language_model", decoder)
        layers = text_model.layers
        num_trainable = math.ceil(train_last_layers * len(layers))
        first_trainable = len(layers) - num_trainable
        for layer in layers[first_trainable:]:
            layer.requires_grad_(True)
        if getattr(text_model, "norm", None) is not None:
            text_model.norm.requires_grad_(True)

        # gradient checkpointing makes the embedding output require grad (enable_input_require_grads),
        # which would otherwise backpropagate through all frozen layers for nothing
        def detach_hidden_states(_module, args, kwargs):
            if args:
                return (args[0].detach(), *args[1:]), kwargs
            return args, {**kwargs, "hidden_states": kwargs["hidden_states"].detach()}

        layers[first_trainable].register_forward_pre_hook(detach_hidden_states, with_kwargs=True)
        trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
        total = sum(param.numel() for param in model.parameters())
        print(
            f"Decoder frozen except its last {num_trainable} of {len(layers)} layers "
            f"(layers {first_trainable}-{len(layers) - 1}) and final norm: "
            f"{trainable / 1e6:.1f}M of {total / 1e6:.1f}M parameters receive gradients"
        )
        return

    config = model.config
    special_ids = sorted(
        {
            index
            for index in (
                config.class_token_index,
                config.text_token_index,
                config.example_token_index,
                getattr(config, "sep_token_index", None),
                getattr(config, "task_token_index", None),
            )
            if index is not None and index >= 0
        }
    )
    embeddings = decoder.get_input_embeddings().weight
    special_ids = [index for index in special_ids if index < embeddings.shape[0]]
    if special_ids:
        mask = torch.zeros(embeddings.shape[0], 1, device=embeddings.device, dtype=embeddings.dtype)
        mask[special_ids] = 1.0
        embeddings.requires_grad_(True)
        embeddings.register_hook(lambda grad: grad * mask.to(grad.device, grad.dtype))
        model.no_weight_decay_param_names = {name for name, param in model.named_parameters() if param is embeddings}

    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad and param is not embeddings)
    trainable += len(special_ids) * embeddings.shape[1]
    total = sum(param.numel() for param in model.parameters())
    print(
        f"Decoder frozen (special token rows {special_ids} stay trainable): "
        f"{trainable / 1e6:.1f}M of {total / 1e6:.1f}M parameters receive gradients"
    )


# attention, linear-attention and dense MLP projections of the Qwen backbones (MoE: the shared expert). The routed
# MoE experts are 3D parameters, not nn.Linear modules: they get adapters only with add_lora(expert_rank=...).
LORA_TARGETS = (
    r".*\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.(shared_expert\.)?(gate|up|down)_proj)"
)
# the 3D weights of the routed experts (e.g. Qwen4-MoE: 256 experts per layer, 8 active per token)
LORA_EXPERT_PARAMETERS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
# rank_pattern / alpha_pattern key: PEFT matches it against the full parameter name, e.g. layers.0.mlp.experts.down_proj
EXPERT_KEY = r"mlp\.experts\.(gate_up_proj|down_proj)"


def add_lora(
    model, rank, alpha=None, dropout=0.0, targets=LORA_TARGETS, bf16=False, expert_rank=None, expert_alpha=None
):
    """decoder-kv: freeze the decoder and train LoRA adapters on its linear layers (plus the scorer and, as with
    --freeze_decoder, the rows of the special tokens). With bf16 the frozen base weights are stored in bf16.

    With expert_rank the routed MoE experts get adapters as well: every expert has its own rank-expert_rank pair on
    its gate_up_proj and down_proj (PEFT target_parameters). Without them the adapters of an MoE backbone only reach
    the shared expert, a small share of the MLP each token runs through (Qwen4-35B-A3B: 1 of 9 experts).
    """
    from peft import LoraConfig, inject_adapter_in_model

    decoder = getattr(model.model, "decoder_model", None)
    if decoder is None:
        raise ValueError("--lora_rank requires --architecture_type decoder-kv")
    expert_kwargs = {}
    if expert_rank:
        if dropout:
            raise ValueError("--lora_expert_rank needs --lora_dropout 0 (PEFT expert adapters have no dropout)")
        has_experts = [
            name for name, _ in decoder.named_parameters() if any(name.endswith(p) for p in LORA_EXPERT_PARAMETERS)
        ]
        if not has_experts:
            raise ValueError(f"--lora_expert_rank: the decoder has no routed expert weights {LORA_EXPERT_PARAMETERS}")
        expert_kwargs = {
            "target_parameters": list(LORA_EXPERT_PARAMETERS),
            "rank_pattern": {EXPERT_KEY: expert_rank},
            "alpha_pattern": {EXPERT_KEY: expert_alpha or 2 * expert_rank},
        }
    inject_adapter_in_model(
        LoraConfig(r=rank, lora_alpha=alpha or 2 * rank, lora_dropout=dropout, target_modules=targets, **expert_kwargs),
        decoder,
    )
    freeze_decoder(model)
    lora = {name: param for name, param in decoder.named_parameters() if "lora_" in name}
    if not lora:
        raise ValueError(f"--lora_targets matched no linear layer of the decoder: {targets}")
    for param in lora.values():
        param.data = param.data.float()  # PEFT creates adapters in the base weight's dtype, e.g. bf16
        param.requires_grad_(True)
    if bf16:
        cast_frozen_to_bf16(model)
    expert = {name: param for name, param in lora.items() if ".mlp.experts." in name}
    linear_params = sum(p.numel() for name, p in lora.items() if name not in expert) / 1e6
    print(f"LoRA rank {rank}: {linear_params:.1f}M adapter parameters on {(len(lora) - len(expert)) // 2} layers")
    if expert:
        print(
            f"LoRA expert rank {expert_rank}: {sum(p.numel() for p in expert.values()) / 1e6:.1f}M adapter "
            f"parameters on {len(expert) // 2} routed-expert weights"
        )


def merge_lora(model):
    """Fold the adapters into their layers (stored in fp32, so that small updates survive) and drop the adapters.

    The routed-expert adapters are nested: the wrapper of down_proj wraps the one of gate_up_proj, which wraps the
    experts module. Each chain is merged from the outside in and replaced by the experts module.
    """
    from peft.tuners.lora import LoraLayer

    decoder = model.model.decoder_model
    outermost = []  # (parent, attribute, wrapper); inner wrappers of a chain are merged with their outermost one
    for name, module in decoder.named_modules():
        parent_name, _, child_name = name.rpartition(".")
        parent = decoder.get_submodule(parent_name) if parent_name else decoder
        if isinstance(module, LoraLayer) and not isinstance(parent, LoraLayer):
            outermost.append((parent, child_name, module))
    merged = 0
    for parent, child_name, module in outermost:
        base = module.get_base_layer().to(torch.float32)
        layer = module
        while isinstance(layer, LoraLayer):
            layer.merge()
            merged += 1
            layer = layer.base_layer
        setattr(parent, child_name, base)
    print(f"Merged {merged} LoRA adapters into the decoder")


def freeze_ngram_embeddings(model, bf16=False):
    """Freeze n-gram embedding tables, e.g. Qwen4-MoE's per-layer-embedding (PLE) table (20.5B parameters, 41 GB in
    bf16, for Qwen4-35B-A3B). Only the table itself is frozen: the PLE projections, conv and norms keep training if
    their layer does. With bf16 the frozen tables are stored in bf16 (frozen weights never need fp32).
    """
    tables = [module for name, module in model.named_modules() if name.endswith("ngram_embedding")]
    if not tables:
        print("WARNING: --freeze_ngram_embeddings: the model has no n-gram embedding table")
        return
    params = 0
    for module in tables:
        module.requires_grad_(False)
        if bf16:
            module.to(torch.bfloat16)
        params += sum(param.numel() for param in module.parameters())
    print(
        f"Frozen {len(tables)} n-gram embedding table(s): {params / 1e9:.2f}B parameters"
        + (" (stored in bf16)" if bf16 else "")
    )


def cast_trainable_to_bf16(model, minimal_size=4096):
    """Store the large trainable decoder weights (linear, embedding, MoE experts) in bf16 for --cpu_offload_optimizer,
    which keeps their fp32 master copies on the CPU. Norms, convolutions and small tensors stay fp32 on the GPU.
    """
    decoder = model.model.decoder_model
    cast = 0
    for module in decoder.modules():
        if isinstance(module, (nn.Linear, nn.Embedding)) or type(module).__name__.endswith("Experts"):
            for param in module.parameters(recurse=False):
                if param.requires_grad and param.dtype == torch.float32 and param.numel() >= minimal_size:
                    param.data = param.data.to(torch.bfloat16)
                    cast += param.numel()
    print(
        f"Trainable decoder weights stored in bf16 on the GPU: {cast / 1e9:.2f}B parameters ({cast * 2 / 1e9:.1f} GB)"
    )


def _is_decoder_weight_module(module):
    """The modules holding the bulk of a decoder's weights: linear, embedding and MoE expert weights (3D)."""
    return isinstance(module, (nn.Linear, nn.Embedding)) or type(module).__name__.endswith("Experts")


def to_fp32_keep_decoder_weights(model):
    """Cast the model to fp32 except the decoder's linear / embedding / expert weights, which keep their loaded dtype.

    For --bf16 runs whose frozen decoder weights end up in bf16 anyway (LoRA, --train_last_layers): casting the whole
    model to fp32 first needs 4 bytes per parameter in CPU RAM (224 GB for Qwen4-35B-A3B) and gets the process killed
    in a 250 GB container. Call upcast_trainable_decoder_weights once freezing is done: it gives the end state of a
    full fp32 cast followed by cast_frozen_to_bf16.
    """
    decoder = model.model.decoder_model
    keep = {id(p) for m in decoder.modules() if _is_decoder_weight_module(m) for p in m.parameters(recurse=False)}
    for param in model.parameters():
        if id(param) not in keep and param.is_floating_point() and param.dtype != torch.float32:
            param.data = param.data.float()
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.is_floating_point() and buffer.dtype != torch.float32:
                setattr(module, name, buffer.float())
    return model


def upcast_trainable_decoder_weights(model):
    """After freezing: trainable weights (whole modules, so that a layer never mixes dtypes) back to fp32."""
    decoder = model.model.decoder_model
    upcast = 0
    for module in decoder.modules():
        if _is_decoder_weight_module(module) and any(p.requires_grad for p in module.parameters()):
            low = [p for p in module.parameters() if p.is_floating_point() and p.dtype != torch.float32]
            upcast += sum(p.numel() for p in low)
            for p in low:
                p.data = p.data.float()
    for param in model.parameters():  # e.g. adapters created in bf16 next to bf16 base weights
        if param.requires_grad and param.is_floating_point() and param.dtype != torch.float32:
            upcast += param.numel()
            param.data = param.data.float()
    print(f"Trainable decoder weights upcast to fp32: {upcast / 1e6:.1f}M parameters")


def cast_frozen_to_bf16(model):
    """Store frozen decoder linear / embedding weights in bf16.

    Under bf16 autocast every fp32 weight is cast to bf16 on each forward (twice with checkpoint recompute);
    frozen weights never need fp32. Norms, convolutions, small fp32 parameters and trainable layers stay fp32.
    """
    decoder = model.model.decoder_model
    saved = 0
    for module in decoder.modules():
        # MoE experts (e.g. Qwen4-MoE) keep their weights as 3D nn.Parameters instead of nn.Linear modules
        is_experts = type(module).__name__.endswith("Experts")
        if (isinstance(module, (nn.Linear, nn.Embedding)) or is_experts) and not any(
            p.requires_grad for p in module.parameters()
        ):
            saved += sum(p.numel() for p in module.parameters() if p.dtype == torch.float32) * 2
            module.to(torch.bfloat16)
    print(f"Frozen decoder weights stored in bf16: {saved / 1e9:.1f} GB saved")
