from transformers import AutoConfig
from transformers.utils import logging
from transformers.models.auto import CONFIG_MAPPING
from transformers.configuration_utils import PretrainedConfig

from .utils import is_module_available
from .looping import validate_loop_settings

IS_TURBOT5 = is_module_available("turbot5")

if IS_TURBOT5:
    from turbot5.model.config import T5Config
else:
    from transformers import T5Config


logger = logging.get_logger(__name__)


class GLiClassModelConfig(PretrainedConfig):
    model_type = "GLiClass"
    is_composition = True

    def __init__(  # noqa: PLR0917, RUF100 - HF config, arguments mirror the saved config fields
        self,
        encoder_config=None,
        encoder_model=None,
        label_model_config=None,
        label_model_name=None,
        class_token_index=-1,
        text_token_index=-1,
        example_token_index=-1,
        task_token_index=-1,
        bidirectional_decoder=False,
        bidirectional_linear_attention=False,
        ignore_index=-100,
        hidden_size=None,
        projector_hidden_act="gelu",
        vocab_size=None,
        problem_type="single_label_classification",
        max_num_classes=25,
        use_lstm=False,
        initializer_range=0.03,
        scorer_type="simple",
        scorer_num_heads=16,
        scorer_mlp_hidden_size=1024,
        scorer_attn_dropout=0.1,
        pooling_strategy="first",
        class_token_pooling="first",
        focal_loss_alpha=0.5,
        focal_loss_gamma=2,
        focal_loss_reduction=None,
        logit_scale_init_value=2.6592,
        normalize_features=False,
        extract_text_features=False,
        max_labels_alloc: str = "dynamic",
        contrastive_loss_coef=0,
        architecture_type="uni-encoder",
        prompt_first=False,
        squeeze_layers=False,
        layer_wise=False,
        encoder_layer_id=-1,
        embed_class_token=True,
        dropout=0.1,
        use_segment_embeddings=False,
        scorer_encoder_num_layers=2,
        scorer_full_sequence=False,
        recurrent_steps=1,
        recurrent_min_steps=1,
        recurrent_inference=True,
        recurrent_inference_max_steps=None,
        recurrent_halt_threshold=0.01,
        recurrent_improvement_coef=0.1,
        recurrent_improvement_margin=0.05,
        recurrent_bptt_steps=None,
        recurrent_read_text=False,
        recurrent_confidence_coef=0.0,
        recurrent_confidence_mode="relative",
        recurrent_confidence_margin=0.0,
        use_calibrator=False,
        calibrator_hidden_size=256,
        calibrator_beta_max=3.0,
        calibrator_dropout=0.1,
        calibrator_use_bias=False,
        multimodal=False,
        freeze_media_encoders=True,
        use_embedding_projection=None,
        loop_layers=None,
        loop_steps=1,
        loop_beta=0.5,
        loop_pin_routing=True,
        **kwargs,
    ):
        if isinstance(encoder_config, dict):
            encoder_config["model_type"] = encoder_config.get("model_type", "deberta-v2")
            if encoder_config["model_type"] == "t5":
                encoder_config = T5Config(**encoder_config)
            elif encoder_config["model_type"] in CONFIG_MAPPING:
                encoder_config = CONFIG_MAPPING[encoder_config["model_type"]](**encoder_config)
            else:
                _name = encoder_model or kwargs.get("encoder_model_name")
                if _name:
                    encoder_config = AutoConfig.from_pretrained(_name, trust_remote_code=True)
                else:
                    encoder_config = PretrainedConfig(**encoder_config)
        elif encoder_config is None:
            encoder_config = CONFIG_MAPPING["deberta-v2"]()

        self.encoder_config = encoder_config
        self.encoder_model_name = encoder_model

        if label_model_name is not None:
            if isinstance(label_model_config, dict):
                label_model_config["model_type"] = label_model_config.get("model_type", "deberta-v2")
                label_model_config = CONFIG_MAPPING[label_model_config["model_type"]](**label_model_config)
            elif label_model_config is None:
                label_model_config = CONFIG_MAPPING["deberta-v2"]()

            self.label_model_config = label_model_config
        else:
            self.label_model_config = None
        self.label_model_name = label_model_name

        # Multi-modal backbones have a composite config; text attributes live in its text config
        text_config = self.encoder_config.get_text_config()

        # save_pretrained / from_pretrained run the backbone's weight conversions on the whole GLiClass model
        # and read their settings from its config: Qwen4-MoE stores its n-gram embedding in this many shards
        if hasattr(text_config, "split_ngram_parts"):
            self.split_ngram_parts = text_config.split_ngram_parts

        # EmbeddingGemma 2 ends with embedding_projection (hidden_size -> embedding_dim), a head meant for
        # mean pooling + L2 normalization that scales token states ~30x; fed to the scorer, it blows up the
        # gradients. By default the scorer reads the final-norm states instead. Older checkpoints were trained
        # with the projection: without the flag in their config, it is kept when hidden_size == embedding_dim.
        is_embedding_gemma = text_config.model_type == "embedding_gemma2_text"
        if use_embedding_projection is None:
            use_embedding_projection = is_embedding_gemma and hidden_size == getattr(text_config, "embedding_dim", None)
        self.use_embedding_projection = use_embedding_projection

        if hidden_size is None:
            self.hidden_size = text_config.hidden_size
            if is_embedding_gemma and use_embedding_projection:
                self.hidden_size = text_config.embedding_dim
        else:
            self.hidden_size = hidden_size

        if vocab_size is None:
            self.vocab_size = text_config.vocab_size
        else:
            self.vocab_size = vocab_size

        if class_token_index == -1:
            self.class_token_index = self.vocab_size
        else:
            self.class_token_index = class_token_index

        if text_token_index == -1:
            self.text_token_index = self.vocab_size + 1
        else:
            self.text_token_index = text_token_index

        if example_token_index == -1:
            self.example_token_index = self.vocab_size + 2
        else:
            self.example_token_index = example_token_index

        # <<TASK>> opens a task block of a multi-task prompt; -1: the checkpoint has no such token
        self.task_token_index = task_token_index

        # decoder-kv with a Qwen3 / Qwen3.5 (3.8) / Qwen4 / Gemma 4 backbone: attention layers see the whole sequence
        # instead of a causal prefix (see gliclass.bidirectional). The backbone then has no KV cache, so the
        # sequence is encoded in one pass and streaming is not available.
        self.bidirectional_decoder = bidirectional_decoder
        # ... and the linear-attention layers of the hybrid backbones also run right-to-left, added through
        # a per-layer gate that starts at zero
        self.bidirectional_linear_attention = bidirectional_linear_attention

        self.ignore_index = ignore_index
        self.projector_hidden_act = projector_hidden_act
        self.problem_type = problem_type
        self.max_num_classes = max_num_classes
        self.initializer_range = initializer_range
        self.scorer_type = scorer_type
        self.scorer_num_heads = scorer_num_heads
        self.scorer_mlp_hidden_size = scorer_mlp_hidden_size
        self.scorer_attn_dropout = scorer_attn_dropout
        self.pooling_strategy = pooling_strategy
        self.class_token_pooling = class_token_pooling
        self.use_lstm = use_lstm
        self.focal_loss_alpha = focal_loss_alpha
        self.focal_loss_gamma = focal_loss_gamma
        self.focal_loss_reduction = focal_loss_reduction
        self.contrastive_loss_coef = contrastive_loss_coef
        self.logit_scale_init_value = logit_scale_init_value
        self.normalize_features = normalize_features
        self.extract_text_features = extract_text_features
        self.max_labels_alloc = max_labels_alloc
        self.architecture_type = architecture_type
        self.prompt_first = prompt_first
        self.squeeze_layers = squeeze_layers
        self.layer_wise = layer_wise
        self.encoder_layer_id = encoder_layer_id
        self.embed_class_token = embed_class_token
        self.pad_token_id = text_config.pad_token_id
        self.dropout = dropout
        self.use_segment_embeddings = use_segment_embeddings

        self.scorer_encoder_num_layers = scorer_encoder_num_layers
        # decoder-kv: False → the scorer encoder sees only the label section (label1<<LABEL>>...<<SEP>>);
        # True → it runs over the whole sequence ([prompt][examples]text<<SEP>>labels...<<SEP>>, media included).
        self.scorer_full_sequence = scorer_full_sequence

        # Recurrent hidden reasoning for the decoder-kv scorer (recurrent_steps=1 disables it).
        # Training depth is sampled uniformly from [recurrent_min_steps, recurrent_steps].
        self.recurrent_steps = recurrent_steps
        self.recurrent_min_steps = recurrent_min_steps
        # Inference: run up to recurrent_inference_max_steps (default recurrent_steps, may exceed it) and
        # stop an example once no label probability changes by recurrent_halt_threshold (None/0 = never).
        self.recurrent_inference = recurrent_inference
        self.recurrent_inference_max_steps = recurrent_inference_max_steps
        self.recurrent_halt_threshold = recurrent_halt_threshold
        # Hinge relu(l_t - (1 - margin) * sg(l_{t-1})) for steps t >= 3, on top of a loss at every step.
        # margin > 0 makes "no change" cost something, so the recurrence cannot settle into a copy of step 2.
        self.recurrent_improvement_coef = recurrent_improvement_coef
        self.recurrent_improvement_margin = recurrent_improvement_margin
        self.recurrent_bptt_steps = recurrent_bptt_steps
        # False: recurrent steps see only the label section; True: each step also cross-attends to the text
        self.recurrent_read_text = recurrent_read_text
        # Confidence loss on recurrent steps (0 = off): push label probabilities away from 0.5.
        # "relative": each step's mean label entropy must fall below (1 - margin) * the previous step's;
        # "absolute": minimize the entropy of every recurrent step.
        self.recurrent_confidence_coef = recurrent_confidence_coef
        self.recurrent_confidence_mode = recurrent_confidence_mode
        self.recurrent_confidence_margin = recurrent_confidence_margin

        # Post-hoc calibrator (see gliclass/calibration.py), fitted with the backbone frozen.
        # It predicts an inverse temperature beta in (0, calibrator_beta_max) per (text, label) pair and,
        # with calibrator_use_bias, an additive logit bias: calibrated logit = beta * logit + bias.
        self.use_calibrator = use_calibrator
        self.calibrator_hidden_size = calibrator_hidden_size
        self.calibrator_beta_max = calibrator_beta_max
        self.calibrator_dropout = calibrator_dropout
        self.calibrator_use_bias = calibrator_use_bias

        # decoder-kv: keep the backbone's vision / audio encoders (Qwen3_5Model, Gemma4Model) so images and
        # audio can be supplied next to text; freeze_media_encoders keeps those encoders fixed during training.
        self.multimodal = multimodal
        self.freeze_media_encoders = freeze_media_encoders

        # Anchored looping of text-encoder layers at inference (see gliclass/looping.py): each layer in
        # loop_layers runs loop_steps damped sub-steps and is mixed with its plain output by loop_beta.
        # loop_steps=1 (or loop_layers=None) is the unmodified model. loop_pin_routing keeps MoE routing fixed.
        validate_loop_settings(loop_layers, loop_steps, loop_beta, loop_pin_routing)
        self.loop_layers = None if loop_layers is None else [int(i) for i in loop_layers]
        self.loop_steps = loop_steps
        self.loop_beta = float(loop_beta)
        self.loop_pin_routing = loop_pin_routing

        super().__init__(problem_type=problem_type, **kwargs)
