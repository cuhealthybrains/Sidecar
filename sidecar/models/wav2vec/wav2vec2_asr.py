# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import contextlib
import logging
import math
import re
from argparse import Namespace
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from omegaconf import open_dict

from fairseq import checkpoint_utils, tasks
from fairseq.dataclass.utils import convert_namespace_to_omegaconf
from fairseq.models import (
    BaseFairseqModel,
    register_model,
)
from fairseq.models.wav2vec.wav2vec2_asr import (
    Wav2Vec2AsrConfig, 
    Wav2VecCtc, 
    Wav2VecEncoder,
    Linear,
)
from fairseq.tasks import FairseqTask

logger = logging.getLogger(__name__)

@dataclass
class Wav2Vec2SidecarAsrConfig(Wav2Vec2AsrConfig):
    # Number of speakers
    num_spks: int = field(
        default=2,
        metadata={"help": "number of speakers, default is 2"},
    )
    # Seperator location
    freeze_setting: int = field(
        default=1,
        metadata={"help": "If 0, train the whole model;"
                  "If 1, only train sidecar;"
                  "If 2, train sidecar and final projection layer."},
    )
    # Seperator location
    sidecar_loc: int = field(
        default=-2,
        metadata={"help": "where to insert the sidecar in the encoder,"
                  "start from -1. If -1, separating before transformer." 
                  "If -2, no sidecar is inserted"},
    )
    sep_R: int = field(
        default=3,
        metadata={"help": "Num of repeats"},
    )
    sep_X: int = field(
        default=8,
        metadata={"help": "Num of blocks in each repeat"},
    )
    sep_B: int = field(
        default=128,
        metadata={"help": "the dim of sidecar's bottle neck layer"},
    )
    jsonl_file: bool = field(
        default=True,
        metadata={"help": "whether the input jsonl_file,"
                  "must be True if using recon_loss or diari_loss"},
    )
    is_callhome: bool = field(
        default=False,
        metadata={"help": "whether training and testing on CALLHOME dataset"},
    )
    recon_loss_type: str = field(
        default='none',
        metadata={"help": "If use recon loss, choose from 'none', 'mse', 'sisnr'"},
    )
    recon_weight: float = field(
        default=1.0,
        metadata={"help": "weight for reconstruction loss"},
    )
    # 当涉及reconstruction loss时，对原始语音和混合语音的mask的策略
    specaug_strategy: str = field(
        default="only_mix",
        metadata={"help": "specaug strategy, only_mix or together."
                  "If only_mix, only mixed speech is masked."
                  "If together, both original and mixed speech are masked."},
    )
    diari_loss_type: str = field(
        default='none',
        metadata={"help": "If use diarization loss, choose from 'none', 'on_mask', 'on_mask_sep', 'on_mask_sep2',"
                  "'on_emb', 'on_emb_sep', 'on_emb_sep2'"},
    )
    diari_weight: float = field(
        default=1.0,
        metadata={"help": "weight for diarization loss"},
    )
    diari_net_kernel: str = field(
        default=3,
        metadata={"help": "diari_net kernel size."},
    )

@dataclass
class Wav2Vec2SidecarCtcConfig(Wav2Vec2SidecarAsrConfig):
    blank_weight: float = 0
    blank_mode: str = "add"


@register_model("wav2vec_sidecar_ctc", dataclass=Wav2Vec2SidecarCtcConfig)
class Wav2VecSidecarCtc(Wav2VecCtc):
    def __init__(self, cfg: Wav2Vec2SidecarCtcConfig, w2v_encoder: BaseFairseqModel):
        super().__init__(cfg, w2v_encoder)
        self.recon_loss_type = cfg.recon_loss_type
        self.recon_weight = cfg.recon_weight
        self.diari_loss_type = cfg.diari_loss_type
        self.diari_weight = cfg.diari_weight
        self.num_spks = cfg.num_spks
        self.num_perms = math.perm(self.num_spks, self.num_spks)
        self.is_callhome = cfg.is_callhome

    @classmethod
    def build_model(cls, cfg: Wav2Vec2SidecarCtcConfig, task: FairseqTask):
        """Build a new model instance."""
        w2v_encoder = Wav2VecSidecarEncoder(cfg, len(task.target_dictionary))
        return cls(cfg, w2v_encoder)

    def forward(self, **kwargs):
        if kwargs["source"].dim() == 3:
            # 输入格式为mix, spk1, spk2的情况
            kwargs["source"] = kwargs["source"].view(-1, kwargs["source"].size(-1))
            kwargs["padding_mask"] = kwargs["padding_mask"].view(-1, kwargs["padding_mask"].size(-1))

        x = self.w2v_encoder(**kwargs)
        return x


class Wav2VecSidecarEncoder(Wav2VecEncoder):
    def __init__(self, cfg: Wav2Vec2SidecarAsrConfig, output_size=None):
        self.apply_mask = cfg.apply_mask

        arg_overrides = {
            "dropout": cfg.dropout,
            "activation_dropout": cfg.activation_dropout,
            "dropout_input": cfg.dropout_input,
            "attention_dropout": cfg.attention_dropout,
            "mask_length": cfg.mask_length,
            "mask_prob": cfg.mask_prob,
            "require_same_masks": getattr(cfg, "require_same_masks", True),
            "pct_holes": getattr(cfg, "mask_dropout", 0),
            "mask_selection": cfg.mask_selection,
            "mask_other": cfg.mask_other,
            "no_mask_overlap": cfg.no_mask_overlap,
            "mask_channel_length": cfg.mask_channel_length,
            "mask_channel_prob": cfg.mask_channel_prob,
            "mask_channel_before": cfg.mask_channel_before,
            "mask_channel_selection": cfg.mask_channel_selection,
            "mask_channel_other": cfg.mask_channel_other,
            "no_mask_channel_overlap": cfg.no_mask_channel_overlap,
            "encoder_layerdrop": cfg.layerdrop,
            "feature_grad_mult": cfg.feature_grad_mult,
            "checkpoint_activations": cfg.checkpoint_activations,
            "offload_activations": cfg.offload_activations,
            "min_params_to_wrap": cfg.min_params_to_wrap,
            # d2v multi args
            "encoder_dropout": cfg.dropout,
            "drop_path": getattr(cfg, "drop_path", 0),
            "mask_dropout": getattr(cfg, "mask_dropout", 0),
            "zero_mask": getattr(cfg, "zero_mask", False),
            "local_grad_mult": cfg.feature_grad_mult,
            "layerdrop": cfg.layerdrop,
            "prenet_layerdrop": cfg.layerdrop,
            "prenet_dropout": cfg.dropout,
            "post_mlp_drop": cfg.dropout,
            "encoder_zero_mask": getattr(cfg, "zero_mask", False),
            "inverse_mask": False,
            "learned_alibi_scale": getattr(cfg, "update_alibi", True),
            # overlap args
            "sidecar_loc": cfg.sidecar_loc,
            "sep_B": cfg.sep_B,
            "sep_X": cfg.sep_X,
            "sep_R": cfg.sep_R,
            "num_spks": cfg.num_spks,
            "recon_loss_type": cfg.recon_loss_type,
            "specaug_strategy": cfg.specaug_strategy,
            "diari_loss_type": cfg.diari_loss_type,
            "diari_net_kernel": cfg.diari_net_kernel,
        }

        if cfg.w2v_args is None:
            state = checkpoint_utils.load_checkpoint_to_cpu(cfg.w2v_path, arg_overrides)
            w2v_args = state.get("cfg", None)
            if w2v_args is None:
                w2v_args = convert_namespace_to_omegaconf(state["args"])
            w2v_args.criterion = None
            w2v_args.lr_scheduler = None

            cfg.w2v_args = w2v_args

            logger.info(w2v_args)

        else:
            state = None
            w2v_args = cfg.w2v_args
            if isinstance(w2v_args, Namespace):
                cfg.w2v_args = w2v_args = convert_namespace_to_omegaconf(w2v_args)

        with open_dict(w2v_args):
            w2v_args.model.sidecar_loc = cfg.sidecar_loc
            w2v_args.model.sep_B = cfg.sep_B
            w2v_args.model.sep_X = cfg.sep_X
            w2v_args.model.sep_R = cfg.sep_R
            w2v_args.model.recon_loss_type = cfg.recon_loss_type
            w2v_args.model.num_spks = cfg.num_spks
            w2v_args.model.specaug_strategy = cfg.specaug_strategy
            w2v_args.model.diari_loss_type = cfg.diari_loss_type

        self.is_d2v_multi = "data2vec_multi" in w2v_args.model.get("_name", None)

        if not self.is_d2v_multi:
            model_normalized = w2v_args.task.get(
                "normalize", w2v_args.model.get("normalize", False)
            )
            assert cfg.normalize == model_normalized, (
                "Fine-tuning works best when data normalization is the same. "
                "Please check that --normalize is set or unset for both pre-training and here"
            )

            if hasattr(cfg, "checkpoint_activations") and cfg.checkpoint_activations:
                with open_dict(w2v_args):
                    w2v_args.model.checkpoint_activations = cfg.checkpoint_activations

            w2v_args.task.data = cfg.data
            if w2v_args.model._name == "hubert":
                w2v_args.model._name = "wav2vec2"
            w2v_args.model._name = w2v_args.model._name + "_sidecar"
            task = tasks.setup_task(w2v_args.task, from_checkpoint=True)
            model = task.build_model(w2v_args.model, from_checkpoint=True)

            model.remove_pretraining_modules()
            d = w2v_args.model.encoder_embed_dim
        else:
            assert cfg.normalize

            if hasattr(w2v_args.task, "audio"):
                w2v_args.task.audio.data = cfg.data
            else:
                w2v_args.task.data = cfg.data
            task = tasks.setup_task(w2v_args.task, from_checkpoint=True)

            model = task.build_model(w2v_args.model, from_checkpoint=True)

            model.remove_pretraining_modules(modality="audio")
            d = w2v_args.model.embed_dim

        if state is not None and not cfg.no_pretrained_weights:
            if cfg.load_ema:
                assert "_ema" in state["model"]
                for k in state["model"]["_ema"]:
                    mk = "encoder." + k
                    assert mk in state["model"], mk
                    state["model"][mk] = state["model"]["_ema"][k]
            self.load_model_weights(state, model, cfg)

        super(Wav2VecEncoder, self).__init__(task.source_dictionary)

        self.w2v_model = model

        self.final_dropout = nn.Dropout(cfg.final_dropout)
        self.freeze_finetune_updates = cfg.freeze_finetune_updates
        self.freeze_setting = cfg.freeze_setting
        
        self.num_updates = 0

        targ_d = None
        self.proj = None

        if output_size is not None:
            targ_d = output_size
        elif getattr(cfg, "decoder_embed_dim", d) != d:
            targ_d = cfg.decoder_embed_dim

        if targ_d is not None:
            self.proj = Linear(d, targ_d)

        self.diari_loss_type = cfg.diari_loss_type
        assert self.diari_loss_type in ["none", "on_mask", "on_mask_sep", "on_mask_2d", "on_emb", "on_emb_sep", "on_emb_2d"]
        self.diari_net = None
        if self.diari_loss_type != "none":
            self.diari_net_kernel = [int(i) for i in cfg.diari_net_kernel]
            class ViewAndTranspose(nn.Module):
                def __init__(self, embed_dim, num_spks, diari_loss_type):
                    super().__init__()
                    self.embed_dim = embed_dim
                    self.num_spks = num_spks
                    self.diari_loss_type = diari_loss_type
                def forward(self, x):
                    if '_2d' in self.diari_loss_type:
                        return x.transpose(1, 2)
                    else:
                        batch_size = x.shape[0]
                        T = x.shape[-1]
                        return x.view(batch_size, -1, T)

            if '_2d' in self.diari_loss_type:
                class Squeeze(nn.Module):
                    def __init__(self, dim):
                        super().__init__()
                        self.dim = dim
                    def forward(self, x):
                        return x.squeeze(self.dim)

                if len(self.diari_net_kernel) == 1:
                    self.diari_net_kernel = [1] + self.diari_net_kernel
                # (N, num_spks, C, T) view (N, C, num_spks, T) -> (N, 1, num_spks, T) -> (N, num_spks, T)
                self.diari_net = nn.Sequential(
                    ViewAndTranspose(embed_dim=d, num_spks=cfg.num_spks, diari_loss_type=self.diari_loss_type),
                    nn.Conv2d(in_channels=d, out_channels=1, kernel_size=self.diari_net_kernel, stride=(1, 1), padding='same'),
                    Squeeze(1),
                )
            else:
                groups = cfg.num_spks if '_sep' in self.diari_loss_type else 1
                # (N, num_spks, C, T) -> (N, num_spks * C, T) -> (N, num_spks, T)
                self.diari_net = nn.Sequential(
                    ViewAndTranspose(embed_dim=d, num_spks=cfg.num_spks, diari_loss_type=self.diari_loss_type),
                    nn.Conv1d(in_channels=d*cfg.num_spks, out_channels=cfg.num_spks, groups=groups, kernel_size=self.diari_net_kernel, stride=1, padding='same')
                )

        assert self.freeze_setting in [0, 1, 2]
        if self.freeze_setting == 1:
            # only train sidecar
            for name, params in self.named_parameters():
                if not 'sidecar' in name:
                    params.requires_grad = False
        elif self.freeze_setting == 2:
            # 只训练分离器，和最后的投影层
            for name, params in self.named_parameters():
                if not 'sidecar' in name:
                    params.requires_grad = False
            for params in self.proj.parameters():
                params.requires_grad = True

        layer_decay = getattr(cfg, "layer_decay", 1)
        if layer_decay < 1:
            mod_encs = list(model.modality_encoders.values())
            assert len(mod_encs) == 1, len(mod_encs)
            blocks = list(mod_encs[0].context_encoder.blocks) + list(model.blocks)
            num_layers = len(blocks) + 1
            layer_scales = list(
                layer_decay ** (num_layers - i) for i in range(num_layers + 1)
            )

            for i, b in enumerate(blocks):
                lid = i + 1
                if layer_scales[lid] == 1.0:
                    continue

                for n, p in b.named_parameters():
                    optim_override = getattr(p, "optim_overrides", {})
                    if "optimizer" not in optim_override:
                        optim_override["optimizer"] = {}

                    optim_override["optimizer"]["lr_scale"] = layer_scales[lid]
                    p.optim_overrides = optim_override

    def load_model_weights(self, state, model, cfg):
        if cfg.ddp_backend == "fully_sharded":
            from fairseq.distributed import FullyShardedDataParallel

            for name, module in model.named_modules():
                if "encoder.layers" in name and len(name.split(".")) == 3:
                    # Only for layers, we do a special handling and load the weights one by one
                    # We dont load all weights together as that wont be memory efficient and may
                    # cause oom
                    new_dict = {
                        k.replace(name + ".", ""): v
                        for (k, v) in state["model"].items()
                        if name + "." in k
                    }
                    assert isinstance(module, FullyShardedDataParallel)
                    with module.summon_full_params():
                        module.load_state_dict(new_dict, strict=True)
                    module._reset_lazy_init()

            # Once layers are loaded, filter them out and load everything else.
            r = re.compile("encoder.layers.\d.")
            filtered_list = list(filter(r.match, state["model"].keys()))

            new_big_dict = {
                k: v for (k, v) in state["model"].items() if k not in filtered_list
            }

            model.load_state_dict(new_big_dict, strict=False)
        else:
            to_delete = {"_ema", "target_proj", "decoder"}
            for k in to_delete:
                if k in state["model"]:
                    del state["model"][k]

            if hasattr(model, "modality_encoders"):
                if "modality_encoders.AUDIO.encoder_mask" not in state["model"]:
                    model.modality_encoders["AUDIO"].encoder_mask = None
                elif not cfg.zero_mask:
                    model.modality_encoders["AUDIO"].encoder_mask = None
                    del state["model"]["modality_encoders.AUDIO.encoder_mask"]

                for k in list(state["model"].keys()):
                    if k.startswith("modality_encoders.") and not k.startswith(
                        "modality_encoders.AUDIO"
                    ):
                        del state["model"][k]

            print(model)
            model.load_state_dict(state["model"], strict=False)

    def forward(self, source, padding_mask, **kwargs):

        w2v_args = {
            "source": source,
            "padding_mask": padding_mask,
            "mask": self.apply_mask and self.training,
        }

        if self.is_d2v_multi:
            w2v_args["mode"] = "AUDIO"

        ft = self.freeze_finetune_updates <= self.num_updates

        with torch.no_grad() if not ft else contextlib.ExitStack():
            res = self.w2v_model.extract_features(**w2v_args)

            x = res["x"]    # (N*num_spks, T, C)
            m = res["m"]    # (N, num_spk, C, T)
            if self.diari_net:
                diari_result = self.diari_net(m)    # (N, num_spks, T)
            else:
                diari_result = None

            padding_mask = res["padding_mask"]

            # B x T x C -> T x B x C
            x = x.transpose(0, 1)

        x = self.final_dropout(x)

        if self.proj:
            x = self.proj(x)

        return {
            "encoder_out": x,  # T x B x C
            "diari_result": diari_result,
            "padding_mask": padding_mask,  # B x T,
            "layer_results": res["layer_results"],
            "emb_separated": res["emb_separated"],
            "emb_spks":  res["emb_spks"],
        }
