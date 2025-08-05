# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from fairseq.data.data_utils import compute_mask_indices
from fairseq.dataclass import ChoiceEnum
from fairseq.models import register_model
from fairseq.modules import GradMultiply
from fairseq.utils import index_put
from fairseq.models.wav2vec.utils import pad_to_multiple
from ..sidecar import Sidecar
# from criterions import si_snr_loss

from fairseq.models.wav2vec.wav2vec2 import (
    Wav2Vec2Config,
    Wav2Vec2Model,
    TransformerEncoder
)
EXTRACTOR_MODE_CHOICES = ChoiceEnum(["default", "layer_norm"])
MASKING_DISTRIBUTION_CHOICES = ChoiceEnum(["static", "uniform", "normal", "poisson"])
LAYER_TYPE_CHOICES = ChoiceEnum(["transformer", "conformer"])


@dataclass
class Wav2Vec2SidecarConfig(Wav2Vec2Config):
    # 新加入的有关ovlp的参数
    # Number of speakers
    num_spks: int = field(
        default=2,
        metadata={"help": "number of speakers, default is 2"},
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
    recon_loss_type: str = field(
        default='none',
        metadata={"help": "If use recon loss, choose from 'none', 'mse', 'sisnr'"},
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
    is_callhome: bool = field(
        default=False,
        metadata={"help": "whether training and testing on CALLHOME dataset"},
    )


@register_model("wav2vec2_sidecar", dataclass=Wav2Vec2SidecarConfig)
class Wav2Vec2SidecarModel(Wav2Vec2Model):
    def __init__(self, cfg: Wav2Vec2SidecarConfig):
        super().__init__(cfg)

        self.num_spks = cfg.num_spks
        self.recon_loss_type = cfg.recon_loss_type
        self.specaug_strategy = cfg.specaug_strategy
        
        encoder_cls = TransformerSidecarEncoder
        self.encoder = encoder_cls(cfg)

    @classmethod
    def build_model(cls, cfg: Wav2Vec2SidecarConfig, task=None):
        """Build a new model instance."""

        return cls(cfg)

    def apply_mask(
        self,
        x,
        padding_mask,
        mask_indices=None,
        mask_channel_indices=None,
        specaug_strategy="only_mix",    # 只对 mix 进行 SpecAug
        num_spks = 2
    ):  
        B, T, C = x.shape
        if self.recon_loss_type != "none":
            assert specaug_strategy in ["only_mix", "together"], "specaug_strategy must be only_mix or together"
            B = B//(num_spks+1)    # mix, spk1, spk2

        if self.mask_channel_prob > 0 and self.mask_channel_before:
            mask_channel_indices = compute_mask_indices(
                (B, C),
                None,
                self.mask_channel_prob,
                self.mask_channel_length,
                self.mask_channel_selection,
                self.mask_channel_other,
                no_overlap=self.no_mask_channel_overlap,
                min_space=self.mask_channel_min_space,
            )
            mask_channel_indices = (
                torch.from_numpy(mask_channel_indices)
                .to(x.device)
                .unsqueeze(1)
                .expand(-1, T, -1)
            )
            if self.recon_loss_type != "none":
                if specaug_strategy == "only_mix":
                    temp = torch.zeros(B*(num_spks+1), T, C).to(x.device).bool()
                    temp[::num_spks+1] = mask_channel_indices
                    mask_channel_indices = temp
                elif specaug_strategy == "together":                
                    mask_channel_indices = mask_channel_indices.repeat_interleave(num_spks+1, 0)
            x[mask_channel_indices] = 0

        if self.mask_prob > 0:
            if mask_indices is None:
                mask_indices = compute_mask_indices(
                    (B, T),
                    padding_mask,
                    self.mask_prob,
                    self.mask_length,
                    self.mask_selection,
                    self.mask_other,
                    min_masks=2,
                    no_overlap=self.no_mask_overlap,
                    min_space=self.mask_min_space,
                    require_same_masks=self.cfg.require_same_masks,
                    mask_dropout=self.cfg.mask_dropout,
                )
                mask_indices = torch.from_numpy(mask_indices).to(x.device)
                if self.recon_loss_type != "none":
                    if specaug_strategy == "only_mix":
                        temp = torch.zeros(B*(num_spks+1), T).to(x.device).bool()
                        temp[::num_spks+1] = mask_indices
                        mask_indices = temp
                    elif specaug_strategy == "together":                
                        mask_indices = mask_indices.repeat_interleave(num_spks+1, 0)
            x = index_put(x, mask_indices, self.mask_emb)
        else:
            mask_indices = None

        if self.mask_channel_prob > 0 and not self.mask_channel_before:
            if mask_channel_indices is None:
                mask_channel_indices = compute_mask_indices(
                    (B, C),
                    None,
                    self.mask_channel_prob,
                    self.mask_channel_length,
                    self.mask_channel_selection,
                    self.mask_channel_other,
                    no_overlap=self.no_mask_channel_overlap,
                    min_space=self.mask_channel_min_space,
                )
                mask_channel_indices = (
                    torch.from_numpy(mask_channel_indices)
                    .to(x.device)
                    .unsqueeze(1)
                    .expand(-1, T, -1)
                )
                if self.recon_loss_type != "none":
                    if specaug_strategy == "only_mix":
                        temp = torch.zeros(B*(num_spks+1), T, C).to(x.device).bool()
                        temp[::num_spks+1] = mask_channel_indices
                        mask_channel_indices = temp
                    elif specaug_strategy == "together":                
                        mask_channel_indices = mask_channel_indices.repeat_interleave(num_spks+1, 0)
            x = index_put(x, mask_channel_indices, 0)

        return x, mask_indices

    def forward(
        self,
        source,
        padding_mask=None,
        mask=True,
        features_only=False,
        layer=None,
        mask_indices=None,
        mask_channel_indices=None,
        padding_count=None,
        corpus_key=None,
    ):
        if self.feature_grad_mult > 0:
            features = self.feature_extractor(source)
            if self.feature_grad_mult != 1.0:
                features = GradMultiply.apply(features, self.feature_grad_mult)
        else:
            with torch.no_grad():
                features = self.feature_extractor(source)       # 7-layer cnn

        features_pen = features.float().pow(2).mean()

        features = features.transpose(1, 2)
        features = self.layer_norm(features)
        unmasked_features = features.clone()

    # if padding_mask is not None and padding_mask.any():
        input_lengths = (1 - padding_mask.long()).sum(-1)
        # apply conv formula to get real output_lengths
        output_lengths = self._get_feat_extract_output_lengths(input_lengths)

        padding_mask = torch.zeros(
            features.shape[:2], dtype=features.dtype, device=features.device
        )

        # these two operations makes sure that all values
        # before the output lengths indices are attended to
        padding_mask[
            (
                torch.arange(padding_mask.shape[0], device=padding_mask.device),
                output_lengths - 1,
            )
        ] = 1
        padding_mask = (1 - padding_mask.flip([-1]).cumsum(-1).flip([-1])).bool()
    # else:
    #     padding_mask = None

        time_steps_to_drop = features.size(1) % self.crop_seq_to_multiple
        
        ############# no time steps to drop for fine-tuning #############
        if time_steps_to_drop != 0:
            features = features[:, :-time_steps_to_drop]
            unmasked_features = unmasked_features[:, :-time_steps_to_drop]
            if padding_mask is not None:
                padding_mask = padding_mask[:, :-time_steps_to_drop]

        if self.post_extract_proj is not None:
            features = self.post_extract_proj(features)

        features = self.dropout_input(features)
        unmasked_features = self.dropout_features(unmasked_features)

        num_vars = None
        code_ppl = None
        prob_ppl = None
        curr_temp = None

        ############# no quantizer for fine-tuning #############
        if self.input_quantizer:
            q = self.input_quantizer(features, produce_targets=False)
            features = q["x"]
            num_vars = q["num_vars"]
            code_ppl = q["code_perplexity"]
            prob_ppl = q["prob_perplexity"]
            curr_temp = q["temp"]
            features = self.project_inp(features)

        # SpecAugment, only for training
        if mask:
            x, mask_indices = self.apply_mask(
                features,
                padding_mask,
                mask_indices=mask_indices,
                mask_channel_indices=mask_channel_indices,
                specaug_strategy=self.specaug_strategy,   # only_mix or together
                num_spks=self.num_spks
            )
            ## not for finetuning
            # if not is_xla_tensor(x) and mask_indices is not None:
            #     # tpu-comment: reducing the size in a dynamic way causes
            #     # too many recompilations on xla.
            #     y = unmasked_features[mask_indices].view(
            #         unmasked_features.size(0), -1, unmasked_features.size(-1)
            #     )
            # else:
            #     y = unmasked_features
        else:
            x = features
            # y = unmasked_features
            mask_indices = None

        # Wav2Vec2 encoder!
        x, m, padding_mask, layer_results, emb_separated, emb_spks = self.encoder(x, padding_mask=padding_mask, layer=layer)

        if features_only:
            return {
                "x": x,
                "m": m,     # for frame-wise speaker classification and diarization
                "padding_mask": padding_mask,
                "features": unmasked_features,      # no unmasked_features for fine-tuning
                "layer_results": layer_results,
                "emb_separated": emb_separated,
                "emb_spks": emb_spks,
            }


class TransformerSidecarEncoder(TransformerEncoder):
    def __init__(self, args: Wav2Vec2SidecarConfig):
        super().__init__(args)

        self.sidecar_loc = args.sidecar_loc
        self.sep_B = args.sep_B 
        self.sep_X = args.sep_X
        self.sep_R = args.sep_R
        self.num_spks = args.num_spks
        # self.num_perms = math.perm(self.num_spks, self.num_spks)
        self.recon_loss_type = args.recon_loss_type
        self.diari_loss_type = args.diari_loss_type
        self.is_callhome = args.is_callhome
        
        # B, botle neck dim， B=128 by default
        self.sidecar = Sidecar(N=args.encoder_embed_dim, B=self.sep_B, H=args.encoder_embed_dim, X=self.sep_X, R=self.sep_R, num_spks=self.num_spks)

        # self.apply(init_bert_params)

    def forward(self, x, padding_mask=None, layer=None):
        x, m, padding_mask, layer_results, emb_separated, emb_spks = self.extract_features(x, padding_mask, layer)

        if self.layer_norm_first and layer is None:
            x = self.layer_norm(x)

        return x, m, padding_mask, layer_results, emb_separated, emb_spks

    def extract_features(
        self,
        x,
        padding_mask=None,
        tgt_layer=None,
        min_layer=0,
    ):

        if padding_mask is not None:
            x = index_put(x, padding_mask, 0)

        x_conv = self.pos_conv(x.transpose(1, 2))
        x_conv = x_conv.transpose(1, 2)
        x = x + x_conv

        if not self.layer_norm_first:
            x = self.layer_norm(x)

        # pad to the sequence length dimension
        x, pad_length = pad_to_multiple(
            x, self.required_seq_len_multiple, dim=-2, value=0
        )
        if pad_length > 0 and padding_mask is None:
            padding_mask = x.new_zeros((x.size(0), x.size(1)), dtype=torch.bool)
            padding_mask[:, -pad_length:] = True
        else:
            padding_mask, _ = pad_to_multiple(
                padding_mask, self.required_seq_len_multiple, dim=-1, value=True
            )
        x = F.dropout(x, p=self.dropout, training=self.training)

        # B x T x C -> T x B x C
        x = x.transpose(0, 1)

        # separating before transformer blocks
        if self.sidecar_loc == -1:
            x, m, padding_mask, emb_separated, emb_spks = self.separate_features(x, padding_mask)
        
        layer_results = []
        r = None
        for i, layer in enumerate(self.layers):
            dropout_probability = np.random.random() if self.layerdrop > 0 else 1
            if not self.training or (dropout_probability > self.layerdrop):
                x, (z, lr) = layer(
                    x, self_attn_padding_mask=padding_mask, need_weights=False
                )
                if i >= min_layer:
                    layer_results.append((x, z, lr))
            if i == tgt_layer:
                r = x
                break
            if i == self.sidecar_loc:
                x, m, padding_mask, emb_separated, emb_spks = self.separate_features(x, padding_mask)
                if self.is_callhome:
                    break
        if r is not None:
            x = r

        # T x B x C -> B x T x C
        x = x.transpose(0, 1)

        # undo paddding
        if pad_length > 0:
            x = x[:, :-pad_length]
            m = m[:, :, :, :-pad_length]
            if padding_mask is not None:
                padding_mask = padding_mask[:, :-pad_length]
                
            def undo_pad(a, b, c):
                return (
                    a[:-pad_length],
                    b[:-pad_length] if b is not None else b,
                    c[:-pad_length],
                )

            layer_results = [undo_pad(*u) for u in layer_results]

        return x, m, padding_mask, layer_results, emb_separated, emb_spks

    def separate_features(self, x, padding_mask):
        x = x.permute(1, 2, 0)
        
        if self.training and self.recon_loss_type != 'none':
            assert self.recon_loss_type in ["sisnr", "mse"], "recon_loss_type must be sisnr or mse"
            x_viewed= x.view(-1, self.num_spks+1, x.shape[1], x.shape[2])
            emb_mix = x_viewed[:, 0]
            emb_spks = x_viewed[:, 1:]
            
            mask_viewed = padding_mask.view(-1, self.num_spks+1, padding_mask.shape[1])
            mask_mix = mask_viewed[:, 0]
            mask_spks = mask_viewed[:, 1:]
            
            emb_spks = emb_spks * (1 - mask_spks.unsqueeze(2).float())
            x, m = self.sidecar(emb_mix)
            padding_mask = mask_mix.repeat_interleave(self.num_spks, dim=0)
            emb_separated = x * ~padding_mask.unsqueeze(1) if padding_mask is not None else x

            # if self.recon_loss_type == 'mse':
            #     preds = x.reshape(-1, self.num_spks, x.shape[1], x.shape[2]).unbind(1)
            #     # compute different spks-preds permutations's reconstruction loss
            #     # label 顺序不变，preds 变换顺序
            #     preds_perms = list(itertools.permutations(preds))
            #     preds_perms = [torch.stack(p, dim=1) for p in preds_perms]
            #     # mask and calculate mse loss
            #     spks = spks * (1 - mask_spks.unsqueeze(2).float())      # B x num_spks x C x T
            #     recon_loss = torch.stack([F.mse_loss(p * (1 - mask_spks.unsqueeze(2).float()), spks, reduction='none').mean(dim=2).mean(dim=1).sum(dim=1) for p in preds_perms], dim=1)
                
            # elif self.recon_loss_type == 'sisnr':
            #     preds = (x.reshape(-1, self.num_spks, x.shape[1], x.shape[2]) * (1 - mask_spks.unsqueeze(2).float())).transpose(0,1)
            #     spks = (spks * (1 - mask_spks.unsqueeze(2).float())).transpose(0,1)
            #     recon_loss = si_snr_loss(preds, spks)
            # else:
            #     AssertionError('recon_loss_type must be mse or sisnr')
            #   
            # padding_mask = mask_mix.repeat_interleave(self.num_spks, dim=0)

        else:
            x, m = self.sidecar(x)
            if padding_mask is not None:
                padding_mask = padding_mask.unsqueeze(1).expand(-1, self.num_spks, -1).reshape(x.shape[0], -1)
            emb_spks = None
            emb_separated = None

        if 'on_emb' in self.diari_loss_type:
            m = x.view(m.shape)

        x = x.permute(2, 0, 1)
        
        return x, m, padding_mask, emb_separated, emb_spks
