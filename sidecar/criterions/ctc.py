# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in
# the root directory of this source tree. An additional grant of patent rights
# can be found in the PATENTS file in the same directory.

import math

import torch
import torch.nn.functional as F
from fairseq import metrics, utils
from fairseq.criterions import register_criterion
from fairseq.data.data_utils import post_process
from fairseq.tasks import FairseqTask
from fairseq.logging.meters import safe_round

import editdistance
import itertools
import warnings
from pyannote.core import Segment, Annotation
from pyannote.metrics.diarization import DiarizationErrorRate
from collections import OrderedDict 
from .si_snr_loss import sisnr

from fairseq.criterions.ctc import CtcCriterionConfig, CtcCriterion

@register_criterion("ctc_sidecar", dataclass=CtcCriterionConfig)
class CtcForSidecarCriterion(CtcCriterion):
    def __init__(
        self, cfg: CtcCriterionConfig, task: FairseqTask, rdrop_alpha: int = 0.0
    ):
        super().__init__(cfg, task, rdrop_alpha)

    def forward(self, model, sample, reduce=True, **kwargs):
        net_output = model(**sample["net_input"])

        lprobs = model.get_normalized_probs(
            net_output, log_probs=True
        ).contiguous()  # (T, B, C) from the encoder

        # CTC loss is calculated over duplicated inputs
        # sample is already duplicated for R-Drop
        if self.rdrop_alpha > 0:
            for k, v in sample.items():
                if k in ["target", "target_lengths"]:
                    sample[k] = torch.cat([v, v.clone()], dim=0)
                elif k == "net_input":
                    if sample[k]["src_tokens"].size(1) != sample[k]["src_lengths"].size(
                        0
                    ):
                        # for decoder CTC loss
                        sample[k]["src_lengths"] = torch.cat(
                            [
                                sample[k]["src_lengths"],
                                sample[k]["src_lengths"].clone(),
                            ],
                            dim=0,
                        )

        if "src_lengths" in sample["net_input"]:
            input_lengths = sample["net_input"]["src_lengths"]
        else:
            if net_output["padding_mask"] is not None:
                non_padding_mask = ~net_output["padding_mask"]
                input_lengths = non_padding_mask.long().sum(-1)
            else:
                input_lengths = lprobs.new_full(
                    (lprobs.size(1),), lprobs.size(0), dtype=torch.long
                )
                non_padding_mask = None

        # 以eos为分界线，将target分为num_spks部分，分别为各个speaker的target, mask掉其他部分的target
        eos_positions = sample["target"].eq(self.eos_idx)
        _targets_mask = eos_positions.cumsum(dim=1)     # (B, tagret_len)
        targets_mask = torch.zeros(_targets_mask.shape[0]*model.num_spks,
                                _targets_mask.shape[1], device=_targets_mask.device)
        for i in range(model.num_spks):
            targets_mask[i::model.num_spks] = _targets_mask.eq(i)
            
        # label 顺序变化，preds 顺序不变
        targets_mask = targets_mask.reshape(-1, model.num_spks, targets_mask.shape[-1]).unbind(1)
        targets_mask = list(itertools.permutations(targets_mask))
        targets_mask = torch.stack([torch.stack(t, dim=1) for t in targets_mask], dim=1).reshape(-1, model.num_perms*model.num_spks, sample["target"].shape[-1])

        targets= sample["target"].unsqueeze(1).expand(-1, model.num_perms*model.num_spks, -1).masked_fill(targets_mask == 0, 1)
        pad_mask = (targets != self.pad_idx) & (targets != self.eos_idx) & (targets_mask != 0)
        targets_flat = targets.masked_select(pad_mask)
        target_lengths = pad_mask.sum(-1).flatten()

        lprobs_repeat = lprobs.view(lprobs.shape[0], -1, model.num_spks, lprobs.shape[2]).repeat(1, 1, model.num_perms, 1).view(lprobs.shape[0], -1, lprobs.shape[2])
        input_lengths_repeat = input_lengths.repeat_interleave(model.num_perms)

        with torch.backends.cudnn.flags(enabled=False):
            if not model.is_callhome:
                ctc_loss = F.ctc_loss(
                    lprobs_repeat,
                    targets_flat,
                    input_lengths_repeat,
                    target_lengths,
                    blank=self.blank_idx,
                    reduction="none",
                    zero_infinity=self.zero_infinity,
                )
                ctc_loss, ctc_loss_min_index = ctc_loss.view(-1, model.num_perms, model.num_spks).mean(2).min(1)
                ctc_loss = ctc_loss.sum()
                loss = ctc_loss
            else:
                loss = ctc_loss = 0

            meta = sample["meta"]
            if model.recon_loss_type != "none" and model.training and not model.is_callhome:
                perm = [list(list(itertools.permutations(range(model.num_spks)))[i]) for i in ctc_loss_min_index]   # (B, num_spks)
                emb_separated = net_output["emb_separated"]
                emb_separated = emb_separated.view(-1, model.num_spks, emb_separated.shape[1], emb_separated.shape[2])     # pred
                # label 顺序变化，preds 顺序不变
                emb_spks = net_output["emb_spks"][torch.arange(emb_separated.shape[0]).unsqueeze(1), perm]                 # label
                if model.recon_loss_type == 'mse':
                    recon_loss = F.mse_loss(emb_separated.float(),
                                            emb_spks.float(), reduction='none').mean(dim=2).mean(dim=1).sum()
                elif model.recon_loss_type == 'sisnr':
                    recon_loss = (-sisnr(emb_separated.float(), emb_spks.float())).mean(dim=2).mean(dim=1).sum()
                loss = loss + recon_loss * model.recon_weight

            if model.diari_loss_type != "none":
                meta = sample["meta"]
                spks = [meta[i]["speakers"] for i in range(len(meta))]
                start_ratios = [meta[i]["delay_ratios"] for i in range(len(meta))]
                end_ratios = [meta[i]["end_ratios"] for i in range(len(meta))]

                if model.is_callhome:
                    n = non_padding_mask[::model.num_spks].unsqueeze(1).repeat((1, model.num_spks, 1))
                    d = torch.sigmoid(net_output["diari_result"]).masked_fill(n == 0, 0).float()
                    d_lengths = n.sum(2)[:, 0]

                    ovlp_rate = 1/2
                    shift_rate = 1 - ovlp_rate
                    window_len = d.shape[-1] # 999对应20秒
                    shift_len = int(shift_rate * window_len+0.5)
                    ovlp_len = window_len - shift_len
                    input_lengths = n.sum(dim=(2, 0))-(n.shape[0]-1) * ovlp_len
                    
                    diari_result = torch.zeros((len(meta), model.num_spks, input_lengths[0]), device=d.device)
                    diari_result[0, :, :window_len] = d[0]
                    diff_1s = [0]
                    diff_2s = [0]
                    for i in range(d.shape[0]-1):
                        if ovlp_len != 0:
                            overlap_part_1  = d[i, :, -ovlp_len:]
                            overlap_part_2 = d[i+1, :, :ovlp_len]
                            # 计算欧氏距离
                            diff_1 = torch.sqrt(torch.sum((overlap_part_1 - overlap_part_2)**2))
                            diff_2 = torch.sqrt(torch.sum((overlap_part_1 - overlap_part_2.flip(0))**2))
                            diff_1s.append(diff_1)
                            diff_2s.append(diff_2)
                            if diff_1s[-1] - diff_2s[-1] > 0:
                                d[i+1] = d[i+1].flip(0)     # 这个操作让overlap_part_2 也同时flip了
                            d[i+1, :, :ovlp_len] = (overlap_part_1 + overlap_part_2) / 2
                        diari_result[0, :, (i+1)*shift_len:(i+1)*shift_len+d_lengths[i+1]] = d[i+1, :, :d_lengths[i+1]]
                else:
                    diari_result = torch.sigmoid(net_output["diari_result"])
                    if non_padding_mask is not None:
                        diari_result = diari_result.masked_fill(non_padding_mask[::model.num_spks].unsqueeze(
                                                                            1).repeat((1, model.num_spks, 1)) == 0, 0)

                diari_label = torch.zeros_like(diari_result)
                for i in range(len(meta)):
                    spks_set = list(OrderedDict.fromkeys(spks[i]))
                    starts = (start_ratios[i] * input_lengths[::model.num_spks][i].tolist() + 0.5).astype(int)
                    ends = (end_ratios[i] * input_lengths[::model.num_spks][i].tolist() + 0.5).astype(int)
                    for j in range(len(spks[i])):
                        for k in range(len(spks_set)):
                            if spks[i][j] == spks_set[k]:
                                diari_label[i, k, starts[j]:ends[j]] = 1
                                break

                if not model.is_callhome:
                    # PIT 顺序由 CTC loss 决定
                    perm = [list(list(itertools.permutations(range(model.num_spks)))[i]) for i in ctc_loss_min_index]   # (B, num_spks)
                    diari_label = diari_label[torch.arange(diari_label.shape[0]).unsqueeze(1), perm]

                    diari_loss = F.binary_cross_entropy(diari_result.float(), diari_label.float(), reduction="none")
                    diari_loss = diari_loss.sum(2).mean(1).sum()
                    loss = loss + diari_loss * model.diari_weight
                else:
                    # 在 callhome数据集上， PIT 顺序由 diari_loss 决定
                    diari_label_perm = list(itertools.permutations(diari_label.unbind(1)))
                    diari_label_perm = [torch.stack(label, dim=1) for label in diari_label_perm]
                    diari_loss, diari_loss_min_index = torch.stack([F.binary_cross_entropy(diari_result.float(), label.float(),
                                            reduction='none').sum(2).mean(1) for label in diari_label_perm], dim=1).min(1)
                    ctc_loss_min_index = diari_loss_min_index
                    diari_loss = diari_loss.sum()
                    loss = loss + diari_loss * model.diari_weight
                    # # label 顺序变化，preds 顺序不变
                    # perm = [list(list(itertools.permutations(range(model.num_spks)))[i]) for i in diari_loss_min_index]

        sample_size = sample["target"].size(0) if self.sentence_avg else ntokens
        ntokens = (sample["ntokens"] if "ntokens" in sample else target_lengths.sum().item()) 
        ntokens = ntokens - (model.num_spks-1) * sample_size # 去除分隔符的数目

        logging_output = {
            "loss": utils.item(loss.data),  # * sample['ntokens']
            "ctc_loss": utils.item(ctc_loss),
            "diari_loss": utils.item(diari_loss) if model.diari_loss_type != "none" else 0.0,
            "recon_loss": utils.item(recon_loss) if model.recon_loss_type != "none" and self.training else 0.0,
            "ntokens": ntokens,
            "nsentences": sample["id"].numel(),
            "sample_size": sample_size,
        }

        if not model.training:
            pad_mask = (targets != self.pad_idx) & (targets != self.eos_idx) & (targets_mask != 0)
            targets = targets.masked_fill(pad_mask == 0, 1)
            targets_minloss = targets.view(-1, model.num_perms, model.num_spks, targets.shape[-1])[torch.arange(targets.shape[0]), ctc_loss_min_index].flatten(0,1)

            with torch.no_grad():
                lprobs_t = lprobs.transpose(0, 1).float().contiguous().cpu()

                c_err = 0
                c_len = 0
                w_errs = 0
                w_len = 0
                wv_errs = 0
                for lp, t, inp_l in zip(
                    lprobs_t,
                    targets_minloss,
                    input_lengths,
                ):
                    lp = lp[:inp_l].unsqueeze(0)

                    decoded = None
                    if self.w2l_decoder is not None:
                        decoded = self.w2l_decoder.decode(lp)
                        if len(decoded) < 1:
                            decoded = None
                        else:
                            decoded = decoded[0]
                            if len(decoded) < 1:
                                decoded = None
                            else:
                                decoded = decoded[0]

                    p = (t != self.task.target_dictionary.pad()) & (
                        t != self.task.target_dictionary.eos()
                    )
                    targ = t[p]
                    targ_units = self.task.target_dictionary.string(targ)
                    targ_units_arr = targ.tolist()

                    toks = lp.argmax(dim=-1).unique_consecutive()
                    pred_units_arr = toks[toks != self.blank_idx].tolist()

                    c_err += editdistance.eval(pred_units_arr, targ_units_arr)
                    c_len += len(targ_units_arr)

                    targ_words = post_process(targ_units, self.post_process).split()

                    pred_units = self.task.target_dictionary.string(pred_units_arr)
                    pred_words_raw = post_process(pred_units, self.post_process).split()

                    if decoded is not None and "words" in decoded:
                        pred_words = decoded["words"]
                        w_errs += editdistance.eval(pred_words, targ_words)
                        wv_errs += editdistance.eval(pred_words_raw, targ_words)
                    else:
                        dist = editdistance.eval(pred_words_raw, targ_words)
                        w_errs += dist
                        wv_errs += dist

                    w_len += len(targ_words)

                logging_output["wv_errors"] = wv_errs
                logging_output["w_errors"] = w_errs
                logging_output["w_total"] = w_len
                logging_output["c_errors"] = c_err
                logging_output["c_total"] = c_len

                # diarization DER evaluation
                if model.diari_loss_type != "none":                        
                    starts = [meta[i]["delays"] for i in range(len(meta))]
                    ends = [meta[i]["ends"] for i in range(len(meta))]
                    diari_ref = [list(zip(spks[i], starts[i], ends[i])) for i in range(len(meta))]

                    diari_result_binary = (diari_result > 0.5).float().cpu().numpy()
                    diari_hyp = []
                    for i in range(diari_result_binary.shape[0]):
                        diari_hyp.append([])
                        length = input_lengths[::model.num_spks][i].item()
                        uttr_duaration = max(meta[i]["ends"]) / max(meta[i]["end_ratios"])
                        scale = uttr_duaration / length
                        for j in range(model.num_spks):
                            start = 0
                            end = 0

                            while end < length:
                                if diari_result_binary[i, j, end] == 1:
                                    end += 1
                                    if end == length:
                                        if end - start > 0:
                                            diari_hyp[i].append([str(j), start*scale, end*scale])
                                else:
                                    if end - start > 0:
                                        diari_hyp[i].append([str(j), start*scale, end*scale])
                                    start = end + 1
                                    end = start

                    diari_metrics = DiarizationErrorRate(collar=0.25)
                    for i in range(len(meta)):
                        ref = Annotation()
                        for j in range(len(diari_ref[i])):
                            ref[Segment(*diari_ref[i][j][1:])] = diari_ref[i][j][0]
                        hyp = Annotation()
                        for j in range(len(diari_hyp[i])):
                            hyp[Segment(*diari_hyp[i][j][1:])] = diari_hyp[i][j][0]
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", UserWarning)
                            diari_metrics(ref, hyp)

                    logging_output["diari_duration"] = diari_metrics['total']
                    logging_output["diari_miss"] = diari_metrics['missed detection']
                    logging_output["diari_falarm"] = diari_metrics['false alarm']
                    logging_output["diari_conf"] = diari_metrics['confusion']
                    logging_output["diari_der"] = abs(diari_metrics) * diari_metrics['total']
                    pass
        return loss, sample_size, logging_output

    @staticmethod
    def reduce_metrics(logging_outputs) -> None:
        """Aggregate logging outputs from data parallel training."""

        ntokens = utils.item(sum(log.get("ntokens", 0) for log in logging_outputs))
        nsentences = utils.item(
            sum(log.get("nsentences", 0) for log in logging_outputs)
        )
        sample_size = utils.item(
            sum(log.get("sample_size", 0) for log in logging_outputs)
        )

        # log打印各种loss
        for loss_type in ['loss', 'ctc_loss', 'diari_loss', 'recon_loss']:
            loss_sum = utils.item(sum(log.get(loss_type, 0) for log in logging_outputs))
            metrics.log_scalar(
                loss_type, loss_sum / sample_size / math.log(2), sample_size, round=3
            )
            if sample_size != ntokens and loss_type == "loss":
                metrics.log_scalar(
                    "nll_loss", loss_sum / ntokens / math.log(2), ntokens, round=3
                )
        metrics.log_scalar("ntokens", ntokens)
        metrics.log_scalar("nsentences", nsentences)

        c_errors = sum(log.get("c_errors", 0) for log in logging_outputs)
        metrics.log_scalar("_c_errors", c_errors)
        c_total = sum(log.get("c_total", 0) for log in logging_outputs)
        metrics.log_scalar("_c_total", c_total)
        w_errors = sum(log.get("w_errors", 0) for log in logging_outputs)
        metrics.log_scalar("_w_errors", w_errors)
        wv_errors = sum(log.get("wv_errors", 0) for log in logging_outputs)
        metrics.log_scalar("_wv_errors", wv_errors)
        w_total = sum(log.get("w_total", 0) for log in logging_outputs)
        metrics.log_scalar("_w_total", w_total)

        if c_total > 0:
            metrics.log_derived(
                "uer",
                lambda meters: safe_round(
                    meters["_c_errors"].sum * 100.0 / meters["_c_total"].sum, 3
                )
                if meters["_c_total"].sum > 0
                else float("nan"),
            )
        if w_total > 0:
            metrics.log_derived(
                "wer",
                lambda meters: safe_round(
                    meters["_w_errors"].sum * 100.0 / meters["_w_total"].sum, 3
                )
                if meters["_w_total"].sum > 0
                else float("nan"),
            )
            metrics.log_derived(
                "raw_wer",
                lambda meters: safe_round(
                    meters["_wv_errors"].sum * 100.0 / meters["_w_total"].sum, 3
                )
                if meters["_w_total"].sum > 0
                else float("nan"),
            )

        # diarization DER evaluation
        # DER = sum(DER[i] * duration[i]) / sum(duration)
        if logging_outputs[0].get("diari_duration", 0) > 0:
            diari_duration = sum(log.get("diari_duration", 0) for log in logging_outputs)
            diari_miss = sum(log.get("diari_miss", 0) * 100 for log in logging_outputs) / diari_duration
            diari_falarm = sum(log.get("diari_falarm", 0) * 100 for log in logging_outputs) / diari_duration
            diari_conf = sum(log.get("diari_conf", 0) * 100 for log in logging_outputs) / diari_duration
            diari_der = sum(log.get("diari_der", 0) * 100 for log in logging_outputs) / diari_duration

            metrics.log_scalar("diari_duration", diari_duration, round=3)
            metrics.log_scalar("diari_miss", diari_miss, round=3)
            metrics.log_scalar("diari_falarm", diari_falarm, round=3)
            metrics.log_scalar("diari_conf", diari_conf, round=3)
            metrics.log_scalar("diari_der", diari_der, round=3)        
