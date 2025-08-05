import logging
import os

from argparse import Namespace

from ..data import FileOverlapAudioDataset
from fairseq.data import AddTargetDataset, SubsampleDataset
from fairseq.data.text_compressor import TextCompressor, TextCompressionLevel
from fairseq.tasks import register_task
from fairseq.tasks.audio_finetuning import AudioFinetuningConfig, AudioFinetuningTask

logger = logging.getLogger(__name__)


class LabelEncoder(object):
    def __init__(self, dictionary):
        self.dictionary = dictionary

    def __call__(self, label):
        return self.dictionary.encode_line(
            label, append_eos=False, add_if_not_exist=False
        )


def label_len_fn(label):
    return len(label.split(" "))


@register_task("audio_sidecar_finetuning", dataclass=AudioFinetuningConfig)
class AudioSidecarFinetuningTask(AudioFinetuningTask):
    """ """

    cfg: AudioFinetuningConfig

    def __init__(
        self,
        cfg: AudioFinetuningConfig,
    ):
        super().__init__(cfg)
        self.blank_symbol = "<s>"

        self.state.add_factory("target_dictionary", self.load_target_dictionary)

    def load_dataset(
        self, split: str, task_cfg: AudioFinetuningConfig = None, **kwargs
    ):
        data_path = self.cfg.data
        task_cfg = task_cfg or self.cfg

        # upgrade old task
        if isinstance(task_cfg, Namespace):
            if not hasattr(task_cfg, "autoregressive"):
                task_cfg.autoregressive = not task_cfg.criterion == "ctc"

        text_compression_level = getattr(
            TextCompressionLevel, str(self.cfg.text_compression_level)
        )

        compute_mask = getattr(task_cfg, "precompute_mask_config", None) is not None
        mask_args = {}
        if compute_mask:
            mask_args = task_cfg.precompute_mask_config

        # if getattr(task_cfg, "binarized_dataset", False):
        #     self.datasets[split] = BinarizedAudioDataset(
        #         data_path,
        #         split=split,
        #         sample_rate=task_cfg.get("sample_rate", self.cfg.sample_rate),
        #         max_sample_size=self.cfg.max_sample_size,
        #         min_sample_size=self.cfg.min_sample_size,
        #         pad=task_cfg.labels is not None or task_cfg.enable_padding,
        #         normalize=task_cfg.normalize,
        #         num_buckets=self.cfg.num_batch_buckets or int(self.cfg.tpu),
        #         compute_mask=compute_mask,
        #         **mask_args,
        #     )
        # else:
        manifest_path = os.path.join(data_path, "{}.tsv".format(split))

        self.datasets[split] = FileOverlapAudioDataset(
            manifest_path=manifest_path,
            split=split,
            sample_rate=task_cfg.get("sample_rate", self.cfg.sample_rate),
            max_sample_size=self.cfg.max_sample_size,
            min_sample_size=self.cfg.min_sample_size,
            pad=task_cfg.labels is not None or task_cfg.enable_padding,
            normalize=task_cfg.normalize,
            num_buckets=self.cfg.num_batch_buckets or int(self.cfg.tpu),
            text_compression_level=text_compression_level,
            compute_mask=compute_mask,
            recon_loss_type=kwargs.get("recon_loss_type", 'none'),
            is_callhome=kwargs.get("is_callhome", False),
            num_spks=kwargs.get("num_spks", 2),
            jsonl_file=kwargs.get("jsonl_file", False),
            **mask_args,
        )

        if getattr(task_cfg, "subsample", 1) < 1:
            self.datasets[split] = SubsampleDataset(
                self.datasets[split],
                task_cfg.subsample,
                shuffle=True,
                seed=task_cfg.seed,
            )

        if self.cfg.tpu and task_cfg.inferred_w2v_config.mask_channel_prob == 0.0:
            logger.info(
                "Pretraining on TPUs may suffer convergence "
                "issues when training with `mask_channel_prob` value of "
                "0. You may want to set this to a low value close to 0."
            )

        # The above part is copied from the AudioPretrainingTask class
        # The following part is copied from the AudioFinetuningTask class

        task_cfg = task_cfg or self.cfg
        assert task_cfg.labels is not None
        text_compression_level = getattr(
            TextCompressionLevel, str(self.cfg.text_compression_level)
        )
        data_path = self.cfg.data
        if os.path.exists(os.path.join(data_path, f"{split}.{task_cfg.labels}")):
            label_path = os.path.join(data_path, f"{split}.{task_cfg.labels}")
        else:
            label_path = os.path.join(data_path, f"{split.split('_')[0]}.{task_cfg.labels}")
        skipped_indices = getattr(self.datasets[split], "skipped_indices", set())
        text_compressor = TextCompressor(level=text_compression_level)
        with open(label_path, "r") as f:
            labels = [
                text_compressor.compress(l)
                for i, l in enumerate(f)
                if i not in skipped_indices
            ]

        assert len(labels) == len(self.datasets[split]), (
            f"labels length ({len(labels)}) and dataset length "
            f"({len(self.datasets[split])}) do not match"
        )

        process_label = LabelEncoder(self.target_dictionary)

        self.datasets[split] = AddTargetDataset(
            self.datasets[split],
            labels,
            pad=self.target_dictionary.pad(),
            eos=self.target_dictionary.eos(),
            batch_targets=True,
            process_label=process_label,
            label_len_fn=label_len_fn,
            add_to_input=task_cfg.get("autoregressive", False),
            text_compression_level=text_compression_level,
        )
