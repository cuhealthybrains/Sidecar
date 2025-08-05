# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import logging
import os
import sys
import time
import io

import jsonlines

import numpy as np
import torch
import torch.nn.functional as F

from fairseq.data.audio.raw_audio_dataset import RawAudioDataset
from fairseq.data.data_utils import compute_block_mask_1d, get_buckets, get_bucketed_sizes
from fairseq.data.audio.audio_utils import (
    parse_path,
    read_from_stored_zip,
    is_sf_audio_data,
)
from fairseq.data.text_compressor import TextCompressor, TextCompressionLevel


logger = logging.getLogger(__name__)


class RawOverlapAudioDataset(RawAudioDataset):
    def collater(self, samples):
        '''
        重写collater，将overlapped wav, source wavs拼接为一个, 并且mask
        不用reconstrcution时，没有source wavs
        '''
        samples = [s for s in samples if s["source"] is not None]
        if len(samples) == 0:
            return {}

        if samples[0]["source"].dim() == 1:
            sources = [s["source"] for s in samples]
            sizes = [len(s) for s in sources]

            if self.pad:
                target_size = min(max(sizes), self.max_sample_size)
            else:
                target_size = min(min(sizes), self.max_sample_size)

            collated_sources = sources[0].new_zeros(len(sources), target_size)
            padding_mask = (
                torch.BoolTensor(collated_sources.shape).fill_(False) if self.pad else None
            )
            for i, (source, size) in enumerate(zip(sources, sizes)):
                diff = size - target_size
                if diff == 0:
                    collated_sources[i] = source
                elif diff < 0:
                    assert self.pad
                    collated_sources[i] = torch.cat(
                        [source, source.new_full((-diff,), 0.0)]
                    )
                    padding_mask[i, diff:] = True
                else:
                    collated_sources[i] = self.crop_to_max_size(source, target_size)            
        else:
            sources = [s["source"] for s in samples]
            sizes = [s["source_lens"] for s in samples]

            if self.pad:
                target_size = min(np.max(sizes), self.max_sample_size)
            else:
                target_size = min(np.min(sizes), self.max_sample_size)

            collated_sources = sources[0].new_zeros(len(sources), sources[0].shape[0], target_size)
            padding_mask = (
                torch.BoolTensor(collated_sources.shape).fill_(False) if self.pad else None
            )
            for i, (source, size) in enumerate(zip(sources, sizes)):
                diff = size - target_size
                if diff[0] == 0:
                    collated_sources[i] = source
                elif diff[0] < 0:
                    assert self.pad
                    collated_sources[i] = torch.cat(
                        [source, source.new_full((source.shape[0], -diff[0]), 0.0)], dim=1
                    )
                    padding_mask[i, :, diff[0]:] = True
                else:
                    collated_sources[i] = self.crop_to_max_size(source, target_size)
                
                # 进一步mask较短的wav
                for j in range(1, len(diff)):
                    if diff[j] < 0:
                        padding_mask[i, j, diff[j]:] = True

        input = {"source": collated_sources}
        out = {"id": torch.LongTensor([s["id"] for s in samples]), "meta": [s["meta"] for s in samples]}
        if self.pad:
            input["padding_mask"] = padding_mask

        if hasattr(self, "num_buckets") and self.num_buckets > 0:
            assert self.pad, "Cannot bucket without padding first."
            bucket = max(self._bucketed_sizes[s["id"]] for s in samples)
            num_pad = bucket - collated_sources.size(-1)
            if num_pad:
                input["source"] = self._bucket_tensor(collated_sources, num_pad, 0)
                input["padding_mask"] = self._bucket_tensor(padding_mask, num_pad, True)

        if "precomputed_mask" in samples[0]:
            target_size = self._get_mask_indices_dims(target_size)
            collated_mask = torch.cat(
                [
                    self.crop_to_max_size(s["precomputed_mask"], target_size, dim=1)
                    for s in samples
                ],
                dim=0,
            )
            input["precomputed_mask"] = collated_mask

        out["net_input"] = input
        return out


class FileOverlapAudioDataset(RawOverlapAudioDataset):
    def __init__(
        self,
        manifest_path,
        split,
        sample_rate,
        max_sample_size=None,
        min_sample_size=0,
        shuffle=True,
        pad=False,
        normalize=False,
        num_buckets=0,
        compute_mask=False,
        text_compression_level=TextCompressionLevel.none,
        recon_loss_type='none',
        is_callhome=False,
        num_spks=2,
        jsonl_file=True,
        **mask_compute_kwargs,
    ):
        super().__init__(
            sample_rate=sample_rate,
            max_sample_size=max_sample_size,
            min_sample_size=min_sample_size,
            shuffle=shuffle,
            pad=pad,
            normalize=normalize,
            compute_mask=compute_mask,
            **mask_compute_kwargs,
        )
        self.split = split
        self.recon_loss_type = recon_loss_type
        self.is_callhome = is_callhome
        self.num_spks = num_spks
        
        self.text_compressor = TextCompressor(level=text_compression_level)

        skipped = 0
        self.fnames = []
        sizes = []
        self.skipped_indices = set()

        with open(manifest_path, "r") as f:
            self.root_dir = f.readline().strip()
            for i, line in enumerate(f):
                items = line.strip().split("\t")
                assert len(items) == 2, line
                sz = int(items[1])
                if min_sample_size is not None and sz < min_sample_size:
                    skipped += 1
                    self.skipped_indices.add(i)
                    continue
                self.fnames.append(self.text_compressor.compress(items[0]))
                sizes.append(sz)
        logger.info(f"loaded {len(self.fnames)}, skipped {skipped} samples")

        self.sizes = np.array(sizes, dtype=np.int64)

        try:
            import pyarrow

            self.fnames = pyarrow.array(self.fnames)
        except:
            logger.debug(
                "Could not create a pyarrow array. Please install pyarrow for better performance"
            )
            pass

        self.set_bucket_info(num_buckets)

        self.jsonl_file = None
        if jsonl_file:
            self.jsonl_file = manifest_path.replace('.tsv', '.jsonl')
            self.jsonl = []
            with open(self.jsonl_file, "r+", encoding="utf8") as f:
                for item in jsonlines.Reader(f):
                    if 'delay_ratios' not in item or 'end_ratios' not in item:
                        item['speakers'] = np.array(item['speakers'])
                        item['delays'] = np.array(item['delays'])
                        item['durations'] = np.array(item['durations'])
                        item['ends'] = item['delays'] + item['durations']
                        item['delay_ratios'] = item['delays'] / max(item['ends'])
                        item['end_ratios'] = item['ends'] / max(item['ends'])
                    self.jsonl.append(item)

    def __getitem__(self, index):
        import soundfile as sf

        fn = self.fnames[index]
        fn = fn if isinstance(self.fnames, list) else fn.as_py()
        fn = self.text_compressor.decompress(fn)
        path_or_fp = os.path.join(self.root_dir, fn)
        _path, slice_ptr = parse_path(path_or_fp)
        if len(slice_ptr) == 2:
            byte_data = read_from_stored_zip(_path, slice_ptr[0], slice_ptr[1])
            assert is_sf_audio_data(byte_data)
            path_or_fp = io.BytesIO(byte_data)

        retry = 3
        wav = None
        for i in range(retry):
            try:
                wav, curr_sample_rate = sf.read(path_or_fp, dtype="float32")
                break
            except Exception as e:
                logger.warning(
                    f"Failed to read {path_or_fp}: {e}. Sleeping for {1 * i}"
                )
                time.sleep(1 * i)

        if wav is None:
            raise Exception(f"Failed to load {path_or_fp}")

        source_lens = [len(wav)]
        wavs = [wav]
        meta = self.jsonl[index] if self.jsonl_file else None
        
        if self.is_callhome:
            # 如果是callhome数据集，将其切分为每 clip_len 一个片段，片段间重叠 50%

            # window_size = -1
            window_size = self.sample_rate * 30
            ovlp_rate = 1/2
            if window_size >= 0:
                shift_rate = 1 - ovlp_rate
                shift = int(window_size * shift_rate)
                ovlp = window_size - shift
                num_windows = round((len(wav) - window_size) / shift + 0.5) + 1
                source_lens = sorted([window_size] * (num_windows - 1) + [len(wav) - (num_windows - 1) * shift], reverse=True)
                # 考虑shift，切分wav
                wavs = [wav[sum(source_lens[:i]) - i * ovlp: sum(source_lens[:i+1]) - i * ovlp] for i in range(num_windows)]
                wavs = [np.pad(w, (0, max(source_lens) - len(w)), 'constant') for w in wavs]
                wav = np.stack(wavs, axis=0)

        if self.recon_loss_type != 'none' and 'train' in self.split:
            path_or_fps = meta['wavs']
            starts = meta['delays']
            for i in range(len(path_or_fps)):
                path_si = os.path.join(self.root_dir, path_or_fps[i])
                start = starts[i]
                wav_si, _ = sf.read(path_si, dtype="float32")
                wav_si = np.pad(wav_si, (int(start*self.sample_rate), 0), 'constant')
                # 将wav_si padding 为 wav_mix 的长度
                wav_si = np.pad(wav_si, (0, source_lens[0] - len(wav_si)), 'constant')
                source_lens.append(len(wav_si))
                wavs.append(wav_si)

            wav = np.stack(wavs, axis=0)
        
        feats = torch.from_numpy(wav).float()

        if curr_sample_rate != self.sample_rate:
            raise Exception(f"sample rate: {curr_sample_rate}, need {self.sample_rate}")

        if self.normalize:
            with torch.no_grad():
                feats = F.layer_norm(feats, [feats.shape[-1]]) if feats.dim() == 2 else F.layer_norm(feats, feats.shape)

        v = {"id": index, "source": feats, "source_lens": source_lens, "meta": meta}

        if self.is_compute_mask:
            T = self._get_mask_indices_dims(feats.size(-1))
            mask = compute_block_mask_1d(
                shape=(self.clone_batch, T),
                mask_prob=self.mask_prob,
                mask_length=self.mask_length,
                mask_prob_adjust=self.mask_prob_adjust,
                inverse_mask=self.inverse_mask,
                require_same_masks=True,
                expand_adjcent=self.expand_adjacent,
                mask_dropout=self.mask_dropout,
                non_overlapping=self.non_overlapping,
            )

            v["precomputed_mask"] = mask

        return v


# class BinarizedAudioDataset(RawAudioDataset):
#     def __init__(
#         self,
#         data_dir,
#         split,
#         sample_rate,
#         max_sample_size=None,
#         min_sample_size=0,
#         shuffle=True,
#         pad=False,
#         normalize=False,
#         num_buckets=0,
#         compute_mask=False,
#         **mask_compute_kwargs,
#     ):
#         super().__init__(
#             sample_rate=sample_rate,
#             max_sample_size=max_sample_size,
#             min_sample_size=min_sample_size,
#             shuffle=shuffle,
#             pad=pad,
#             normalize=normalize,
#             compute_mask=compute_mask,
#             **mask_compute_kwargs,
#         )

#         from fairseq.data import data_utils, Dictionary

#         self.fnames_dict = Dictionary.load(os.path.join(data_dir, "dict.txt"))

#         root_path = os.path.join(data_dir, f"{split}.root")
#         if os.path.exists(root_path):
#             with open(root_path, "r") as f:
#                 self.root_dir = next(f).strip()
#         else:
#             self.root_dir = None

#         fnames_path = os.path.join(data_dir, split)
#         self.fnames = data_utils.load_indexed_dataset(fnames_path, self.fnames_dict)
#         lengths_path = os.path.join(data_dir, f"{split}.lengths")

#         with open(lengths_path, "r") as f:
#             for line in f:
#                 sz = int(line.rstrip())
#                 assert (
#                     sz >= min_sample_size
#                 ), f"Min sample size is not supported for binarized dataset, but found a sample with size {sz}"
#                 self.sizes.append(sz)

#         self.sizes = np.array(self.sizes, dtype=np.int64)

#         self.set_bucket_info(num_buckets)
#         logger.info(f"loaded {len(self.fnames)} samples")

#     def __getitem__(self, index):
#         import soundfile as sf

#         fname = self.fnames_dict.string(self.fnames[index], separator="")
#         if self.root_dir:
#             fname = os.path.join(self.root_dir, fname)

#         wav, curr_sample_rate = sf.read(fname)
#         feats = torch.from_numpy(wav).float()
#         feats = self.postprocess(feats, curr_sample_rate)
#         v = {"id": index, "source": feats}

#         if self.is_compute_mask:
#             T = self._get_mask_indices_dims(feats.size(-1))
#             mask = compute_block_mask_1d(
#                 shape=(self.clone_batch, T),
#                 mask_prob=self.mask_prob,
#                 mask_length=self.mask_length,
#                 mask_prob_adjust=self.mask_prob_adjust,
#                 inverse_mask=self.inverse_mask,
#                 require_same_masks=True,
#                 expand_adjcent=self.expand_adjacent,
#                 mask_dropout=self.mask_dropout,
#                 non_overlapping=self.non_overlapping,
#             )

#             v["precomputed_mask"] = mask

#         return v
