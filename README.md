# Sidecar

## Setup
1. Create a conda environment with `Python=3.9`. Other versions of Python may work but are not tested.

2. Install `PyTorch` version 1.12.1 with your CUDA version. 

3. Install `fairseq` (commit 7409af7f9a7b6ddac4cbfe7cafccc715b3c1b21e) repo:
```bash
git clone https://github.com/facebookresearch/fairseq; cd fairseq
git checkout 7409af7f9a7b6ddac4cbfe7cafccc715b3c1b21e
pip install ./
```

4. Clone this repo:
```bash
git clone https://github.com/lingweimeng/Sidecar.git
```

## Notes
Due to the necessity of modifying the structure of the pre-trained ASR model from fairseq for sidecar, the `self.model.load_state_dict` part in the `trainer.py` file needs to have `strict=False` set. As a result, it is necessary to change the training section of the fairseq code (`hydra_train.py`, `train.py`, `trainer.py`) and place it under the sidecar folder. We also modified the `load_dataset` part of these files to make loading multi-speaker training data easier.


## Data
Please organize data like those in `sidecar/datasets`.

## Run
Training example:
```bash
# Check the config file for more details, including the data path, model path, etc.
python sidecar/hydra_train.py \
    --config-dir sidecar/config \
    --config-name ovlp_libri2mix_w2v.yaml \
    common.user_dir=/PATH_TO_SIDECAR/sidecar
```

Inference example:
```bash
python sidecar/infer.py \
    --config-dir sidecar/config \
    --config-name infer.yaml \
    common.user_dir=/PATH_TO_SIDECAR/sidecar \
    common_eval.path=/PATH_TO_CHECKPOINTS/checkpoints/checkpoint_best.pt \
    +common_eval.results_path=./outputs/decode \
    +task.data=DATA_PATH/data/LibriSpeechMix-2spkr \
    dataset.gen_subset=test_clean

```
