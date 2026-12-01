# ADRL

**Adaptive Disentangled Representation Learning for Incomplete Multi-View Multi-Label Classification**

Quanjiang Li, Zhiming Liu, Yang Li, Tianxiang Xu, Tingjin Luo, and Chenping Hou. IEEE Transactions on Pattern Analysis and Machine Intelligence manuscript. [Earlier preprint](https://arxiv.org/abs/2601.05785).

## Run

Python 3.10 or newer.

```bash
python -m pip install torch numpy scipy
```

From the repository root, use Bash to run the original 50%/50% splits.

```bash
run() {
    local dataset="$1"
    shift
    local seed checkpoint
    for seed in 1 2 3; do
        checkpoint="checkpoints/${dataset}_${seed}.pt"
        python train.py --dataset "$dataset" --label-missing-rate .5 \
            --feature-missing-rate .5 --seed "$seed" --device "${ADRL_DEVICE:-auto}" \
            --checkpoint "$checkpoint" --threshold 20.0855369232 \
            --dropout .35 --weight-decay .0003 --mask-length 25 --positive-temper .25 \
            --neighbor-weight .65 --recovered-weight .5 "$@" || return 1
        python evaluate.py --dataset "$dataset" --label-missing-rate .5 \
            --feature-missing-rate .5 --seed "$seed" --device "${ADRL_DEVICE:-auto}" \
            --checkpoint "$checkpoint" || return 1
    done
}

run pascal07_six_view --classifier-scale 4 --epochs 14 --patience 5
```

Set `ADRL_DEVICE=cpu` for CPU runs or `ADRL_DEVICE=cuda:N` for a specific CUDA device. Training selects the checkpoint by validation AP. To evaluate the ADRL backbone alone, pass `--neighbor-weight 0 --recovered-weight 1` to `evaluate.py`.

For another dataset, put its MATLAB file at `data/<dataset>.mat` and each split at `Index/<dataset>/<dataset>_label_missing_rate_<rate>_feature_missing_rate_<rate>_seed_<seed>.mat`. Pass the dataset name, both rates, and the seed. Use `--root-dir` to select another directory containing `data/` and `Index/`.
