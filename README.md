# OTMP

**Optimal Transport-Guided Multi-Proxy Learning for Unsupervised Day–Night Vehicle Re-Identification**

PyTorch implementation for DN-348, DN-Wild and the visible–infrared person
retrieval benchmark RegDB. This repository contains training and evaluation
code only. Obtain the datasets separately.

## Method

1. **In-domain learning.** A dual-stem AGW encoder extracts features for
   each domain. At each epoch, k-reciprocal Jaccard distance and DBSCAN
   produce local pseudo-labels. Outliers do not enter the memory banks.
2. **Optimal Transport-Guided Association (OTGA).** A log-domain Sinkhorn
   solver balances a night-by-day cost matrix with uniform marginals. Each
   night cluster selects its most likely day cluster. The retained pairs
   are ranked by the original center cosine similarity. Several night
   clusters may inherit one day label. Rejected clusters keep unique labels.
3. **Domain-Preserving Proxy Learning (DPP).** Each cluster keeps its own
   update slot, even when several slots share a global label. The global
   loss uses all same-label proxies as positives and fills the remaining
   candidate budget with the highest-scoring negatives. Joint training
   keeps the local losses and ramps up the global loss weight to 0.3
   over the first ten epochs.

See [association.py](otmp/association.py) for OTGA, [memory.py](otmp/memory.py)
for the contrastive objectives and [training.py](otmp/training.py) for the
two training phases.

## Setup

Use a Python environment with a compatible PyTorch and torchvision pair.
For GPU training, install the CUDA build of PyTorch for your machine first.
The nearest-neighbor search uses the CPU FAISS index. Install one FAISS
distribution in the environment.

```bash
git clone https://github.com/Emiliadis/OTMP.git
cd OTMP
python -m pip install -r requirements.txt
python main.py --help
```

Use a single GPU for training. Set `CUDA_VISIBLE_DEVICES` before launching
to choose the device. CPU execution is available for small checks.
DN-Wild requires substantial host RAM. Its dense distance matrix alone
takes about 4.7 GiB per domain, before DBSCAN and temporary arrays.

## Dataset layout

Pass the directory that contains the split files to `--root`.

```text
DN348/
  day/                              night/
  train_test_split/
    train_list_day.txt              train_list_night.txt
    test_list_day.txt               test_list_night.txt

DNWILD/
  day/                              night/
  train_test_split/
    day_train.txt                   night_train.txt
    day_query.txt                   night_query.txt
    day_test.txt                    night_test.txt

RegDB/
  Visible/                          Thermal/
  idx/
    train_visible_1.txt             train_thermal_1.txt
    test_visible_1.txt              test_thermal_1.txt
    ...                             # trials 2 through 10
```

Vehicle lists contain paths relative to the domain directory, starting
with the vehicle ID directory. RegDB lists contain a root-relative path
and an identity separated by whitespace. Training reads only the image
paths. Evaluation reads the identities. DN-Wild uses separate official
query and gallery lists for each direction.

## Train

```bash
python main.py dn348  --root /data/DN348
python main.py dnwild --root /data/DNWILD
python main.py regdb  --root /data/RegDB --trial 1
```

The first run downloads the ImageNet ResNet-50 initialization via PyTorch.
For offline initialization, supply `--imagenet /path/to/resnet50-19c8e357.pth`.
For an existing in-domain encoder, skip initialization and run joint learning:

```bash
python main.py dn348 --root /data/DN348 --in-domain runs/dn348/in_domain.pth
```

| Dataset | Input (H × W) | DBSCAN radius | Retention | Epochs (local + joint) | Iterations per epoch (local / joint) |
| --- | --- | --- | --- | --- | --- |
| DN-348 | 256 × 256 | 0.45 | 0.85 | 50 + 50 | 200 / 200 |
| DN-Wild | 256 × 256 | 0.50 | 0.85 | 50 + 50 | 100 / 200 |
| RegDB | 288 × 144 | 0.30 | 0.90 | 50 + 70 | 200 / 200 |

Each DN-Wild epoch samples half of the day images and all night images.
Vehicle initialization follows the in-domain part of PGM. Joint learning
uses separate mean and hard-sample memory entries per proxy. RegDB uses
hybrid memories in both phases and mixed precision in the joint encoder on
CUDA. The RegDB association direction is thermal to visible.

The default contrastive temperature is 0.05 and the OT regularization is
0.03. Override them with `--temperature` and `--epsilon`. Use `--rho` for
retention. Each phase starts a fresh Adam optimizer. To change the training
length, set `--local-epochs`, `--joint-epochs` or `--iters`.

## Evaluate

The selected encoders are written to `runs/<dataset>/in_domain.pth` and
`runs/<dataset>/joint.pth`, with an extra `trial_<n>/` directory for RegDB.
Use `--output` to change the run root when comparing settings. Load only
trusted checkpoints.

```bash
python main.py dn348 --root /data/DN348 --evaluate runs/dn348/joint.pth
python main.py dnwild --root /data/DNWILD --evaluate runs/dnwild/joint.pth
python main.py regdb --root /data/RegDB --trial 1 --evaluate runs/regdb/trial_1/joint.pth
```

For consistency with the experiments, checkpoint selection uses **test
Rank-1** in day-to-night (D2N) or visible-to-infrared (V2I) retrieval.
Both directions use that same checkpoint. The evaluator averages original
and horizontally flipped features, normalizes them and reports Rank-1,
Rank-5, Rank-10, Rank-20, mAP and mINP in percent.

Train independently on all ten official RegDB splits and average the
final scores per direction across trials:

```bash
for trial in {1..10}; do
    python main.py regdb --root /data/RegDB --trial "$trial" || exit 1
done
```

## Acknowledgments

This implementation builds on [BMIL](https://arxiv.org/abs/2512.07760),
[PGM](https://github.com/zesenwu23/USL-VI-ReID), AGW, Cluster Contrast
and the k-reciprocal encoding of Zhong et al. (CVPR 2017).
See [third-party notices](THIRD_PARTY_NOTICES.md).
