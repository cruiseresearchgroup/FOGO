# FOGO: Forgetting-aware Orthogonalization Optimizer (NeurIPS 2026)

Toan Nguyen, Yang Liu, Trung Le, Celso De Melo, Flora D. Salim

<p align="center">
  <a href="https://arxiv.org/abs/2606.10406">[Paper]</a> |
  <a href="https://cruiseresearchgroup.github.io/FOGO/">[Project Page]</a> |
  <a href="https://neurips.cc/virtual/2026/poster/152816">[NeurIPS]</a>
</p>

Official PyTorch implementation of **FOGO** (NeurIPS 2026).

Standard training and continual learning have largely been studied as separate
problems, with their own benchmarks, methods and metrics. We take a step toward
unifying them. In both, forgetting comes from interference between new updates
and existing knowledge. In standard training, gradients dominated by frequent
data suppress rare but useful update directions at every step (short-term
forgetting). When this knowledge is not revisited, as in a sequence of tasks,
the losses accumulate into the long-term forgetting studied in continual
learning.

FOGO addresses both regimes with one update rule. It extends Muon's
orthogonalized momentum with a compact memory of past update directions, uses
this memory to correct conflicting updates at every step, and protects important
directions at task boundaries. It stores no training data.

Highlights from the paper:

* **Class-imbalanced CIFAR-10:** higher accuracy on rare and frequent classes than
  Adam and Muon, and about 6 points less rare-class forgetting.
* **PACS, domain-incremental:** without replay, FOGO forgets less than Adam, Muon,
  CBP and FIRE with a 57.4 MB replay buffer, using 0.55 MB of memory.
* **CIFAR-100, task-incremental (GPM protocol):** 72.05% average accuracy against
  70.67% for GPM, without storing any samples.
* **LLaVA-1.5-7B on ten VQA v2 tasks:** the sum of forgetting drops from 17.39
  (Muon) and 18.12 (AdamW) to 7.14, with the best average accuracy.
* **GPT-2 Small pretraining:** faster convergence than AdamW and Muon.

## How FOGO works

<p align="center">
  <img src="assets/fogo_overview.png" width="100%" alt="FOGO update">
</p>

**(a) Orthogonalized momentum.** As in Muon, the momentum of a weight matrix is
orthogonalized with Newton-Schulz iterations, so that a few dominant directions
cannot take over the update. FOGO keeps a slow and a fast stream.

**(b) Correction in a projected space.** The rows of both streams are mapped from
`n` to `d << n` dimensions by a fixed random sign (Rademacher) matrix, which
approximately preserves the angles between rows. There, the two streams are
fused, a short-term filter reduces the components that conflict with the memory,
and long-term protection keeps the update nearly orthogonal to directions frozen
at earlier tasks. A closed-form proximal step maps the correction back to the
weights.

**(c) Directional memory.** The memory is a codebook of `C` centroids in the
projected space; each centroid tracks, by a moving average, the update rows
assigned to it. At the end of a task the most important centroids are frozen.
For task sequences without replay, FOGO can instead keep a second-order memory:
an orthonormal basis `Q` built from the covariance of the filtered rows, to which
later updates are kept orthogonal. The Task-IL experiments use this memory, without
projection ([Section 5.4](#54-task-incremental-learning-on-cifar-100-gpm-protocol)).
In standard training nothing is frozen, and only the short-term filter acts.

> **Naming.** FOGO was called COPE during development. The code uses `fogo` /
> `FOGO` everywhere; only the Task-IL reference logs, written before the rename,
> still print `cope`.

## Citation

```bibtex
@inproceedings{nguyen2026fogo,
  title     = {{FOGO}: Forgetting-aware Orthogonalization Optimizer},
  author    = {Nguyen, Toan and Liu, Yang and Le, Trung and De Melo, Celso and Salim, Flora D.},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

---

## 1. Results

AP: average accuracy over all tasks after the last task. AF: average forgetting.
We ran all baselines ourselves with the same setup. **Bold** marks the best
result.

### 1.1 Class-imbalanced learning (short-term forgetting)

ResNet-18 trained from scratch for 50 epochs. On CIFAR-10, classes 4 to 8 keep
10% of their training images (ten seeds; paper Fig. 2).

<p align="center">
  <img src="assets/imbalanced_cifar10.png" width="100%" alt="Class-imbalanced CIFAR-10">
</p>

On CIFAR-100, classes 50 to 99 keep 10% of their images (five seeds; paper
Table 3):

| Optimizer | Overall acc. ↑ | Rare acc. ↑ | Rare forgetting ↓ |
|---|---:|---:|---:|
| Muon | 34.94 ± 0.44 | 13.81 ± 0.48 | 2.57 ± 0.85 |
| Adam | 39.18 ± 0.43 | 19.44 ± 1.34 | 2.43 ± 0.77 |
| **FOGO** | **40.60 ± 0.36** | **20.03 ± 0.21** | **2.32 ± 0.69** |

Short-term forgetting behind these results (paper Fig. 1, CIFAR-10): (a) the
gradients of frequent and rare classes conflict throughout training, (b) the
update first follows the frequent classes, and (c) meanwhile each step raises the
rare-class loss on a held-out probe by up to 0.10.

<p align="center">
  <img src="assets/short_term_forgetting.png" width="100%" alt="Short-term forgetting diagnostics">
</p>

### 1.2 Domain-incremental learning on PACS

An ImageNet-pretrained ResNet-18 learns the four PACS domains in sequence (seven
classes; three domain orders × two seeds; paper Table 1).

| Regime | Method | Memory | Mem. (MB) ↓ | AP ↑ | AF ↓ |
|---|---|---|---:|---:|---:|
| Replay-free | Adam | none | < 0.1 | 83.34 ± 1.65 | 15.45 ± 3.85 |
| Replay-free | Muon | none | < 0.1 | 87.81 ± 1.70 | 9.44 ± 3.07 |
| Replay-free | CBP | none | < 0.1 | 82.78 ± 1.96 | 15.94 ± 4.18 |
| Replay-free | FIRE | none | < 0.1 | 75.94 ± 2.34 | 20.98 ± 5.54 |
| Replay-free | **FOGO** | centroids | 0.55 | **87.89 ± 2.94** | **6.77 ± 2.31** |
| ER | Adam | buffer | 57.4 | 87.50 ± 1.06 | 9.81 ± 1.62 |
| ER | Muon | buffer | 57.4 | 89.20 ± 1.91 | 7.56 ± 0.90 |
| ER | CBP | buffer | 57.4 | 84.77 ± 4.05 | 13.01 ± 5.70 |
| ER | FIRE | buffer | 57.4 | 82.79 ± 2.31 | 13.36 ± 0.97 |
| ER | **FOGO** | buffer + centroids | 58.0 | **90.24 ± 3.13** | **4.21 ± 0.85** |

FOGO also combines with other continual-learning methods: AP 88.81 / AF 6.26
with EWC and AP 92.91 / AF 2.60 with DER++ (paper Table 4).

### 1.3 Task-incremental learning on CIFAR-100 (GPM protocol)

Official GPM protocol: a five-layer AlexNet trained from scratch on ten tasks of
ten classes, task identity given at test time, no replay. FOGO uses its
second-order memory without projection (`d = n`). Four seeds (paper Table 7).
We recommend this setting for testing FOGO in incremental learning: no replay or
other continual-learning method is involved, so the result reflects the
optimizer alone.

| Method | Memory (MB) ↓ | AP ↑ |
|---|---:|---:|
| GPM | 12.9 | 70.67 ± 0.46 |
| **FOGO** (second-order memory) | 11.7 + 1.8 (codebook) | **72.05 ± 1.33** |

FOGO is better on each of the four paired seeds (FOGO / GPM: 71.23 / 70.25,
70.62 / 70.56, 73.32 / 71.33, 73.02 / 70.54). The two methods trade stability
and plasticity differently: GPM forgets only 0.4 points on average but reaches
71.0% on a task right after learning it, while FOGO reaches 79.1% and forgets
7.9 points. These numbers come from the eight runs in
[`continual_learning/task_il_cifar100/reference_logs`](continual_learning/task_il_cifar100/reference_logs).

### 1.4 Continual fine-tuning of LLaVA-1.5-7B on VQA v2

LLaVA-1.5-7B with MoE-LoRA learns ten reasoning-type tasks of VQA v2 in sequence
(CL-MoE benchmark); only the optimizer changes between the LoRAMoE rows. Task
columns give the final accuracy per task; SF is the sum of forgetting (paper
Table 2).

| Method | Rec. | Loc. | Jud. | Com. | Cou. | Act. | Col. | Typ. | Sub. | Cau. | AP ↑ | SF ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CL-MoE | 55.74 | 41.74 | 80.39 | 76.77 | 49.47 | 75.41 | 73.56 | 63.17 | 61.03 | 30.41 | 60.77 | 17.70 |
| LoRAMoE + AdamW | 55.88 | 41.45 | 80.64 | 76.45 | 48.90 | 75.48 | 73.36 | 62.68 | 61.97 | 29.95 | 60.68 | 18.12 |
| LoRAMoE + Muon | 57.72 | 41.31 | 80.48 | 76.77 | 48.88 | 76.04 | 73.73 | 63.25 | 61.35 | 29.03 | 60.86 | 17.39 |
| **LoRAMoE + FOGO** | 57.72 | 41.60 | 82.95 | 79.95 | 52.91 | 77.83 | 75.56 | 63.91 | 62.72 | 29.85 | **62.50** | **7.14** |

### 1.5 GPT-2 pretraining

GPT-2 Small (125M) on OpenWebText for 100K steps, about 49.2B tokens (paper
Fig. 4). FOGO converges faster over the first 30K steps; after that, the three
optimizers reach a similar loss.

<p align="center">
  <img src="assets/gpt2_pretraining.png" width="100%" alt="GPT-2 pretraining">
</p>

---

## 2. Repository layout

```
FOGO/
├── imbalanced_learning/          # class-imbalanced CIFAR-10 / CIFAR-100 (paper Fig. 2, Table 3)
│   ├── train.py, task.py, config.py
│   ├── interventions/fogo.py     # FOGO for vision models
│   ├── scripts/run_imbalanced.sh
│   └── summarize.py
├── continual_learning/
│   ├── domain_il_pacs/           # Domain-IL on PACS (paper Tables 1 and 4)
│   │   ├── fogo_config.py        # FOGO profiles per domain order and CL method
│   │   └── scripts/run_pacs.sh
│   ├── class_il_cifar10/         # Class-IL on CIFAR-10 with DER++ (paper Fig. 3, Table 5)
│   │   └── scripts/run_class_il.sh
│   └── task_il_cifar100/         # Task-IL on CIFAR-100, GPM protocol (paper Table 7)
│       ├── interventions/gpm.py  # GPM baseline
│       ├── scripts/run_fogo.sh, scripts/run_gpm.sh
│       └── reference_logs/       # logs of the paper runs (FOGO and GPM, seeds 0-3)
├── continual_finetuning_llava/   # LLaVA-1.5-7B + MoE-LoRA on VQA v2 (paper Table 2), fork of CL-MoE
│   ├── CLMoE/peft/tuners/fogo_optimizer.py   # FOGO for LLaVA (FOGOForHF)
│   └── scripts/LoraMoE/{Train,Eval}/
├── gpt2_pretraining/             # GPT-2 Small on OpenWebText (paper Fig. 4), nanoGPT-based
│   ├── models/optimizers/fogo.py # FOGO for GPT-2
│   ├── config/small_{adamw,muon,fogo,fogo_1gpu}.py
│   └── run.sh
├── assets/                       # figures used in this README, social_preview.png for the repo
├── docs/                         # project page (GitHub Pages)
├── requirements.txt              # vision + GPT-2 environment
└── LICENSE
```

The four vision folders share one training harness (`train.py`, `task.py`,
`models/`, `interventions/`). Each folder is self-contained and is run from its
own directory. Besides FOGO, every vision folder includes Adam, Muon, CBP, FIRE,
EWC, ER and DER++. UPGD is also in the Class-IL and Task-IL folders, and
`task_il_cifar100` adds GPM, with OGD, RP-OGD and FOGO-Min as extra options.

---

## 3. Installation

Vision experiments and GPT-2 (Python 3.10):

```bash
git clone https://github.com/cruiseresearchgroup/FOGO.git
cd FOGO
conda create -n fogo python=3.10 -y
conda activate fogo
pip install -r requirements.txt
```

The LLaVA experiments use a separate environment (PyTorch 2.0, transformers 4.31,
DeepSpeed, flash-attention):

```bash
cd continual_finetuning_llava
conda env create -f env.yaml          # or: conda create -n fogo-llava python=3.10
conda activate fogo-llava
pip install -e . && pip install -e ".[train]"
pip install flash-attn --no-build-isolation
```

Weights & Biases logging is optional. The vision scripts run without it unless
`WANDB=1` is set. When calling `train.py` directly, pass `--disable-wandb` in
`class_il_cifar10` and `task_il_cifar100`, and `--disable-wandb true` in
`imbalanced_learning` and `domain_il_pacs`. In GPT-2 it is off by default
(`wandb_log = False`). In the LLaVA scripts, replace `--report_to wandb` with
`--report_to none`.

---

## 4. Data

* **CIFAR-10 / CIFAR-100** are downloaded by torchvision into `./data` of the
  experiment folder on first use.
* **PACS** ([Li et al., 2017](https://arxiv.org/abs/1710.03077)) is not in
  torchvision. Download it, for example from
  [Hugging Face](https://huggingface.co/datasets/flwrlabs/pacs), and arrange it
  as `PACS/<domain>/<class>/*.jpg` with domains `photo`, `art_painting`,
  `cartoon` and `sketch`. Pass the folder with `PACS_ROOT` (default
  `./data/PACS`). The code makes a stratified 80/20 train/test split per domain.
* **VQA v2 (CL-MoE split).** COCO 2014 images
  ([train2014](http://images.cocodataset.org/zips/train2014.zip),
  [val2014](http://images.cocodataset.org/zips/val2014.zip)) and the CL4VQA
  instruction files from [CL-MoE](https://github.com/ECNU-ICALK/CL-MoE). Set the
  `/path/to/...` entries in the scripts of
  `continual_finetuning_llava/scripts/LoraMoE/`.
* **OpenWebText.** `cd gpt2_pretraining && python data/openwebtext/prepare.py`
  writes `data/openwebtext-bin/{train,val}.bin` (about 17 GB).

---

## 5. Running the experiments

The vision scripts (Sections 5.1 to 5.4) accept `DEVICE`, `SEEDS` and
`EXTRA_ARGS` (extra flags passed to `train.py`) as environment variables, and
print a mean ± std table at the end. `summarize.py` can also be called on any
set of logs.

The scripts and each `config.py` use the hyperparameters reported in Appendix E
of the paper (for PACS, see the note in Section 5.2). Small differences from the
reported numbers can occur across GPUs and library versions. To apply FOGO to a
new model or dataset, start from the configuration of the closest experiment.
The long-term protection strength `gamma_lt` and its angular tolerance
`epsilon_lt` have the largest effect, so they are the first values to adjust.

### 5.1 Class-imbalanced learning

```bash
cd imbalanced_learning
bash scripts/run_imbalanced.sh                    # CIFAR-10: Adam, Muon, FOGO, ten seeds
TASK=CIFAR100 bash scripts/run_imbalanced.sh      # CIFAR-100: five seeds
```

ResNet-18, 50 epochs, batch 128, lr 1e-3 (Muon 1e-2). Rare classes keep 10% of
their images (`--split-strategy class_rare --rare-ratio 0.1`; classes 4-8 on
CIFAR-10, 50-99 on CIFAR-100). FOGO uses the same hyperparameters on both
datasets (App. E.1), set in `FOGO_CONFIG` of `config.py`. Any of them can be
changed from the command line, for example for the ablations of paper Fig. 2:

```bash
OPTIMIZERS=fogo EXTRA_ARGS="--fogo-xi 0" bash scripts/run_imbalanced.sh            # w/o fast-slow fusion
OPTIMIZERS=fogo EXTRA_ARGS="--fogo-xi 0 --fogo-gamma-hi 0 --fogo-gamma-st-min 0 --fogo-gamma-st-max 0" \
  bash scripts/run_imbalanced.sh                                                     # w/o fusion and short-term filter
```

### 5.2 Domain-incremental learning on PACS

```bash
cd continual_learning/domain_il_pacs
PACS_ROOT=/path/to/PACS bash scripts/run_pacs.sh                                         # FOGO, replay-free
PACS_ROOT=/path/to/PACS METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh       # Table 1, replay-free
PACS_ROOT=/path/to/PACS CL=er    METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh   # Table 1, ER
PACS_ROOT=/path/to/PACS CL=ewc   METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh   # Table 4, EWC
PACS_ROOT=/path/to/PACS CL=derpp METHODS="adam muon cbp fire fogo" bash scripts/run_pacs.sh   # Table 4, DER++
```

ImageNet-pretrained ResNet-18 with frozen BN statistics, 15 epochs per domain,
lr 5e-5, batch 32, gradient clipping at 1.0, domain orders 0-2 × seeds 0-1.
EWC: lambda 5000, online, 1,024 Fisher samples. ER: buffer 100, replay batch 32,
alpha 1.0. DER++: buffer 100, replay batch 32, alpha 0.1, beta 0.5.

FOGO keeps its codebooks per network stage (the stem and each residual stage,
split further by projection dimension) and a smaller one for the classifier. Its hyperparameters come from one of six profiles in
`fogo_config.py`, chosen automatically from the domain order (sketch first or
not) and the continual-learning method (none, EWC or replay). The run prints the
selected profile. These profiles are the settings used for Tables 1 and 4;
App. E.2.1 of the paper gives a single recommended default.

### 5.3 Class-incremental learning on CIFAR-10

Here every optimizer is combined with the same DER++ replay, so the results show
the optimizer together with replay. To measure the effect of the optimizer alone,
we recommend the Task-IL setting of
[Section 5.4](#54-task-incremental-learning-on-cifar-100-gpm-protocol), which uses
no replay.

```bash
cd continual_learning/class_il_cifar10
bash scripts/run_class_il.sh                                       # full FOGO, seeds 1-5
OPTIMIZERS="fogo_min_lt" bash scripts/run_class_il.sh              # lighter version
OPTIMIZERS="adam muon upgd" bash scripts/run_class_il.sh           # baselines
TASK_ORDER=order1 bash scripts/run_class_il.sh                     # another class order
```

ResNet-18 from scratch, five tasks of two classes, 20 epochs per task, lr 2e-3,
batch 128, clipping at 2.0. DER++ is the base method (buffer 200, replay batch
16, alpha 0.25, beta 0.25, logit temperature 2) and only the optimizer changes.
`--task-order` selects the class order: `main` = `[[0,1],[2,3],[4,5],[6,7],[8,9]]`
(default, paper Fig. 3), `order1` = `[[0,1],[8,9],[3,5],[4,7],[2,6]]` and
`order2` = `[[3,7,9,0],[1,5],[4,8],[2],[6]]` (paper Table 5).

FOGO follows App. E.2.2: backbone `C = 96`, `d = 256`, `mu_s = 0.97`,
`mu_f = 0.20`, 4/4 Newton-Schulz steps, `xi = 0.20`, `beta_ema = 0.96`,
`eps_st = 0.25`, `gamma_hi = 0.01`, `gamma_st` in [0.15, 0.40], `eps_lt = 0.001`,
`gamma_lt = 1` with `lambda_max(Omega) <= 1`, and 21 frozen centroids per backbone
codebook and task (one codebook per stage and projection dimension); intermediate
head `C = 48`, `d = 96`, 20 frozen; classifier `C = 12`, `d = 16`, 8 frozen. The
values are in `config.py`.

Optimizers: `fogo` (full FOGO), `fogo_min_lt`, `fogo_min`, `adam`, `muon`,
`upgd`. `fogo_min_lt` keeps the orthogonalized momentum, one projected codebook
with constant conflict removal (`gamma_st = 0.4`) and long-term protection
(`gamma_lt = 1`). `fogo_min` is the same without long-term protection. They
correspond to the FOGO-Min+LT and FOGO-Min rows of paper Table 10.

### 5.4 Task-incremental learning on CIFAR-100 (GPM protocol)

```bash
cd continual_learning/task_il_cifar100
bash scripts/run_fogo.sh       # FOGO, seeds 0-3  (paper: 72.05 ± 1.33)
bash scripts/run_gpm.sh        # GPM,  seeds 0-3  (paper: 70.67 ± 0.46)
python summarize.py reference_logs/fogo_seed*.log    # AP and memory of the paper runs
```

Protocol (both methods): AlexNet-5 (conv 64/128/256, fc 2048/2048), up to 200
epochs per task, batch 64, no augmentation, task-specific heads, and BN affine
parameters frozen after the first task. The learning rate is halved after six
epochs without improvement of the validation loss (5% of the training data),
down to 1e-5. GPM uses its official settings (lr 1e-2, energy threshold
0.97 + 0.003 t). FOGO uses lr 1e-3, update scale 0.02 (head 0.01) and its
second-order memory: the covariance of the filtered rows with decay 0.9, at most
about n/10 new directions per layer and task (5, 60, 53, 106 and 214 for the
five layers), a lifetime cap of n/2 per layer, and exact projection onto the
orthogonal complement of `Q`.

These values are the defaults of `config.py` for `--model ALEXNET`, and
`scripts/run_fogo.sh` also passes them explicitly. They match the configuration
printed at the top of each reference log. The logs also list a few options that
were off in these runs and are no longer in the code, and since they were
written before the rename, they print `cope` where the code now prints `fogo`.

### 5.5 GPT-2 pretraining

```bash
cd gpt2_pretraining
python data/openwebtext/prepare.py      # once
bash run.sh                             # FOGO on 4 GPUs
OPT=muon bash run.sh                    # Muon
OPT=adamw bash run.sh                   # AdamW
NGPUS=1 bash run.sh                     # FOGO on one GPU, same tokens per step
```

GPT-2 Small with RoPE, no biases, dropout 0 and context 1024. Training runs for
100K steps with 480 sequences per step (60 per GPU × 2 accumulation steps × 4
GPUs), lr 6e-4 with 2K warmup steps then constant, and weight decay 0.1. Muon and
FOGO update the 2D weight matrices, and AdamW (betas 0.9, 0.95) the rest. FOGO
shares one codebook per weight shape (`c_attn`, `c_proj`, `mlp_fc`, `mlp_proj`)
with `C = 256`, `d = 512`, $\mu_s = 0.95$, $\mu_f = 0.15$, $\xi = 0.25$ and
$\gamma_{hi} = 0.001$ (App. E.4). Long-term protection is inactive, since there
is a single task. Checkpoints are written to `out/<optimizer>/`.

### 5.6 Continual fine-tuning of LLaVA-1.5-7B (VQA v2)

```bash
cd continual_finetuning_llava
bash scripts/LoraMoE/Train/Train.sh                  # FOGO, 10 tasks in sequence
OPTIMIZER=muon  bash scripts/LoraMoE/Train/Train.sh  # Muon
OPTIMIZER=adamw bash scripts/LoraMoE/Train/Train.sh  # AdamW
RUN_TAG=fogo bash scripts/LoraMoE/Eval/Eval_all.sh   # evaluate the final model on all tasks
```

First set the model, data and vision-tower paths (`/path/to/...`) in the task
scripts. The model is LLaVA-1.5-7B (Vicuna-7B v1.5) with a frozen CLIP
ViT-L/14@336 and MoE-LoRA (rank 16, alpha 16, 4 experts) on `gate_proj`,
`up_proj` and `down_proj`. Each task is trained for one epoch with lr 2e-4
(projector 2e-5; cosine, 3% warmup), 2 GPUs × batch 16 (effective 32), bf16 and sequence length
2048. Each task starts from the previous task's checkpoint and, for FOGO, from
its codebooks (`fogo_codebooks.pt`).

FOGO is applied to every LoRA-A and LoRA-B matrix, with 9 codebooks (shallow /
middle / deep layers × gate / up / down) of `C = 48`, `d = 128`, plus one for the
multimodal projector, which is also trained. At each task boundary it freezes 23
centroids over the nine LoRA codebooks (6 / 7 / 10 from shallow to deep) and 3
for the projector. The other settings are $\mu_s = 0.96$, $\mu_f = 0.16$,
$\xi = 0.25$, $\epsilon_{st} = 0.20$, $\gamma_{hi} = 0.01$,
$\epsilon_{lt} = 0.05$, $\gamma_{lt} = 1.0$, $\lambda_{prox} = 0.8$ and
$\sigma = 0.2$ (App. E.3, defaults of `FOGOForHF`).

To compute forgetting, you also need each task's accuracy right after it was
learned. Evaluate that task's checkpoint with its evaluation script and a stage
name, for example
`bash scripts/LoraMoE/Eval/1_eval_recognition.sh AfterTask1 ./checkpoints/CL4VQA/recognition-fogo/llava-1.5-7b-lora`.

### 5.7 Using FOGO in other code

The optimizer is implemented separately for each setting, because the grouping
of codebooks depends on the architecture:

| Setting | File | Entry point |
|---|---|---|
| CNNs / AlexNet (vision) | `*/interventions/fogo.py` | `get_fogo_optimizer(model, model_type, lr, ...)` |
| GPT-2 / transformers | `gpt2_pretraining/models/optimizers/fogo.py` | `FOGO(params_2d, lr, momentum, rank, world_size, weight_decay)` |
| LLaVA + LoRA (Hugging Face Trainer) | `continual_finetuning_llava/CLMoE/peft/tuners/fogo_optimizer.py` | `FOGOForHF(param_groups, lr, ...)` |

For standard training, create the optimizer with the entry point above and call
`step()` as usual; `FOGOForHF` also needs `register_param_tags(model)` once, to
assign each LoRA matrix to its codebook (see
`continual_finetuning_llava/llava/train/llava_trainer.py`). In
continual learning, also call the task-boundary hooks (`set_task` and
`begin_task_snapshot` at the start of a task, `freeze_current_codebooks` at the
end, in the vision code); `train.py` in each folder shows where. For a new
model, start from the configuration of the closest experiment above (see the
note at the start of Section 5).

---

## 6. Acknowledgements

The vision harness builds on the code of
[FIRE](https://arxiv.org/abs/2602.08040) (Han et al., ICLR 2026). The GPM
baseline follows the official [GPM](https://github.com/sahagobinda/GPM)
implementation. The LLaVA experiments are a fork of
[CL-MoE](https://github.com/ECNU-ICALK/CL-MoE) and
[LLaVA](https://github.com/haotian-liu/LLaVA). The GPT-2 experiments build on
[nanoGPT](https://github.com/karpathy/nanoGPT) and the
[AdaMuon](https://arxiv.org/abs/2507.11005) code release (Apache 2.0, see
`gpt2_pretraining/LICENSE`). Muon follows
[Keller Jordan's implementation](https://github.com/KellerJordan/Muon).

This work was supported by the US Army International Technology Center Pacific
(ITC-IPAC) under Contract No. FA520923C0020 and by the ARC Training Centre for
Whole Life Design of Carbon Neutral Infrastructure (IC230100015). Computation was
provided by NCI Australia (NCRIS) and the Katana cluster of UNSW Sydney.

## License

Released under the Apache License 2.0 ([LICENSE](LICENSE)). Code adapted from
other projects keeps its original license.
