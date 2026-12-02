"""
task.py — three benchmarks:

  normal
    One chunk, full dataset, standard training.

  class_incremental
    Dataset split into T tasks by class label, no replay.

  toy_imbalanced
    Single task with a controlled class-imbalance profile.

    split_strategy:
      'random'     — 80/20 split within each class, ratio held per mini-batch
                     via ImbalancedBatchSampler
      'feature'    — same, but split by pixel variance instead of at random
      'class_rare' — a hand-picked set of rare classes is subsampled
      'long_tail'  — LDAM-DRW-style long-tailed profile (Cao et al. 2019):
                       exp : n_i = n_max * (1/IF)^(i/(C-1))
                       step: first half n_max, second half n_max/IF
                     Test set stays BALANCED. Works for CIFAR-10 / CIFAR-100 /
                     TinyImageNet. Classes are bucketed into Many / Medium /
                     Few by training shot count (OLTR convention: >100 / 20-100
                     / <20) and accuracy is reported per bucket.

    Evaluation surfaces:
      test_dominant(model, device)      — acc on the head group
      test_non_dominant(model, device)  — acc on the tail group
      test_groups(model, device)        — dict of many/medium/few/overall
                                          (long_tail only)
      test(model, device, full=True)    — acc on full TEST set
"""

import numpy as np
import os
import requests
from io import BytesIO
import zipfile
from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


DATA_DIR = "./data"


# ── transforms ────────────────────────────────────────────────────────────────

def get_transform(size: int, statistics):
    mean, std = statistics
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


# ── indexed wrapper ───────────────────────────────────────────────────────────

class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, base_dataset):
        self.base_dataset = base_dataset

    def __getitem__(self, idx):
        data, label = self.base_dataset[idx]
        original_idx = self.base_dataset.indices[idx] if hasattr(self.base_dataset, 'indices') else idx
        chunk_idx    = self.base_dataset.chunk_indices[idx] if hasattr(self.base_dataset, 'chunk_indices') else -1
        return data, label, original_idx, chunk_idx

    def __len__(self):
        return len(self.base_dataset)


# ── imbalanced batch sampler ─────────────────────────────────────────────────

class ImbalancedBatchSampler:
    """
    Each batch: floor(batch_size * dominant_ratio) from the dominant pool,
    the rest from the non-dominant pool.  Both pools are reshuffled every
    epoch.  The non-dominant pool cycles if it is exhausted before the
    dominant pool (which determines the number of batches per epoch).
    """

    def __init__(self, dominant_indices, non_dominant_indices,
                 batch_size, dominant_ratio=0.8):
        self.dom     = np.array(dominant_indices)
        self.non_dom = np.array(non_dominant_indices)
        self.bs      = batch_size
        self.n_dom   = int(batch_size * dominant_ratio)
        self.n_non   = batch_size - self.n_dom
        # one epoch ≈ one pass through the dominant pool
        self.n_batches = len(self.dom) // self.n_dom

    def __iter__(self):
        dom_perm     = np.random.permutation(self.dom)
        non_dom_perm = np.random.permutation(self.non_dom)
        n_non_total  = len(non_dom_perm)

        for i in range(self.n_batches):
            d = dom_perm[i * self.n_dom : (i + 1) * self.n_dom]

            # cycle through non-dominant pool
            start   = (i * self.n_non) % n_non_total
            nd_idxs = np.arange(start, start + self.n_non) % n_non_total
            nd      = non_dom_perm[nd_idxs]

            batch = np.concatenate([d, nd])
            np.random.shuffle(batch)
            yield batch.tolist()

    def __len__(self):
        return self.n_batches


# ── base Task ─────────────────────────────────────────────────────────────────

class Task(ABC):

    def __init__(
        self,
        benchmark:      str,
        n_chunks:       int,
        seed:           int   = 0,
        task_schedule:  list  = None,
        dominant_ratio: float = 0.8,
        split_strategy:   str   = 'random',
        rare_classes:     list  = None,
        rare_ratio:       float = 0.1,
        imbalance_factor: int   = 100,
        imbalance_type:   str   = 'exp',
    ):
        assert benchmark in ('normal', 'class_incremental', 'toy_imbalanced'), \
            f"Unknown benchmark '{benchmark}'. Choose 'normal', 'class_incremental', or 'toy_imbalanced'."

        self.benchmark      = benchmark
        self.n_chunks       = n_chunks
        self.level          = 0
        self.seed           = seed
        self.task_schedule  = task_schedule
        self.dominant_ratio = dominant_ratio
        self.split_strategy = split_strategy
        self.rare_classes   = rare_classes if rare_classes is not None else [6, 8]
        self.rare_ratio     = rare_ratio

        assert imbalance_type in ('exp', 'step'), \
            f"imbalance_type must be 'exp' or 'step', got '{imbalance_type}'"
        assert imbalance_factor >= 1, "imbalance_factor must be >= 1"
        self.imbalance_factor = int(imbalance_factor)
        self.imbalance_type   = imbalance_type

        # long_tail bookkeeping (populated in _build_long_tail)
        self.class_counts   = None    # np.ndarray[C]  train samples kept per class
        self.group_of_class = None    # np.ndarray[C]  0=many 1=medium 2=few
        self._group_eval_datasets = {}   # 'many'/'medium'/'few' -> Subset of TEST

        train_dataset, test_dataset = self._get_dataset()
        self._test_dataset        = test_dataset

        self._train_datasets      = []
        self._task_test_datasets  = []
        self._test_datasets       = []

        # toy_imbalanced-only (populated in _build_toy_imbalanced)
        self._dominant_eval_dataset     = None
        self._non_dominant_eval_dataset = None
        self._dominant_indices          = []
        self._non_dominant_indices      = []

        np.random.seed(seed)

        if benchmark == 'normal':
            self._build_normal(train_dataset, test_dataset)
        elif benchmark == 'toy_imbalanced':
            self._build_toy_imbalanced(train_dataset, test_dataset)
        else:
            self._build_class_incremental(train_dataset, test_dataset)

        self._attach_chunk_ids()

    # ── dataset construction ──────────────────────────────────────────────────

    def _build_normal(self, train_dataset, test_dataset):
        assert self.n_chunks == 1
        full_idx = np.arange(len(train_dataset))
        subset   = Subset(train_dataset, full_idx)
        self._train_datasets       = [subset]
        self._task_test_datasets   = [test_dataset]
        self._test_datasets        = [test_dataset]

    def _build_toy_imbalanced(self, train_dataset, test_dataset):
        """
        Single task.  Split into dominant / non-dominant pools.

        split_strategy:
          'random'     — random 80/20 within each class (baseline)
          'feature'    — split by pixel variance within each class
          'class_rare' — pick rare_classes, keep only rare_ratio of their
                         data.  All other classes keep 100%.  Eval tracks
                         TEST accuracy on rare vs non-rare classes.
                         No fancy batch sampler — just natural imbalance.
        """
        assert self.n_chunks == 1
        targets   = np.array(train_dataset.targets)
        n_classes = len(set(targets.tolist()))

        if self.split_strategy == 'long_tail':
            self._build_long_tail(train_dataset, test_dataset, targets, n_classes)
            return

        dominant_idx     = []
        non_dominant_idx = []

        if self.split_strategy == 'random':
            for c in range(n_classes):
                class_idx = np.where(targets == c)[0]
                np.random.shuffle(class_idx)
                split = int(len(class_idx) * self.dominant_ratio)
                dominant_idx.extend(class_idx[:split].tolist())
                non_dominant_idx.extend(class_idx[split:].tolist())
            strategy_label = 'random'

        elif self.split_strategy == 'feature':
            features = self._compute_image_features(train_dataset)
            for c in range(n_classes):
                class_idx = np.where(targets == c)[0]
                class_feat = features[class_idx]
                sorted_order = np.argsort(class_feat)
                n_non = len(class_idx) - int(len(class_idx) * self.dominant_ratio)
                non_dominant_idx.extend(class_idx[sorted_order[:n_non]].tolist())
                dominant_idx.extend(class_idx[sorted_order[n_non:]].tolist())
            strategy_label = 'feature (pixel-variance)'

        elif self.split_strategy == 'class_rare':
            rare_set = set(self.rare_classes)
            for c in range(n_classes):
                class_idx = np.where(targets == c)[0]
                if c in rare_set:
                    np.random.shuffle(class_idx)
                    n_keep = max(1, int(len(class_idx) * self.rare_ratio))
                    non_dominant_idx.extend(class_idx[:n_keep].tolist())
                else:
                    dominant_idx.extend(class_idx.tolist())
            strategy_label = (f"class_rare  rare={list(rare_set)}  "
                              f"keep={self.rare_ratio:.0%}")

        else:
            raise ValueError(f"Unknown split_strategy '{self.split_strategy}'")

        self._dominant_indices     = dominant_idx
        self._non_dominant_indices = non_dominant_idx

        if self.split_strategy == 'class_rare':
            # training set = non-rare (full) + rare (subsampled)
            train_indices = dominant_idx + non_dominant_idx
            subset = Subset(train_dataset, train_indices)
            self._train_datasets = [subset]

            # eval on TEST set split by class (not training samples)
            test_targets = np.array(test_dataset.targets)
            rare_set = set(self.rare_classes)
            rare_test_idx     = np.where(np.isin(test_targets, list(rare_set)))[0]
            non_rare_test_idx = np.where(~np.isin(test_targets, list(rare_set)))[0]
            self._dominant_eval_dataset     = Subset(test_dataset, non_rare_test_idx)
            self._non_dominant_eval_dataset = Subset(test_dataset, rare_test_idx)
        else:
            # training set = all samples, sampled via ImbalancedBatchSampler
            all_idx = np.arange(len(train_dataset))
            subset  = Subset(train_dataset, all_idx)
            self._train_datasets = [subset]

            # eval on training subsets
            self._dominant_eval_dataset     = Subset(train_dataset, dominant_idx)
            self._non_dominant_eval_dataset = Subset(train_dataset, non_dominant_idx)

        self._task_test_datasets = [test_dataset]
        self._test_datasets      = [test_dataset]

        n_dom = len(dominant_idx)
        n_non = len(non_dominant_idx)
        print(f"[toy_imbalanced] strategy={strategy_label}  "
              f"dominant={n_dom}  non_dominant={n_non}  "
              f"ratio={n_dom/(n_dom+n_non):.2f}/{n_non/(n_dom+n_non):.2f}  "
              f"classes={n_classes}")

    # ── long-tailed construction ──────────────────────────────────────────────

    # OLTR shot-count buckets (Liu et al. 2019)
    MANY_SHOT_THR = 100      # count >  100      -> Many
    FEW_SHOT_THR  = 20       # count <   20      -> Few  (else Medium)

    def _lt_class_counts(self, targets, n_classes):
        """
        Per-class training sample counts under the long-tail profile.

        exp  : n_i = n_max * (1/IF)^(i / (C-1))       (Cao et al. 2019)
        step : first half n_max, second half n_max/IF

        n_max is the smallest per-class count in the ORIGINAL train split, so
        the profile never asks for more samples than exist (CIFAR is already
        balanced, so this is just 5000 / 500 / 500).
        """
        orig_counts = np.array([int((targets == c).sum()) for c in range(n_classes)])
        n_max = int(orig_counts.min())
        IF    = float(self.imbalance_factor)

        counts = np.zeros(n_classes, dtype=int)
        if self.imbalance_type == 'exp':
            for c in range(n_classes):
                frac = c / max(n_classes - 1, 1)
                counts[c] = int(n_max * (1.0 / IF) ** frac)
        else:  # step
            half = n_classes // 2
            counts[:half] = n_max
            counts[half:] = int(n_max / IF)

        counts = np.maximum(counts, 1)                 # never empty a class
        counts = np.minimum(counts, orig_counts)       # never oversample
        return counts

    def _build_long_tail(self, train_dataset, test_dataset, targets, n_classes):
        """
        Long-tailed TRAIN set, balanced TEST set.

        Class order is the label order 0..C-1 (deterministic across machines —
        do NOT rely on os.listdir order). Sampling within a class uses a
        dedicated RNG seeded from self.seed so runs are reproducible and
        independent of any other np.random consumption upstream.
        """
        counts = self._lt_class_counts(targets, n_classes)
        rng    = np.random.RandomState(self.seed)

        keep_idx = []
        per_class_idx = {}
        for c in range(n_classes):
            class_idx = np.where(targets == c)[0]
            class_idx = np.sort(class_idx)             # stable base order
            rng.shuffle(class_idx)
            sel = class_idx[:counts[c]]
            per_class_idx[c] = sel
            keep_idx.extend(sel.tolist())

        keep_idx = np.array(sorted(keep_idx))
        self._train_datasets = [Subset(train_dataset, keep_idx)]

        # ── shot-count buckets ────────────────────────────────────────────────
        group_of_class = np.full(n_classes, 1, dtype=int)          # default medium
        group_of_class[counts >  self.MANY_SHOT_THR] = 0           # many
        group_of_class[counts <  self.FEW_SHOT_THR]  = 2           # few
        self.class_counts   = counts
        self.group_of_class = group_of_class

        # ── balanced TEST set, split by bucket ────────────────────────────────
        test_targets = np.array(test_dataset.targets)
        self._group_eval_datasets = {}
        for gid, gname in enumerate(('many', 'medium', 'few')):
            cls = np.where(group_of_class == gid)[0]
            if len(cls) == 0:
                self._group_eval_datasets[gname] = None
                continue
            idx = np.where(np.isin(test_targets, cls))[0]
            self._group_eval_datasets[gname] = Subset(test_dataset, idx)

        # ── map onto the existing dominant / non-dominant surfaces ────────────
        # head  = Many bucket
        # tail  = Few if it exists, otherwise Medium (IF=10 produces no Few)
        head_name = 'many'
        tail_name = 'few' if self._group_eval_datasets['few'] is not None else 'medium'
        if self._group_eval_datasets[head_name] is None:
            head_name = 'medium'
        self._head_group_name = head_name
        self._tail_group_name = tail_name

        self._dominant_eval_dataset     = self._group_eval_datasets[head_name]
        self._non_dominant_eval_dataset = self._group_eval_datasets[tail_name]

        # TRAIN indices per group — used by train.py for per-batch tracking
        head_cls = np.where(group_of_class == ('many medium few'.split().index(head_name)))[0]
        tail_cls = np.where(group_of_class == ('many medium few'.split().index(tail_name)))[0]
        self._dominant_indices     = [i for c in head_cls for i in per_class_idx[c].tolist()]
        self._non_dominant_indices = [i for c in tail_cls for i in per_class_idx[c].tolist()]

        self._task_test_datasets = [test_dataset]
        self._test_datasets      = [test_dataset]

        n_many   = int((group_of_class == 0).sum())
        n_medium = int((group_of_class == 1).sum())
        n_few    = int((group_of_class == 2).sum())
        print(f"[long_tail] type={self.imbalance_type}  IF={self.imbalance_factor}  "
              f"classes={n_classes}  train={len(keep_idx)}  "
              f"n_max={counts.max()}  n_min={counts.min()}  "
              f"actual_IF={counts.max()/max(counts.min(),1):.1f}")
        print(f"[long_tail] buckets  many={n_many}  medium={n_medium}  few={n_few}  "
              f"| head='{head_name}'  tail='{tail_name}'")
        if n_few == 0:
            print("[long_tail] WARNING: no class falls under the <20-shot Few "
                  "bucket at this IF — tail metrics fall back to the Medium "
                  "bucket. Use IF>=50 on CIFAR-100 for a genuine Few group.")
        print(f"[long_tail] counts head→tail: {counts[:5].tolist()} … {counts[-5:].tolist()}")

    @staticmethod
    def _compute_image_features(train_dataset):
        """
        Per-image pixel variance — a proxy for texture complexity.
        High variance = detailed/textured, low variance = smooth/uniform.
        Works for CIFAR-10/100 (.data attr) and ImageFolder (DataLoader fallback).
        """
        # fast path: CIFAR-10 / CIFAR-100 keep raw numpy in .data
        if hasattr(train_dataset, 'data'):
            raw = train_dataset.data.astype(np.float32) / 255.0   # (N,H,W,C)
            return raw.reshape(len(raw), -1).var(axis=1)

        # slow path: ImageFolder — one pass through DataLoader
        print("[toy_imbalanced] computing image features (one-time) …")
        from torchvision import transforms as T
        saved_tf = train_dataset.transform
        train_dataset.transform = T.Compose([T.Resize(64), T.ToTensor()])
        loader = DataLoader(train_dataset, batch_size=256,
                            shuffle=False, num_workers=2)
        feats = []
        for imgs, _ in loader:
            feats.append(imgs.view(imgs.size(0), -1).var(dim=1).numpy())
        train_dataset.transform = saved_tf          # restore
        return np.concatenate(feats)

    def _build_class_incremental(self, train_dataset, test_dataset):
        targets_train   = np.array(train_dataset.targets)
        targets_test    = np.array(test_dataset.targets)
        n_total_classes = len(train_dataset.classes)

        if self.task_schedule is not None:
            assert len(self.task_schedule) == self.n_chunks
            schedule = self.task_schedule
        else:
            classes  = np.random.permutation(n_total_classes)
            n_class  = n_total_classes // self.n_chunks
            schedule = [classes[i*n_class:(i+1)*n_class].tolist()
                        for i in range(self.n_chunks)]

        self._task_schedule = schedule

        seen_classes = []
        for new_classes in schedule:
            seen_classes = seen_classes + list(new_classes)
            train_idx     = np.where(np.isin(targets_train, new_classes))[0]
            task_test_idx = np.where(np.isin(targets_test,  new_classes))[0]
            seen_test_idx = np.where(np.isin(targets_test,  seen_classes))[0]

            self._train_datasets.append(Subset(train_dataset, train_idx))
            self._task_test_datasets.append(Subset(test_dataset, task_test_idx))
            self._test_datasets.append(Subset(test_dataset, seen_test_idx))

    def _attach_chunk_ids(self):
        if self.benchmark in ('normal', 'toy_imbalanced'):
            self._train_datasets[0].chunk_indices = np.zeros(
                len(self._train_datasets[0].indices), dtype=int)
            return

        seen = np.array([], dtype=int)
        chunk_new = []
        for ds in self._train_datasets:
            new = np.setdiff1d(ds.indices, seen)
            chunk_new.append(new)
            seen = np.concatenate([seen, ds.indices])

        for ds in self._train_datasets:
            ci = np.zeros(len(ds.indices), dtype=int)
            for chunk_id, new_idx in enumerate(chunk_new):
                mask = np.isin(ds.indices, new_idx)
                ci[mask] = chunk_id
            ds.chunk_indices = ci

    # ── public API ────────────────────────────────────────────────────────────

    def set_level(self, level: int, batch_size: int = 64) -> DataLoader:
        assert 0 <= level < self.n_chunks, f"level must be in [0, {self.n_chunks})"
        self.level = level

        if self.benchmark == 'toy_imbalanced' and \
           self.split_strategy not in ('class_rare', 'long_tail'):
            sampler = ImbalancedBatchSampler(
                self._dominant_indices,
                self._non_dominant_indices,
                batch_size,
                self.dominant_ratio,
            )
            return DataLoader(
                IndexedDataset(self._train_datasets[level]),
                batch_sampler=sampler,
            )

        return DataLoader(IndexedDataset(self._train_datasets[level]),
                          batch_size=batch_size, shuffle=True)

    @torch.no_grad()
    def test(self, model: nn.Module, device, full: bool = False) -> float:
        model.eval()
        loader = (
            DataLoader(self._test_dataset, batch_size=256, shuffle=False)
            if full
            else DataLoader(self._test_datasets[self.level], batch_size=256, shuffle=False)
        )
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
        model.train()
        return correct / total if total > 0 else 0.0

    @torch.no_grad()
    def test_task(self, model: nn.Module, device) -> float:
        model.eval()
        loader = DataLoader(
            self._task_test_datasets[self.level],
            batch_size=256, shuffle=False
        )
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
        model.train()
        return correct / total if total > 0 else 0.0

    # ── toy_imbalanced evaluation ─────────────────────────────────────────────

    @torch.no_grad()
    def test_dominant(self, model: nn.Module, device) -> float:
        """Accuracy on dominant TRAINING samples (eval mode)."""
        assert self._dominant_eval_dataset is not None, \
            "test_dominant() requires toy_imbalanced benchmark"
        model.eval()
        loader = DataLoader(self._dominant_eval_dataset,
                            batch_size=256, shuffle=False)
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
        model.train()
        return correct / total if total > 0 else 0.0

    @torch.no_grad()
    def test_non_dominant(self, model: nn.Module, device) -> float:
        """Accuracy on non-dominant TRAINING samples (eval mode)."""
        assert self._non_dominant_eval_dataset is not None, \
            "test_non_dominant() requires toy_imbalanced benchmark"
        model.eval()
        loader = DataLoader(self._non_dominant_eval_dataset,
                            batch_size=256, shuffle=False)
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
        model.train()
        return correct / total if total > 0 else 0.0

    # ── long_tail evaluation ──────────────────────────────────────────────────

    @torch.no_grad()
    def _acc_on(self, model, device, dataset):
        if dataset is None:
            return -1.0
        model.eval()
        loader = DataLoader(dataset, batch_size=256, shuffle=False)
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
        model.train()
        return correct / total if total > 0 else 0.0

    @torch.no_grad()
    def test_groups(self, model: nn.Module, device) -> dict:
        """
        Many / Medium / Few accuracy on the BALANCED test set, plus overall.
        Empty buckets return -1.0. long_tail only.
        """
        assert self.group_of_class is not None, \
            "test_groups() requires split_strategy='long_tail'"
        out = {g: self._acc_on(model, device, self._group_eval_datasets[g])
               for g in ('many', 'medium', 'few')}
        out['overall'] = self.test(model, device, full=True)
        return out

    @torch.no_grad()
    def per_class_accuracy(self, model: nn.Module, device) -> np.ndarray:
        """Accuracy per class on the balanced test set — for tail-curve plots."""
        model.eval()
        loader = DataLoader(self._test_dataset, batch_size=256, shuffle=False)
        n_classes = len(self.class_counts) if self.class_counts is not None else None
        correct, total = None, None
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            if correct is None:
                n_classes = n_classes or int(labels.max().item()) + 1
                correct = np.zeros(n_classes)
                total   = np.zeros(n_classes)
            for c in labels.unique().tolist():
                m = labels == c
                correct[c] += (preds[m] == labels[m]).sum().item()
                total[c]   += m.sum().item()
        model.train()
        return np.divide(correct, np.maximum(total, 1))

    @abstractmethod
    def _get_dataset(self):
        pass

    @property
    @abstractmethod
    def shape(self):
        pass


# ── concrete tasks ─────────────────────────────────────────────────────────────

class CIFAR10(Task):
    N_CHUNKS = {'normal': 1, 'class_incremental': 5, 'toy_imbalanced': 1}
    TASK_SCHEDULE = [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [8, 9],
    ]

    def __init__(self, benchmark: str, seed: int = 0,
                 dominant_ratio: float = 0.8, split_strategy: str = 'random',
                 rare_classes: list = None, rare_ratio: float = 0.1,
                 imbalance_factor: int = 100, imbalance_type: str = 'exp'):
        schedule = self.TASK_SCHEDULE if benchmark == 'class_incremental' else None
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed,
                         task_schedule=schedule, dominant_ratio=dominant_ratio,
                         split_strategy=split_strategy,
                         rare_classes=rare_classes, rare_ratio=rare_ratio,
                         imbalance_factor=imbalance_factor,
                         imbalance_type=imbalance_type)

    def _get_dataset(self):
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        tf = get_transform(32, (mean, std))
        return (datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=tf),
                datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=tf))

    @property
    def shape(self):
        return [3, 32, 32]


class CIFAR100(Task):
    N_CHUNKS = {'normal': 1, 'class_incremental': 10, 'toy_imbalanced': 1}

    def __init__(self, benchmark: str, seed: int = 0, **kwargs):
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed, **kwargs)

    def _get_dataset(self):
        mean = (0.5071, 0.4865, 0.4409)
        std  = (0.2673, 0.2564, 0.2762)
        tf   = get_transform(32, (mean, std))
        return (datasets.CIFAR100(DATA_DIR, train=True,  download=True, transform=tf),
                datasets.CIFAR100(DATA_DIR, train=False, download=True, transform=tf))

    @property
    def shape(self):
        return [3, 32, 32]


class TinyImageNet(Task):
    N_CHUNKS = {'normal': 1, 'class_incremental': 10, 'toy_imbalanced': 1}

    def __init__(self, benchmark: str, seed: int = 0, **kwargs):
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed, **kwargs)

    def _get_dataset(self):
        root      = DATA_DIR
        train_dir = os.path.join(root, 'tiny-imagenet-200', 'train')
        val_dir   = os.path.join(root, 'tiny-imagenet-200', 'val')

        if not os.path.exists(train_dir) or not os.path.exists(val_dir):
            print("Downloading TinyImageNet …")
            r = requests.get("http://cs231n.stanford.edu/tiny-imagenet-200.zip")
            if r.status_code != 200:
                raise RuntimeError(f"Download failed ({r.status_code})")
            with zipfile.ZipFile(BytesIO(r.content)) as z:
                z.extractall(root)
            self._organize_val(root, val_dir)
            print("TinyImageNet ready.")

        mean, std = (0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821)
        tf = get_transform(64, (mean, std))
        return (datasets.ImageFolder(train_dir, transform=tf),
                datasets.ImageFolder(val_dir,   transform=tf))

    def _organize_val(self, root, val_dir):
        ann_file  = os.path.join(root, 'tiny-imagenet-200', 'val', 'val_annotations.txt')
        img_dir   = os.path.join(root, 'tiny-imagenet-200', 'val', 'images')
        with open(ann_file) as f:
            rows = [l.split('\t') for l in f]
        img_to_cls = {r[0]: r[1] for r in rows}
        counts = {}
        for img, cls in img_to_cls.items():
            cls_dir = os.path.join(val_dir, cls)
            os.makedirs(cls_dir, exist_ok=True)
            counts[cls] = counts.get(cls, 0) + 1
            os.rename(os.path.join(img_dir, img),
                      os.path.join(cls_dir, f"{cls}_{counts[cls]}.JPEG"))
        try:
            os.rmdir(img_dir)
        except OSError:
            pass

    @property
    def shape(self):
        return [3, 64, 64]


# ── registry ──────────────────────────────────────────────────────────────────

TASKS = {
    "CIFAR10":       CIFAR10,
    "CIFAR100":      CIFAR100,
    "TinyImageNet":  TinyImageNet,
}