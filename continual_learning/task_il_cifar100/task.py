"""
task.py — three benchmarks: normal | continual | class_incremental

Augmentation (train only):
  CIFAR-10 / CIFAR-100 (32×32):
    RandomCrop(32, padding=4) + RandomHorizontalFlip
  TinyImageNet (64×64):
    RandomCrop(64, padding=8) + RandomHorizontalFlip

Test transforms: ToTensor + Normalize only (no augmentation).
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

VALID_BENCHMARKS = ('normal', 'continual', 'class_incremental')

# ── transforms ────────────────────────────────────────────────────────────────

def get_train_transform(size: int, statistics):
    mean, std = statistics
    if size <= 32:
        pad = 4
    else:
        pad = 8
    return transforms.Compose([
        transforms.RandomCrop(size, padding=pad),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

def get_test_transform(size: int, statistics):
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


# ── base Task ─────────────────────────────────────────────────────────────────

class Task(ABC):

    def __init__(
        self,
        benchmark:     str,
        n_chunks:      int,
        seed:          int = 0,
        task_schedule: list = None,
        pc_valid:      float = 0.0,
    ):
        assert benchmark in VALID_BENCHMARKS, \
            f"Unknown benchmark '{benchmark}'. Choose one of {VALID_BENCHMARKS}."

        self.benchmark     = benchmark
        self.n_chunks      = n_chunks
        self.level         = 0
        self.seed          = seed
        self.task_schedule = task_schedule

        train_dataset, test_dataset = self._get_dataset()
        self._test_dataset        = test_dataset

        self._train_datasets      = []
        self._task_test_datasets  = []
        self._test_datasets       = []

        np.random.seed(seed)

        if benchmark == 'normal':
            self._build_normal(train_dataset, test_dataset)
        elif benchmark == 'continual':
            self._build_continual(train_dataset, test_dataset)
        else:
            self._build_class_incremental(train_dataset, test_dataset)

        self._attach_chunk_ids()

        if benchmark == 'class_incremental' and pc_valid and pc_valid > 0:
            self._split_valid(pc_valid)
            self._attach_chunk_ids()

    # ── dataset construction ──────────────────────────────────────────────────

    def _build_normal(self, train_dataset, test_dataset):
        assert self.n_chunks == 1
        full_idx = np.arange(len(train_dataset))
        subset   = Subset(train_dataset, full_idx)
        self._train_datasets       = [subset]
        self._task_test_datasets   = [test_dataset]
        self._test_datasets        = [test_dataset]

    def _build_continual(self, train_dataset, test_dataset):
        n      = len(train_dataset)
        idx    = np.random.permutation(n)
        splits = np.array_split(idx, self.n_chunks)

        for chunk_idx in splits:
            self._train_datasets.append(Subset(train_dataset, chunk_idx))
            self._task_test_datasets.append(test_dataset)
            self._test_datasets.append(test_dataset)

    def _split_valid(self, frac: float = 0.05):
        """Hold out `frac` of each task's training set for validation, as the official
        GPM code does (pc_valid=0.05). Called once, after the task datasets are built."""
        self._valid_datasets = []
        rng = np.random.RandomState(self.seed)
        for i, ds in enumerate(self._train_datasets):
            n = len(ds)
            perm = rng.permutation(n)
            n_val = max(1, int(round(frac * n)))
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
            base = ds.dataset
            abs_idx = np.asarray(ds.indices)
            self._valid_datasets.append(Subset(base, abs_idx[val_idx]))
            self._train_datasets[i] = Subset(base, abs_idx[tr_idx])

    @torch.no_grad()
    def valid_loss(self, model: nn.Module, device, criterion) -> float:
        """Mean loss on the current task's validation split (task-masked if a schedule
        exists, matching the multi-head protocol)."""
        if not hasattr(self, '_valid_datasets'):
            return float('inf')
        model.eval()
        loader = DataLoader(IndexedDataset(self._valid_datasets[self.level]),
                            batch_size=256, shuffle=False)
        sched = getattr(self, '_task_schedule', None)
        cls = (torch.tensor(sorted(sched[self.level]), device=device)
               if sched is not None else None)
        total, n = 0.0, 0
        for images, labels, _, _ in loader:
            images, labels = images.to(device), labels.to(device)
            out = model(images)
            if cls is not None:
                out = out[:, cls]
                labels = (labels.unsqueeze(1) == cls.unsqueeze(0)).float().argmax(1)
            total += criterion(out, labels).item() * labels.size(0)
            n += labels.size(0)
        model.train()
        return total / max(n, 1)

    def _build_class_incremental(self, train_dataset, test_dataset):
        targets_train   = np.array(train_dataset.targets)
        targets_test    = np.array(test_dataset.targets)
        n_total_classes = len(train_dataset.classes)

        if self.task_schedule is not None:
            schedule = self.task_schedule
            assert len(schedule) == self.n_chunks
        else:
            classes = np.random.permutation(n_total_classes)
            n_class = n_total_classes // self.n_chunks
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
        if self.benchmark == 'normal':
            self._train_datasets[0].chunk_indices = np.zeros(
                len(self._train_datasets[0].indices), dtype=int)
            return
        for chunk_id, ds in enumerate(self._train_datasets):
            ds.chunk_indices = np.full(len(ds.indices), chunk_id, dtype=int)

    # ── public API ────────────────────────────────────────────────────────────

    def set_level(self, level: int, batch_size: int = 64) -> DataLoader:
        assert 0 <= level < self.n_chunks
        self.level = level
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
    def test_task_il(self, model: nn.Module, device) -> float:
        """Task-IL evaluation: argmax restricted to this task's own classes
        (multi-head protocol of GPM/OGD papers, emulated by logit masking)."""
        if getattr(self, '_task_schedule', None) is None:
            return self.test_task(model, device)
        class_idx = torch.tensor(sorted(self._task_schedule[self.level]),
                                 device=device, dtype=torch.long)
        model.eval()
        loader = DataLoader(
            self._task_test_datasets[self.level],
            batch_size=256, shuffle=False)
        correct = total = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)[:, class_idx]          # mask to own-task logits
            preds  = class_idx[logits.argmax(dim=1)]      # map back to global labels
            correct += (preds == labels).sum().item()
            total   += labels.size(0)
        model.train()
        return correct / total if total > 0 else 0.0

    @abstractmethod
    def _get_dataset(self):
        pass

    @property
    @abstractmethod
    def shape(self):
        pass


# ── concrete tasks ─────────────────────────────────────────────────────────────

class CIFAR10(Task):
    N_CHUNKS = {'normal': 1, 'continual': 10, 'class_incremental': 5}
    # TASK_SCHEDULE = [[0,1], [8,9], [3,5], [4,7], [2,6]]

    TASK_SCHEDULE = [[3,7,9,0], [1,5], [4,8], [2], [6]]

    # TASK_SCHEDULE = [[0,1],[2,3],[4,5],[6,7],[8,9]]
    STATS = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))

    def __init__(self, benchmark: str, seed: int = 0, pc_valid: float = 0.0):
        schedule = self.TASK_SCHEDULE if benchmark == 'class_incremental' else None
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed,
                         task_schedule=schedule, pc_valid=pc_valid)

    def _get_dataset(self):
        train_tf = get_train_transform(32, self.STATS)
        test_tf  = get_test_transform(32, self.STATS)
        return (datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=train_tf),
                datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf))

    @property
    def shape(self):
        return [3, 32, 32]


class CIFAR100(Task):
    N_CHUNKS = {'normal': 1, 'continual': 10, 'class_incremental': 10}
    STATS = ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))

    def __init__(self, benchmark: str, seed: int = 0, pc_valid: float = 0.0):
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed, pc_valid=pc_valid)

    def _get_dataset(self):
        train_tf = get_train_transform(32, self.STATS)
        test_tf  = get_test_transform(32, self.STATS)
        return (datasets.CIFAR100(DATA_DIR, train=True,  download=True, transform=train_tf),
                datasets.CIFAR100(DATA_DIR, train=False, download=True, transform=test_tf))

    @property
    def shape(self):
        return [3, 32, 32]


class TinyImageNet(Task):
    N_CHUNKS = {'normal': 1, 'continual': 10, 'class_incremental': 10}
    STATS = ((0.4802, 0.4481, 0.3975), (0.2770, 0.2691, 0.2821))

    def __init__(self, benchmark: str, seed: int = 0, pc_valid: float = 0.0):
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed, pc_valid=pc_valid)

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

        train_tf = get_train_transform(64, self.STATS)
        test_tf  = get_test_transform(64, self.STATS)
        return (datasets.ImageFolder(train_dir, transform=train_tf),
                datasets.ImageFolder(val_dir,   transform=test_tf))

    def _organize_val(self, root, val_dir):
        ann_file = os.path.join(root, 'tiny-imagenet-200', 'val', 'val_annotations.txt')
        img_dir  = os.path.join(root, 'tiny-imagenet-200', 'val', 'images')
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