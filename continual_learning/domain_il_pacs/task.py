"""
task.py — three benchmarks:

  normal
    One chunk, full dataset, standard training.
    No warm-up, no splits. Just train on everything once.
    n_chunks=1, access='full'

  class_incremental
    Dataset split into T tasks by class label, no replay.
    Each chunk sees ONLY the new classes — access='limited'.

    Test datasets (3 kinds):
      _task_test_datasets[j]  — ONLY task j's own classes (for task_acc_matrix, forgetting)
      _test_datasets[j]       — cumulative seen classes up to task j  (for acc_full per-epoch)
      _test_dataset           — entire test set, all classes          (for full=True)

    n_chunks per task:
      CIFAR-10  → 5 tasks  × 2 classes each
      CIFAR-100 → 10 tasks × 10 classes each
      TinyImageNet → 10 tasks × 20 classes each

  domain_incremental
    Dataset split into T tasks by DOMAIN, with the SAME label space across tasks.
    Each chunk sees ONLY one domain's data (all classes).
    Used for PACS (4 domains: photo, art_painting, cartoon, sketch) — 7 shared classes.

    Test datasets (3 kinds), parallel to class_incremental:
      _task_test_datasets[j]  — ONLY task j's domain (for per-task accuracy / forgetting)
      _test_datasets[j]       — cumulative seen domains up to task j (for acc_full per-epoch)
      _test_dataset           — entire test set, all domains          (for full=True)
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
from torch.utils.data import DataLoader, Subset, ConcatDataset


DATA_DIR = "./data"


# ── transforms ────────────────────────────────────────────────────────────────

def get_transform(size: int, statistics):
    mean, std = statistics
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_pacs_transforms():
    """
    Returns (train_tf, test_tf) for PACS using ImageNet normalization.
    Train: Resize -> RandomHorizontalFlip -> ToTensor -> Normalize
    Test:  Resize -> ToTensor -> Normalize
    """
    mean = (0.485, 0.456, 0.406)
    std  = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, test_tf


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
        domain_order:  list = None,
    ):
        assert benchmark in ('normal', 'class_incremental', 'domain_incremental'), \
            f"Unknown benchmark '{benchmark}'. Choose 'normal', 'class_incremental', or 'domain_incremental'."

        self.benchmark     = benchmark
        self.n_chunks      = n_chunks
        self.level         = 0
        self.seed          = seed
        self.task_schedule = task_schedule
        self.domain_order  = domain_order

        train_dataset, test_dataset = self._get_dataset()
        self._test_dataset        = test_dataset   # full test set, all classes/domains

        # Three parallel lists, all indexed by task id:
        self._train_datasets      = []
        self._task_test_datasets  = []
        self._test_datasets       = []

        np.random.seed(seed)

        if benchmark == 'normal':
            self._build_normal(train_dataset, test_dataset)
        elif benchmark == 'class_incremental':
            self._build_class_incremental(train_dataset, test_dataset)
        else:  # 'domain_incremental'
            self._build_domain_incremental(train_dataset, test_dataset)

        self._attach_chunk_ids()

    # ── dataset construction ──────────────────────────────────────────────────

    def _build_normal(self, train_dataset, test_dataset):
        assert self.n_chunks == 1
        full_idx = np.arange(len(train_dataset))
        subset   = Subset(train_dataset, full_idx)
        self._train_datasets       = [subset]
        self._task_test_datasets   = [test_dataset]
        self._test_datasets        = [test_dataset]

    def _build_class_incremental(self, train_dataset, test_dataset):
        """
        True class-IL: no replay.

        For each task j:
          _train_datasets[j]       → only new_classes (train)
          _task_test_datasets[j]   → only new_classes (test)
          _test_datasets[j]        → all seen classes so far (cumulative)
        """
        targets_train   = np.array(train_dataset.targets)
        targets_test    = np.array(test_dataset.targets)
        n_total_classes = len(train_dataset.classes)

        if self.task_schedule is not None:
            assert len(self.task_schedule) == self.n_chunks, \
                f"task_schedule has {len(self.task_schedule)} tasks, expected {self.n_chunks}"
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

    def _build_domain_incremental(self, train_dataset, test_dataset):
        """
        Domain-IL: same label space, different input distribution per task.

        Requires train_dataset and test_dataset to expose:
          .domain_targets : np.ndarray (N,) with domain id per sample
          .domain_names   : list[str], names indexed by domain id

        For each task j (one domain):
          _train_datasets[j]       → only domain j (all classes)
          _task_test_datasets[j]   → only domain j (for per-domain acc / forgetting)
          _test_datasets[j]        → all seen domains so far (cumulative, for acc_full)
        """
        assert hasattr(train_dataset, 'domain_targets') and hasattr(train_dataset, 'domain_names'), (
            "Domain-incremental tasks require train_dataset.domain_targets and "
            ".domain_names. Set these in _get_dataset()."
        )
        assert hasattr(test_dataset, 'domain_targets'), \
            "test_dataset must also expose .domain_targets"

        train_dt     = np.asarray(train_dataset.domain_targets)
        test_dt      = np.asarray(test_dataset.domain_targets)
        domain_names = list(train_dataset.domain_names)

        # domain_order can be:
        #   - None        : random permutation (uses np.random seeded by self.seed)
        #   - list[str]   : explicit names, e.g. ['photo', 'sketch', ...]
        #   - list[int]   : explicit ids
        if self.domain_order is None:
            order_ids = np.random.permutation(len(domain_names)).tolist()
        else:
            assert len(self.domain_order) == self.n_chunks, (
                f"domain_order has {len(self.domain_order)} entries, expected {self.n_chunks}"
            )
            if isinstance(self.domain_order[0], str):
                missing = [d for d in self.domain_order if d not in domain_names]
                assert not missing, f"Unknown domain names {missing}; available: {domain_names}"
                order_ids = [domain_names.index(d) for d in self.domain_order]
            else:
                order_ids = [int(i) for i in self.domain_order]

        self._domain_order  = [domain_names[i] for i in order_ids]
        self._task_schedule = self._domain_order  # alias for logging compatibility

        seen_domains = []
        for did in order_ids:
            seen_domains.append(did)

            train_idx     = np.where(train_dt == did)[0]
            task_test_idx = np.where(test_dt  == did)[0]
            seen_test_idx = np.where(np.isin(test_dt, seen_domains))[0]

            self._train_datasets.append(Subset(train_dataset, train_idx))
            self._task_test_datasets.append(Subset(test_dataset, task_test_idx))
            self._test_datasets.append(Subset(test_dataset, seen_test_idx))

    def _attach_chunk_ids(self):
        if self.benchmark == 'normal':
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
        return DataLoader(IndexedDataset(self._train_datasets[level]),
                          batch_size=batch_size, shuffle=True)

    @torch.no_grad()
    def test(self, model: nn.Module, device, full: bool = False) -> float:
        """
        full=True  → entire test set (all classes/domains).
        full=False → cumulative seen classes/domains up to self.level.
        """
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
        """
        Accuracy on self.level's OWN task only:
          - class_incremental  → that task's own classes
          - domain_incremental → that task's own domain (all classes)
        """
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

    @abstractmethod
    def _get_dataset(self):
        pass

    @property
    @abstractmethod
    def shape(self):
        pass


# ── concrete tasks ─────────────────────────────────────────────────────────────

class CIFAR10(Task):
    """
    normal:            1 chunk, 10 classes, 50 000 train samples
    class_incremental: 5 tasks, fixed order matching CIFAR-10 label indices
                       Task 0: [0,1] airplane, automobile
                       Task 1: [2,3] bird, cat
                       Task 2: [4,5] deer, dog
                       Task 3: [6,7] frog, horse
                       Task 4: [8,9] ship, truck
    """
    N_CHUNKS = {'normal': 1, 'class_incremental': 5}
    TASK_SCHEDULE = [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [8, 9],
    ]

    def __init__(self, benchmark: str, seed: int = 0):
        schedule = self.TASK_SCHEDULE if benchmark == 'class_incremental' else None
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed,
                         task_schedule=schedule)

    def _get_dataset(self):
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        tf = get_transform(32, (mean, std))
        return (datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=tf),
                datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=tf))

    @property
    def shape(self):
        return [3, 32, 32]


class CIFAR100(Task):
    """
    normal:            1 chunk, 100 classes
    class_incremental: 10 chunks × 10 classes each
    """
    N_CHUNKS = {'normal': 1, 'class_incremental': 10}

    def __init__(self, benchmark: str, seed: int = 0):
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed)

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
    """
    normal:            1 chunk, 200 classes
    class_incremental: 10 chunks × 20 classes each
    """
    N_CHUNKS = {'normal': 1, 'class_incremental': 10}

    def __init__(self, benchmark: str, seed: int = 0):
        super().__init__(benchmark, self.N_CHUNKS[benchmark], seed)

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


class PACS(Task):
    """
    PACS — Domain-Incremental Learning benchmark.

    9,991 images, 7 shared object classes, 4 domains.
        Domains: photo, art_painting, cartoon, sketch
        Classes: dog, elephant, giraffe, guitar, horse, house, person

    normal:
        1 chunk, full dataset (all 4 domains together).

    domain_incremental:
        4 sequential tasks (one per domain), shared 7-class label space.
        Three predefined evaluation orders (selectable via order_idx ∈ {0,1,2}).
        Per-domain stratified 80/20 train/test split (deterministic given seed).

    Expected directory layout:
        ./data/PACS/
            photo/        {dog, elephant, giraffe, guitar, horse, house, person}/*.jpg
            art_painting/ ...
            cartoon/      ...
            sketch/       ...

    PACS is not in torchvision. If the directory above is missing, this class
    raises FileNotFoundError with download instructions.
    """
    DOMAINS = ['photo', 'art_painting', 'cartoon', 'sketch']
    CLASSES = ['dog', 'elephant', 'giraffe', 'guitar', 'horse', 'house', 'person']
    N_CHUNKS = {'normal': 1, 'domain_incremental': 4}

    # Three predefined domain orders (paper reports mean ± std over these).
    DOMAIN_ORDERS = [
        ['photo',        'art_painting', 'cartoon',      'sketch'],        # order 0
        ['art_painting', 'cartoon',      'sketch',       'photo'],         # order 1
        ['sketch',       'photo',        'cartoon',      'art_painting'],  # order 2
    ]

    TEST_FRACTION = 0.2  # per-(domain, class) holdout for test

    def __init__(self, benchmark: str = 'domain_incremental',
                 seed: int = 0, order_idx: int = 0,
                 root: str = None):
        assert benchmark in self.N_CHUNKS, \
            f"PACS supports {list(self.N_CHUNKS)}, got '{benchmark}'"
        assert 0 <= order_idx < len(self.DOMAIN_ORDERS), \
            f"order_idx must be in [0, {len(self.DOMAIN_ORDERS)})"

        self.order_idx = order_idx
        self._root     = root
        domain_order = (self.DOMAIN_ORDERS[order_idx]
                        if benchmark == 'domain_incremental' else None)

        super().__init__(
            benchmark    = benchmark,
            n_chunks     = self.N_CHUNKS[benchmark],
            seed         = seed,
            domain_order = domain_order,
        )

    def _get_dataset(self):
        root = self._root if self._root else os.path.join(DATA_DIR, 'PACS')
        if not os.path.isdir(root):
            raise FileNotFoundError(
                f"PACS not found at {root}. Expected layout:\n"
                f"  {root}/<domain>/<class>/*.jpg\n"
                f"with domains {self.DOMAINS} and classes {self.CLASSES}.\n"
                f"Pass an explicit path via the `root` arg (or --pacs-root on the CLI)."
            )

        train_tf, test_tf = get_pacs_transforms()

        per_domain_train_subsets = []
        per_domain_test_subsets  = []
        domain_targets_train = []
        domain_targets_test  = []
        targets_train_global = []
        targets_test_global  = []

        # Local RNG so we don't disturb global numpy seed used elsewhere.
        rng = np.random.RandomState(self.seed)

        for d_idx, d_name in enumerate(self.DOMAINS):
            d_dir = os.path.join(root, d_name)
            assert os.path.isdir(d_dir), f"Missing domain directory: {d_dir}"

            # Two ImageFolder views over the same files: one with train transforms
            # (for training subsets), one with test transforms (for test subsets).
            # ImageFolder sorts class names → both share the same class-to-index map.
            train_full = datasets.ImageFolder(d_dir, transform=train_tf)
            test_full  = datasets.ImageFolder(d_dir, transform=test_tf)

            assert train_full.classes == self.CLASSES, (
                f"Class order mismatch in domain '{d_name}': got "
                f"{train_full.classes}, expected {self.CLASSES}. "
                f"Make sure subdirectory names exactly match {self.CLASSES}."
            )

            # Stratified per-class 80/20 split (deterministic given seed).
            targets = np.array(train_full.targets)
            train_idx, test_idx = [], []
            for c in range(len(self.CLASSES)):
                c_idx = np.where(targets == c)[0]
                rng.shuffle(c_idx)
                n_test = max(1, int(round(len(c_idx) * self.TEST_FRACTION)))
                test_idx.extend(c_idx[:n_test].tolist())
                train_idx.extend(c_idx[n_test:].tolist())
            train_idx = np.array(train_idx, dtype=np.int64)
            test_idx  = np.array(test_idx,  dtype=np.int64)

            per_domain_train_subsets.append(Subset(train_full, train_idx))
            per_domain_test_subsets.append(Subset(test_full,   test_idx))

            domain_targets_train.extend([d_idx] * len(train_idx))
            domain_targets_test.extend ([d_idx] * len(test_idx))
            targets_train_global.extend(targets[train_idx].tolist())
            targets_test_global.extend (targets[test_idx].tolist())

        train_dataset = ConcatDataset(per_domain_train_subsets)
        test_dataset  = ConcatDataset(per_domain_test_subsets)

        # Attributes consumed by Task base:
        #   .domain_targets / .domain_names → required by _build_domain_incremental
        #   .targets / .classes             → kept for parity with ImageFolder API
        train_dataset.domain_targets = np.array(domain_targets_train, dtype=np.int64)
        test_dataset.domain_targets  = np.array(domain_targets_test,  dtype=np.int64)
        train_dataset.domain_names   = list(self.DOMAINS)
        test_dataset.domain_names    = list(self.DOMAINS)
        train_dataset.targets        = targets_train_global
        test_dataset.targets         = targets_test_global
        train_dataset.classes        = list(self.CLASSES)
        test_dataset.classes         = list(self.CLASSES)

        return train_dataset, test_dataset

    @property
    def shape(self):
        return [3, 224, 224]


# ── registry ──────────────────────────────────────────────────────────────────

TASKS = {
    "CIFAR10":       CIFAR10,
    "CIFAR100":      CIFAR100,
    "TinyImageNet":  TinyImageNet,
    "PACS":          PACS,
}