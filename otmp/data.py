"""Official splits, domain-specific image views and pseudo-identity batches."""
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms as T


class Benchmark:
    def __init__(self, name, root, trial=1):
        self.name, self.root, self.trial = name, Path(root), trial
        self.person = name == "regdb"
        self.wild = name == "dnwild"
        self.size = (288, 144) if self.person else (256, 256)
        self.radius = {"dn348": 0.45, "dnwild": 0.50, "regdb": 0.30}[name]
        self.rho = 0.90 if self.person else 0.85
        self.directions = ("V2I", "I2V") if self.person else ("D2N", "N2D")

    def split(self, domain, split):
        """Training returns paths only. Only retrieval lists provide ground truth."""
        if self.person:
            modality = ("visible", "thermal")[domain]
            part = "train" if split == "train" else "test"
            index = self.root / "idx" / f"{part}_{modality}_{self.trial}.txt"
        else:
            modality = ("day", "night")[domain]
            if self.wild:
                part = "test" if split == "gallery" else split
                filename = f"{modality}_{part}.txt"
            else:
                part = "train" if split == "train" else "test"
                filename = f"{part}_list_{modality}.txt"
            index = self.root / "train_test_split" / filename

        paths, labels = [], []
        for line in index.read_text().splitlines():
            if not line.strip():
                continue
            fields = line.split()
            relative = fields[0].replace("\\", "/")
            paths.append(self.root / relative if self.person else self.root / modality / relative)
            if split != "train":
                labels.append(int(fields[1] if self.person else relative.split("/")[0]))
        if not paths:
            raise ValueError(f"Empty split: {index}")
        if split == "train":
            return sorted(paths, key=str)
        return paths, np.asarray(labels)

    def epoch_paths(self, train, seed, epoch):
        day, night = train
        if self.wild:
            rng = np.random.RandomState(seed + epoch)
            indices = rng.choice(len(day), len(day) // 2, replace=False)
            day = [day[i] for i in sorted(indices)]
        return day, night


def erase(image):
    if random.random() < 0.5:
        _, h, w = image.shape
        for _ in range(100):
            area = h * w * random.uniform(0.02, 0.4)
            aspect = random.uniform(0.3, 1 / 0.3)
            a, b = round((area * aspect)**0.5), round((area / aspect)**0.5)
            if a < h and b < w:
                y, x = random.randint(0, h - a), random.randint(0, w - b)
                image[:, y:y+a, x:x+b] = image.new_tensor([0.4914, 0.4822, 0.4465])[:, None, None]
                break
    return image


def exchange(image):
    return image[random.randint(0, 2)].expand_as(image)


def adaptive_gray(image):
    channel = random.randint(0, 3)
    if channel < 3:
        return image[channel].expand_as(image)
    if random.random() < 0.5:
        return (0.2989 * image[0] + 0.587 * image[1] + 0.114 * image[2]).expand_as(image)
    return image


NORMALIZE = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def training_views(data, domain, joint):
    vehicle_init = not joint and not data.person
    if vehicle_init:
        crop = [T.RandomResizedCrop(data.size, scale=(0.75, 1.0), interpolation=T.InterpolationMode.BICUBIC)]
    else:
        crop = [T.Resize(data.size, interpolation=T.InterpolationMode.BICUBIC), T.Pad(10), T.RandomCrop(data.size)]
    crop.append(T.RandomHorizontalFlip())
    finish = [T.ToTensor(), NORMALIZE, erase]
    base = T.Compose(crop + finish)
    if domain == 1:
        if data.person or vehicle_init:
            return [T.Compose(crop + finish + [adaptive_gray])]
        second = crop + [T.ColorJitter(0.3, 0.3, 0.1, 0.05)] + finish
    elif vehicle_init and not data.wild:
        second = crop + [T.ColorJitter(0.3, 0.3, 0.1, 0.03)] + finish
    else:
        second = crop + [T.ColorJitter(0.5, 0.5, 0.5, 0.5)] + finish + [exchange]
    return [base, T.Compose(second)]


class Images(Dataset):
    def __init__(self, paths, views, slots=None):
        self.paths, self.views, self.slots = paths, views, slots

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
        views = [transform(image) for transform in self.views]
        if self.slots is None:
            return views[0]
        return views, int(self.slots[index])


class IdentitySampler(Sampler):
    def __init__(self, labels, instances, seed):
        groups = defaultdict(list)
        for i, label in enumerate(labels):
            if label >= 0:
                groups[label].append(i)
        self.groups = list(groups.values())
        self.instances, self.seed = instances, seed

    def __len__(self):
        return len(self.groups) * self.instances

    def __iter__(self):
        rng = np.random.RandomState(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        picker = random.Random(self.seed)
        self.seed += 1
        for i in torch.randperm(len(self.groups), generator=gen).tolist():
            group = self.groups[i]
            first = picker.choice(group)
            yield first
            rest = [x for x in group if x != first] or group
            yield from rng.choice(rest, self.instances - 1, replace=len(rest) < self.instances)


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def batches(data, domain, joint, paths, slots, identities, seed, workers):
    """Sample by identity, but return original cluster slots for memory updates."""
    views = training_views(data, domain, joint)
    if not joint and not data.person:
        size = 64 if data.wild else 48
    else:
        size = 64 // len(views)
    instances = 8 if data.person and joint else 16
    sampler = IdentitySampler(identities, instances, seed)
    if len(sampler) < size:
        raise RuntimeError(f"Need at least {size // instances} pseudo-identities in domain {domain}")
    loader = DataLoader(Images(paths, views, slots), batch_size=size, sampler=sampler,
                        generator=torch.Generator().manual_seed(seed), worker_init_fn=seed_worker,
                        drop_last=True, num_workers=workers, pin_memory=True)
    while True:
        for tensors, ids in loader:
            yield torch.cat(tensors), ids.repeat(len(views))
