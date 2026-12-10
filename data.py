"""Datasets. Expected layout:  <root>/<dataset>/images/<name>.png  and  <root>/<dataset>/masks/<name>.png
The training and test image names are in splits/<dataset>/train.txt and splits/<dataset>/test.txt."""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

DATASETS = ('NUAA-SIRST', 'NUDT-SIRST', 'IRSTD-1K')
MEAN, STD = 101.06385040283203, 34.619606018066406     # statistics used by SCTransNet for the three datasets together
SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits')


def names(dataset, split):
    with open(os.path.join(SPLITS, dataset, f'{split}.txt')) as f:
        return [line.strip() for line in f if line.strip()]


def load(root, dataset, name):
    image = np.array(Image.open(os.path.join(root, dataset, 'images', name + '.png')).convert('I'), dtype=np.float32)
    mask = np.array(Image.open(os.path.join(root, dataset, 'masks', name + '.png')).convert('L'))
    return image, mask


def random_crop(image, mask, size, target_prob=0.5):
    """With probability target_prob, the crop is placed around a random target pixel."""
    h, w = image.shape
    if min(h, w) < size:
        pad = ((0, max(h, size) - h), (0, max(w, size) - w))
        image, mask = np.pad(image, pad), np.pad(mask, pad)
        h, w = image.shape
    if random.random() > target_prob or mask.max() == 0:
        top, left = random.randint(0, h - size), random.randint(0, w - size)
    else:
        ys, xs = np.where(mask > 0)
        i = random.randint(0, len(ys) - 1) if len(ys) > 1 else 0
        top = random.randint(max(0, ys[i] - size), min(ys[i], h - size))
        left = random.randint(max(0, xs[i] - size), min(xs[i], w - size))
    return image[top:top + size, left:left + size], mask[top:top + size, left:left + size]


class TrainSet(Dataset):
    """The training images of the given datasets together, with random crops, flips, and transposition."""

    def __init__(self, root, datasets=DATASETS, crop=256):
        self.root, self.crop = root, crop
        self.items = [(d, n) for d in datasets for n in names(d, 'train')]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image, mask = load(self.root, *self.items[i])
        image, mask = random_crop((image - MEAN) / STD, (mask > 0).astype(np.float32), self.crop)
        if random.random() < 0.5:
            image, mask = image[::-1], mask[::-1]
        if random.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if random.random() < 0.5:
            image, mask = image.T, mask.T
        to_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)[None])
        return to_tensor(image), to_tensor(mask)


class TestSet(Dataset):
    """Test images padded with zeros to a multiple of 32, with the annotation as a boolean array of the image size."""

    def __init__(self, root, dataset):
        self.root, self.dataset, self.names = root, dataset, names(dataset, 'test')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        image, mask = load(self.root, self.dataset, self.names[i])
        h, w = image.shape
        padded = np.pad((image - MEAN) / STD, ((0, -h % 32), (0, -w % 32)))
        return torch.from_numpy(padded.astype(np.float32))[None], mask[:h, :w] > 127, self.names[i]
