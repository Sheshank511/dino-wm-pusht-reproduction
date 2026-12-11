
import abc
import torch
import numpy as np

from torch.utils.data import Dataset, Subset
from typing import Optional, Sequence, List
from torch import default_generator, randperm
from einops import rearrange


def _accumulate(iterable, fn=lambda x, y: x + y):
    """Return running totals."""
    it = iter(iterable)

    try:
        total = next(it)
    except StopIteration:
        return

    yield total

    for element in it:
        total = fn(total, element)
        yield total


class TrajDataset(Dataset, abc.ABC):
    @abc.abstractmethod
    def get_seq_length(self, idx):
        """Returns the length of the idx-th trajectory."""
        raise NotImplementedError


class TrajSubset(TrajDataset, Subset):
    """Subset of a trajectory dataset at specified indices."""

    def __init__(self, dataset: TrajDataset, indices: Sequence[int]):
        Subset.__init__(self, dataset, indices)

    def get_seq_length(self, idx):
        return self.dataset.get_seq_length(self.indices[idx])

    def __getattr__(self, name):
        if hasattr(self.dataset, name):
            return getattr(self.dataset, name)

        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )


class TrajSlicerDataset(TrajDataset):
    def __init__(
        self,
        dataset: TrajDataset,
        num_frames: int,
        frameskip: int = 1,
        process_actions: str = "concat",
        stride: int = 10,
    ):
        self.dataset = dataset
        self.num_frames = num_frames
        self.frameskip = frameskip

        self.slices = []

        # Generate trajectory windows
        for i in range(len(self.dataset)):
            T = self.dataset.get_seq_length(i)

            if T < num_frames * frameskip:
                continue

            self.slices += [
                (i, start, start + num_frames * frameskip)
                for start in range(T - num_frames * frameskip + 1)
            ]

        original_count = len(self.slices)

        # Randomly shuffle windows
        self.slices = np.random.permutation(self.slices)

        # Keep one out of every 10 windows
        self.slices = self.slices[::stride]

        print(
            f"TrajSlicer: {original_count} -> "
            f"{len(self.slices)} windows (stride={stride})"
        )

        self.proprio_dim = self.dataset.proprio_dim

        if process_actions == "concat":
            self.action_dim = self.dataset.action_dim * self.frameskip
        else:
            self.action_dim = self.dataset.action_dim

        self.state_dim = self.dataset.state_dim

    def get_seq_length(self, idx: int) -> int:
        return self.num_frames

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        i, start, end = self.slices[idx]

        obs, act, state, _ = self.dataset[i]

        for k, v in obs.items():
            obs[k] = v[start:end:self.frameskip]

        state = state[start:end:self.frameskip]
        act = act[start:end]

        act = rearrange(
            act,
            "(n f) d -> n (f d)",
            n=self.num_frames
        )

        return tuple([obs, act, state])
