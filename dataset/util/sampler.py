import torch
import math
from typing import Iterator, Optional, TypeVar
from torch.utils.data.dataset import Dataset
from torch.utils.data import DistributedSampler

_T_co = TypeVar("_T_co", covariant=True)


class RankSplitDistributedSampler(DistributedSampler):
    def __init__(
            self,
            dataset: Dataset,
            num_replicas: Optional[int] = None,
            rank: Optional[int] = None,
            shuffle: bool = True,
            seed: int = 0,
            drop_last: bool = False,
    ):
        super().__init__(
            dataset=dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last
        )

    def __iter__(self) -> Iterator[_T_co]:
        indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[
                           :padding_size
                           ]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[: self.total_size]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self.rank * self.num_samples: (self.rank + 1) * self.num_samples]
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch * self.num_replicas + self.rank)
            indices = torch.tensor(indices)[torch.randperm(len(indices), generator=g)].tolist()
        assert len(indices) == self.num_samples
        return iter(indices)
