import os
import random
import numpy as np
from typing import Any, Union, Mapping
from collections.abc import Sequence
from collections import OrderedDict
from decimal import Decimal
from itertools import accumulate
import torch.distributed as dist


def get_rank():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    else:
        return None


def as_list(obj: Any) -> Sequence:
    """Convert the argument to a list if it is not already."""

    if isinstance(obj, (list, tuple)):
        return obj
    else:
        return [obj]


def find_index(len_list, index):
    idx, offset = 0, index
    for i, ds_len in enumerate(len_list):
        if offset >= ds_len:
            offset -= ds_len
        else:
            idx = i
            break
    return idx, offset


def join_path(
        prefix_path: Union[str, os.PathLike],
        input: Any,
        ignore_key: Union[str, Sequence] = None,
) -> Any:  # noqa: D205,D400
    """
    Join any str objects or os.PathLike objects
    in input with prefix path recursively. When
    ignore_key is not None, stop joining for the
    objects whose key is included in ignore_key.

    Examples::

        >>> import pathlib
        >>> input = dict(
        ...    path1='user1',
        ...    path2=['user2','user3'],
        ...    path3=pathlib.Path('user4'),
        ...    path4={"group1":"user5"},
        ...    v=2)
        ... ignore_key = ["group1"]

        >>> join_path('/home',input,ignore_key)
        OrderedDict([('path1', '/home/user1'),
        ('path2', ['/home/user2', '/home/user3']),
        ('path3', '/home/user4'),
        ('path4', OrderedDict([('group1', 'user5')])),
        ('v', 2)])
    Args:
        prefix_path (str): prefix path.
        input (any): any format path to join.
        ignore_key (Sequence): ignored keys for path join.
    """
    if isinstance(input, (str, os.PathLike)):
        return os.path.join(prefix_path, input)
    elif isinstance(input, Sequence):
        return [join_path(prefix_path, one) for one in input]
    elif isinstance(input, Mapping):
        result = OrderedDict()
        for k, v in input.items():
            if ignore_key is not None and k in ignore_key:
                result[k] = v
            else:
                result[k] = join_path(prefix_path, v, ignore_key)
        return result
    else:
        return input


def decimal_div(a: Union[int, float], b: Union[int, float]):
    """Calculate a/b with decimal module to avoid loss of accuracy."""
    res = Decimal(str(a)) / Decimal(str(b))
    return float(res)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def decimal_minus(a: Union[int, float], b: Union[int, float]):
    """Calculate a-b with decimal module to avoid loss of accuracy."""
    res = Decimal(str(a)) - Decimal(str(b))
    return float(res)


def generate_sequence(sequence_length, min_diff, max_diff, total_length, max_retry):
    for _ in range(max_retry):
        diffs = [random.randint(min_diff, max_diff) for _ in range(sequence_length - 1)]
        total_increase = sum(diffs)
        max_start = total_length - total_increase - 1
        if max_start < 0:
            continue
        start_value = random.randint(0, max_start)
        sequence = list(accumulate([start_value] + diffs))
        return sequence
    return None
