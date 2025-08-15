import numpy as np


def get_np_int():
    curr_version = np.__version__
    if curr_version >= str(1.20):
        return np.int_
    else:
        return np.int


def get_np_float():
    curr_version = np.__version__
    if curr_version >= str(1.20):
        return np.float_
    else:
        return np.float
