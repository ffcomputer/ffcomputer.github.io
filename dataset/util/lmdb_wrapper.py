import cv2
import lmdb
import torch
import torchvision
from util.time_util import alarm_lmdb_open, alarm_lmdb_read
from util.time_util import AlarmTimerDecorator
from util.misc import as_list

T = 1024 ** 4
G = 1024 ** 3
M = 1024 ** 2
K = 1024

DEFAULT_MAPSIZE_DICT = {
    'sync_file': 10 * M,
    'ego_pose': 10 * M,
    'gt': 10 * M,
    'image': 1 * G,
    'ins': 100 * M,
    'navi': 100 * M,
    'pnp_label': 100 * M
}


class LmdbWrapper:
    def __init__(self, uri, file_type):
        self.uri = uri
        self.file_type = file_type
        self.mapsize_config = DEFAULT_MAPSIZE_DICT
        assert self.file_type in self.mapsize_config

        self.kwargs = {"readonly": True,
                       "lock": False,
                       "readahead": False,
                       "sync": False,
                       "meminit": False,
                       "map_size": self.mapsize_config[self.file_type]}
        self.env = self.open_lmdb()
        self.txn = self.env.begin()

    @AlarmTimerDecorator(10, alarm_lmdb_read, False)
    def read(self, idx):
        idx = "{}".format(idx).encode("ascii")
        return self.txn.get(idx), self.uri, idx

    @AlarmTimerDecorator(120, alarm_lmdb_open, False)
    def open_lmdb(self):
        return lmdb.open(self.uri, **self.kwargs), self.uri

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.txn = None

    def __len__(self):
        idx = "{}".format("__len__").encode("ascii")
        lmdb_len = self.txn.get(idx)
        if lmdb_len is None:
            lmdb_len = self.txn.stat()["entries"]
        else:
            lmdb_len = int(lmdb_len)
        return lmdb_len

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("env")
        state.pop("txn")
        return state

    def __setstate__(self, state):
        self.__dict__ = state.copy()
        self.__dict__["env"] = self.open_lmdb()
        self.__dict__["txn"] = self.env.begin()


class LmdbReadList:
    def __init__(self, uris, file_type):
        self.uris = as_list(uris)
        assert len(self.uris) > 0
        self.lmdb_wrapper_list = [LmdbWrapper(uri, file_type) for uri in self.uris]

    def __len__(self):
        return sum([len(lmdb_wrapper) for lmdb_wrapper in self.lmdb_wrapper_list])

    def read(self, idx):
        for lmdb_wrapper in self.lmdb_wrapper_list:
            res = lmdb_wrapper.read(idx)
            if res is not None:
                return res
        return None


class ImgLmdbDataset:
    def __init__(self, uris, file_type, rgb=True):
        self.uris = uris
        self.file_type = file_type
        self.rgb = rgb
        self.lmdb_dataset = LmdbReadList(self.uris, self.file_type)

    def __len__(self):
        return len(self.lmdb_dataset)

    def read(self, key):
        buffer_img = self.lmdb_dataset.read(key)
        encode_img = torch.frombuffer(buffer_img, dtype=torch.uint8)
        img = torchvision.io.decode_image(encode_img)
        img = img.permute(1, 2, 0).contiguous().numpy()
        if not self.rgb:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
