"""Tensor loader for prevalidated, fixed-shape local PPM video clips."""
import torch
from torch.utils.data import Dataset

from .data_contract import frame_paths, read_ppm


class ClipDataset(Dataset):
    def __init__(self, records, root, cfg):
        self.records, self.root, self.cfg = records, root, cfg

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        raw = b"".join(read_ppm(path, self.cfg.width, self.cfg.height)
                       for path in frame_paths(self.root, rec))
        video = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        video = video.reshape(self.cfg.frames, self.cfg.height, self.cfg.width, 3)
        video = video.permute(3, 0, 1, 2).contiguous().float().div(127.5).sub(1)
        return video, rec["prompt"], rec["brand"]
