"""Clips for the pretraining, decoded on the GPU by NVIDIA DALI (NVDEC).

The data root holds one directory per dataset, written by prepare_clips.sh:

    <root>/<dataset>/index.csv      one line per video: file,split,fps,frames
    <root>/<dataset>/<file>.mp4     768 x 768, constant frame rate, short GOP

A batch is drawn uniformly over the datasets first and uniformly over the clips of a dataset second: every dataset
has its own reader, and each clip of a batch comes from a dataset chosen at random. A reader decodes `prefetch`
clips at a time ahead of the training step and hands them out one by one. A clip is
`frames` consecutive frames; the readers enumerate the non-overlapping windows of every video and shuffle them.
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch


def read_index(dataset_dir: Path, split: str) -> tuple[list[str], list[float]]:
    index = dataset_dir / "index.csv"
    if not index.is_file():
        raise FileNotFoundError(f"{index} is missing; run prepare_clips.sh")
    files, fps = [], []
    with index.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == split:
                path = dataset_dir / row["file"]
                if not path.is_file():
                    raise FileNotFoundError(f"{path}, listed in {index}, is missing")
                files.append(str(path))
                fps.append(float(row["fps"]))
    if not files:
        raise ValueError(f"{index} lists no video of split {split}")
    return files, fps


class DatasetReader:
    """Endless stream of single clips of one dataset: (frames, H, W, 3) uint8 on the GPU and the frame interval."""

    def __init__(self, dataset_dir: Path, split: str, frames: int, device_id: int, seed: int, shuffle: bool,
                 prefetch: int = 4):
        from nvidia.dali import fn, pipeline_def
        from nvidia.dali.plugin.pytorch import DALIGenericIterator, LastBatchPolicy

        files, fps = read_index(dataset_dir, split)
        self.name = dataset_dir.name
        self.intervals = torch.tensor([1.0 / f for f in fps])

        @pipeline_def(batch_size=prefetch, num_threads=2, device_id=device_id, seed=seed, prefetch_queue_depth=2)
        def pipeline():
            video, label = fn.readers.video(device="gpu", filenames=files, labels=list(range(len(files))),
                                            sequence_length=frames, step=frames, random_shuffle=shuffle,
                                            initial_fill=16, name="reader", seed=seed)
            return video, label

        pipe = pipeline()
        pipe.build()
        self.clips = pipe.epoch_size("reader")
        self.buffer: list[tuple[torch.Tensor, float]] = []
        self.iterator = DALIGenericIterator([pipe], ["video", "label"], reader_name="reader", auto_reset=True,
                                            last_batch_policy=LastBatchPolicy.DROP)

    def next(self) -> tuple[torch.Tensor, float]:
        if not self.buffer:
            try:
                batch = next(self.iterator)[0]
            except StopIteration:  # end of an epoch; auto_reset has rewound the reader
                batch = next(self.iterator)[0]
            video, labels = batch["video"].clone(), batch["label"].flatten().tolist()
            self.buffer = [(video[i], self.intervals[int(label)].item()) for i, label in enumerate(labels)]
        return self.buffer.pop()


class ClipStream:
    def __init__(self, root: Path, split: str, frames: int, device_id: int, seed: int, shuffle: bool = True,
                 names: list[str] | None = None):
        """`names` selects datasets of the root, in the given order; the seed of a reader follows its position, so a
        dataset appended at the end leaves the clips drawn from the earlier ones unchanged."""
        if names is None:
            directories = sorted(d for d in root.iterdir() if (d / "index.csv").is_file())
        else:
            directories = [root / name for name in names]
            missing = [str(d) for d in directories if not (d / "index.csv").is_file()]
            if missing:
                raise FileNotFoundError(f"no index.csv in {missing}")
        if not directories:
            raise FileNotFoundError(f"{root} holds no dataset directory with an index.csv")
        self.readers = [DatasetReader(d, split, frames, device_id, seed + i, shuffle) for i, d in enumerate(directories)]
        self.generator = torch.Generator().manual_seed(seed)

    def describe(self) -> str:
        return ", ".join(f"{r.name}: {r.clips} clips" for r in self.readers)

    def batch(self, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the clips, (size, frames, H, W, 3) uint8 on the GPU, and their frame intervals in seconds."""
        picks = torch.randint(len(self.readers), (size,), generator=self.generator).tolist()
        clips, intervals = zip(*(self.readers[p].next() for p in picks))
        return torch.stack(clips), torch.tensor(intervals, device=clips[0].device)
