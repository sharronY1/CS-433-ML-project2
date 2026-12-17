# coding: utf-8
# [t2t patch] Let the local x2t reader accept text-only rows (caption_i / caption_q / caption_a only).
# The official X2TInterleaveLocalIterableDataset requires image_bytes or video_bytes in every row;
# everything else (transform_row, _process_row, file reading) is reused unchanged.
from data.datasets_factory.dataset_x2t_interleave_local import X2TInterleaveLocalIterableDataset


class X2TTextLocalIterableDataset(X2TInterleaveLocalIterableDataset):
    def _validate_local_row(self, row):
        # Rows with an image or video: use the official check unchanged
        if "image_bytes" in row or "video_bytes" in row:
            return super()._validate_local_row(row)
        # Text-only rows: x2t_general only, and all three text fields must exist
        if self.dataset_type != "x2t_general":
            raise ValueError(f"{self.__class__.__name__} only supports dataset_type=x2t_general, got {self.dataset_type}")
        missing = [k for k in ("caption_i", "caption_q", "caption_a") if k not in row]
        if missing:
            raise ValueError(f"text-only x2t row is missing {missing}")
