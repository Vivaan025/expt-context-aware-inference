"""Build a manifest CSV (path,label,split) that the other scripts consume.

  folder : root/<class>/<video>            split by a stable hash of the file name
  ucf101 : root/<class>/<video>.avi        split from the official trainlist/testlist
  ssv2   : root/<id>.webm                  split from labels/train.json, validation.json
  untrimmed : root/<video>, limited to the videos named in --segments (video,start,end,label)
  thumos14  : root/<video>.mp4 plus the temporal annotation files (<Class>_val.txt) under
              --labels-dir; also writes segments.csv next to the manifest

The last two split by a stable hash of the file name, since only one annotated set is used.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

VIDEO_EXT = {".mp4", ".avi", ".webm", ".mkv", ".mov"}


def from_folder(root, test_pct):
    rows = []
    for p in sorted(Path(root).glob("*/*")):
        if p.suffix.lower() not in VIDEO_EXT:
            continue
        rows.append((str(p), p.parent.name, stable_split(p.name, test_pct)))
    return rows


def from_ucf101(root, splits_dir, fold):
    rows = []
    for split in ("train", "test"):
        for line in (Path(splits_dir) / f"{split}list0{fold}.txt").read_text().split("\n"):
            line = line.strip()
            if not line:
                continue
            rel = line.split()[0]
            rows.append((str(Path(root) / rel), rel.split("/")[0], split))
    return rows


def from_ssv2(root, labels_dir):
    rows = []
    for fname, split in (("train.json", "train"), ("validation.json", "test")):
        for e in json.loads((Path(labels_dir) / fname).read_text()):
            label = e["template"].replace("[", "").replace("]", "")
            rows.append((str(Path(root) / f"{e['id']}.webm"), label, split))
    return rows


def stable_split(name, test_pct):
    return "test" if int(hashlib.md5(name.encode()).hexdigest(), 16) % 100 < test_pct else "train"


def from_untrimmed(root, segments_csv, test_pct):
    wanted = set(pd.read_csv(segments_csv)["video"].astype(str))
    return [(str(p), "untrimmed", stable_split(p.name, test_pct)) for p in sorted(Path(root).iterdir())
            if p.suffix.lower() in VIDEO_EXT and p.stem in wanted]


def thumos_segments(labels_dir):
    rows = []
    for f in sorted(Path(labels_dir).rglob("*_val.txt")) + sorted(Path(labels_dir).rglob("*_test.txt")):
        label = f.stem.rsplit("_", 1)[0]
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                rows.append((parts[0], float(parts[1]), float(parts[2]), label))
    return pd.DataFrame(rows, columns=["video", "start", "end", "label"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["folder", "ucf101", "ssv2", "untrimmed", "thumos14"], required=True)
    ap.add_argument("--segments", help="untrimmed: CSV with video,start,end,label")
    ap.add_argument("--root", required=True, help="directory holding the videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-pct", type=int, default=25, help="folder format only")
    ap.add_argument("--splits-dir", help="ucf101: directory with trainlist0N.txt / testlist0N.txt")
    ap.add_argument("--fold", type=int, default=1, help="ucf101 split number")
    ap.add_argument("--labels-dir", help="ssv2: directory with train.json / validation.json; "
                                         "thumos14: directory holding the <Class>_val.txt files")
    a = ap.parse_args()
    if a.format == "folder":
        rows = from_folder(a.root, a.test_pct)
    elif a.format == "ucf101":
        rows = from_ucf101(a.root, a.splits_dir, a.fold)
    elif a.format == "ssv2":
        rows = from_ssv2(a.root, a.labels_dir)
    else:
        seg_csv = a.segments
        if a.format == "thumos14":
            seg = thumos_segments(a.labels_dir)
            seg_csv = str(Path(a.out).parent / "segments.csv")
            Path(seg_csv).parent.mkdir(parents=True, exist_ok=True)
            seg.to_csv(seg_csv, index=False)
            print(f"{len(seg)} segments, {seg['label'].nunique()} labels, "
                  f"{seg['video'].nunique()} annotated videos -> {seg_csv}")
        rows = from_untrimmed(a.root, seg_csv, a.test_pct)
    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    missing = int((~df["path"].map(lambda p: Path(p).exists())).sum())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} videos, {df['label'].nunique()} classes, "
          f"{df['split'].value_counts().to_dict()}, {missing} files missing -> {a.out}")


if __name__ == "__main__":
    main()
