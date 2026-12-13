"""Build a manifest CSV (path,label,split) that the other scripts consume.

  folder : root/<class>/<video>            split by a stable hash of the file name
  ucf101 : root/<class>/<video>.avi        split from the official trainlist/testlist
  ssv2   : root/<id>.webm                  split from labels/train.json, validation.json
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
        h = int(hashlib.md5(p.name.encode()).hexdigest(), 16) % 100
        rows.append((str(p), p.parent.name, "test" if h < test_pct else "train"))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=["folder", "ucf101", "ssv2"], required=True)
    ap.add_argument("--root", required=True, help="directory holding the videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-pct", type=int, default=25, help="folder format only")
    ap.add_argument("--splits-dir", help="ucf101: directory with trainlist0N.txt / testlist0N.txt")
    ap.add_argument("--fold", type=int, default=1, help="ucf101 split number")
    ap.add_argument("--labels-dir", help="ssv2: directory with train.json / validation.json")
    a = ap.parse_args()
    if a.format == "folder":
        rows = from_folder(a.root, a.test_pct)
    elif a.format == "ucf101":
        rows = from_ucf101(a.root, a.splits_dir, a.fold)
    else:
        rows = from_ssv2(a.root, a.labels_dir)
    df = pd.DataFrame(rows, columns=["path", "label", "split"])
    missing = int((~df["path"].map(lambda p: Path(p).exists())).sum())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} videos, {df['label'].nunique()} classes, "
          f"{df['split'].value_counts().to_dict()}, {missing} files missing -> {a.out}")


if __name__ == "__main__":
    main()
