"""Convert the raw TopAneu MRA scans into an nnU-Net v2 dataset with 9 location-group labels.

Follows the decisions from aneuloc/preprocessing.ipynb:
  - MRA only (the 307 scans listed in splits.csv)
  - 52 locations -> 9 groups (location_groups.csv), label 0 = background, 1-9 = group
  - our 3 patient-level folds (splits.csv) -> splits_final.json

Images are symlinked (not copied); labels are written as new uint8 NIfTI files.
Resampling to 0.8 mm and z-score normalization are done by nnU-Net itself
(nnUNetv2_plan_experiment -overwrite_target_spacing 0.8 0.8 0.8).

Usage: python convert_to_nnunet.py <raw_data_dir> <aneuloc_repo_dir> <nnUNet_raw_dir> <nnUNet_preprocessed_dir>
"""
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

DATASET = "Dataset501_AneuLocMRA"

raw, repo, nn_raw, nn_pre = map(Path, sys.argv[1:5])
out = nn_raw / DATASET
(out / "imagesTr").mkdir(parents=True, exist_ok=True)
(out / "labelsTr").mkdir(parents=True, exist_ok=True)

# group names in the same order as the columns of splits.csv -> label ids 1..9
with open(repo / "splits.csv") as f:
    reader = csv.DictReader(f)
    groups = reader.fieldnames[reader.fieldnames.index("any_aneurysm") + 1:]
    cases = list(reader)
group_id = {g: i + 1 for i, g in enumerate(groups)}

lut = np.zeros(256, dtype=np.uint8)               # location id (0-52) -> group id (0-9)
with open(repo / "location_groups.csv") as f:
    for row in csv.DictReader(f):
        lut[int(row["location_id"])] = group_id[row["group"]]

for i, c in enumerate(cases, 1):
    cid = c["case_id"]
    img_link = out / "imagesTr" / f"{cid}_0000.nii.gz"
    if not img_link.exists():
        img_link.symlink_to((raw / "images" / f"{cid}_0000.nii.gz").resolve())

    lab_path = out / "labelsTr" / f"{cid}.nii.gz"
    if not lab_path.exists():
        m = nib.load(raw / "location_masks" / f"{cid}.nii.gz")
        loc = np.asanyarray(m.dataobj).astype(np.int64)
        grp = lut[loc]
        # sanity check: groups present in the mask == group labels in splits.csv
        present = {groups[g - 1] for g in np.unique(grp) if g > 0}
        expected = {g for g in groups if c[g] == "1"}
        assert present == expected, (cid, present, expected)
        hdr = m.header.copy()
        hdr.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(grp, m.affine, hdr), lab_path)
    if i % 50 == 0:
        print(f"{i}/{len(cases)}", flush=True)

json.dump({
    "channel_names": {"0": "MRA"},          # name without 'CT' -> nnU-Net uses per-scan z-score
    "labels": {"background": 0, **group_id},
    "numTraining": len(cases),
    "file_ending": ".nii.gz",
    "description": "AneuLoc: TopAneu 2026 MRA, 52 locations merged into 9 groups",
}, open(out / "dataset.json", "w"), indent=2)

# our 3 folds: fold k validates (= tests) on splits.csv fold k, trains on the other two
splits = [{"train": [c["case_id"] for c in cases if c["fold"] != str(k)],
           "val": [c["case_id"] for c in cases if c["fold"] == str(k)]} for k in range(3)]
(nn_pre / DATASET).mkdir(parents=True, exist_ok=True)
json.dump(splits, open(nn_pre / DATASET / "splits_final.json", "w"), indent=2)

print(f"done: {len(cases)} cases, labels {group_id}")
print("fold sizes (train/val):", [(len(s["train"]), len(s["val"])) for s in splits])
