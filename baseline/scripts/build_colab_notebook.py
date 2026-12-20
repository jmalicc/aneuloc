"""Builds notebooks/nnunet_baseline_colab.ipynb (run: python build_colab_notebook.py <out.ipynb>)."""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text.strip("\n")})


md(r"""
# AneuLoc: nnU-Net baseline on Colab (one-stage, 9 location groups)

nnU-Net v2 `3d_fullres`, MRA only, 0.8 mm isotropic, 10 classes (background + 9 location groups),
our 3 patient-level folds from `splits.csv`, **50 epochs** per fold (~3.5 h on a T4).

*History:* a first run with nnU-Net defaults (100 epochs) collapsed in epoch 1 to predicting only background
(pseudo Dice 0 for all groups over 70 epochs, background logit 25-107 vs < 0 for every group). Cause: nnU-Net's Dice
uses a smoothing term (1e-5), so a group that is absent from a patch scores Dice ~1 once the network is extremely
sure it is absent. With 9 groups and ~1 present per patch, "predict nothing" already gives loss -0.94 vs -1.0 for a
perfect prediction, and the saturated softmax leaves almost no gradient. The fix here: Dice without smoothing
(absent groups contribute 0, only present groups count) and every patch of a positive scan centred on an aneurysm.

**Before the first run**
1. Upload `Dataset501_AneuLocMRA.zip` (4.8 GB, the already preprocessed data) either to Google Drive
   (`MyDrive/aneuloc/`, persists) or to the Colab session disk, e.g. `/content/sample_data/`
   (deleted when the session ends, so it has to be uploaded again in every new session). Set `ZIP_PATH` accordingly.
2. In Colab: *Runtime → Change runtime type → T4 GPU* (or better, if available).

**Every run:** set `FOLD` below (0, 1 or 2) and *Runtime → Run all*. One fold per session.

With `RESULTS_ON_DRIVE = True` (recommended, ~1 GB per fold) checkpoints are written to Drive every 5 epochs,
so if Colab disconnects just run all cells again with the same `FOLD` and training continues from the last checkpoint.
With `False` everything stays on the session disk: a disconnect means starting the fold again, and the results
must be downloaded at the end (last cell makes a zip).
When a fold is done, nnU-Net predicts its 102-103 held-out scans (`validation/`), which we later use for evaluation.
""")

code(r"""
FOLD = 0                                   # 0, 1 or 2: one fold per Colab session
ZIP_PATH = "/content/drive/MyDrive/aneuloc/Dataset501_AneuLocMRA.zip"   # zip on Google Drive
RESULTS_ON_DRIVE = True                    # True: checkpoints + predictions on Drive (resume works); False: session disk only
DRIVE_DIR = "/content/drive/MyDrive/aneuloc"
TRAINER = "nnUNetTrainer_noSmooth_fg100_50ep"  # Dice without smoothing, fg oversampling 100 %, 50 epochs (defined below)
PLANS = "nnUNetPlans_0.8mm"
DATASET_ID = 501
""")

md("## 1. Google Drive and GPU\nIf Drive is used (zip or results), Colab asks you to log in with your Google account and allow Drive access. Nothing else is needed.")

code(r"""
import os, subprocess
if RESULTS_ON_DRIVE or ZIP_PATH.startswith("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(DRIVE_DIR, exist_ok=True)
assert os.path.isfile(ZIP_PATH), f"zip not found: {ZIP_PATH} (upload it first)"
print(f"zip: {os.path.getsize(ZIP_PATH) / 1e9:.2f} GB (expected ~5.1 GB; smaller means the upload is incomplete)")
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
print("CPU cores:", os.cpu_count())
""")

md("## 2. Install nnU-Net\nSame versions as used for preprocessing (the preprocessed files are in nnU-Net 2.8.1 / blosc2 format).")

code(r"""
!pip install -q nnunetv2==2.8.1 blosc2==4.17.0
""")

md(r"""
## 3. Custom trainer
Differences from the nnU-Net default trainer, everything else (network, loss, augmentation, LR schedule) unchanged:
- Dice + CE loss with **Dice smoothing 0** (default 1e-5): nnU-Net's own `nnUNetTrainerDiceCELoss_noSmooth`
- `num_epochs = 50` (default 1000, too long for Colab)
- `oversample_foreground_percent = 1.0` (default 0.33): every patch of a positive scan is centred on an aneurysm
  (of a randomly chosen group present in the scan); negative scans still give random patches
- `save_every = 5` (default 50), so a Colab disconnect loses at most 5 epochs
""")

code(r'''
import nnunetv2, pathlib
trainer_file = pathlib.Path(nnunetv2.__file__).parent / f"training/nnUNetTrainer/{TRAINER}.py"
trainer_file.write_text("""
import torch
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainerDiceLoss import nnUNetTrainerDiceCELoss_noSmooth


class nnUNetTrainer_noSmooth_fg100_50ep(nnUNetTrainerDiceCELoss_noSmooth):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 50
        self.oversample_foreground_percent = 1.0
        self.save_every = 5
""")
print("written", trainer_file)
''')

md("## 4. Data to the local Colab disk\nTraining reads thousands of patches; reading them from Drive would be very slow, so the zip is copied and unpacked locally (a few minutes).")

code(r"""
import os, shutil, zipfile, time
os.environ["nnUNet_raw"] = "/content/nnUNet_raw"                  # not used, but nnU-Net wants it set
os.environ["nnUNet_preprocessed"] = "/content/nnUNet_preprocessed"
os.environ["nnUNet_results"] = f"{DRIVE_DIR}/nnUNet_results" if RESULTS_ON_DRIVE else "/content/nnUNet_results"
os.environ["nnUNet_n_proc_DA"] = str(os.cpu_count())               # data augmentation workers
os.environ["nnUNet_def_n_proc"] = "1"   # validation export workers (default 8 runs Colab out of RAM)
for k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
    os.makedirs(os.environ[k], exist_ok=True)

target = "/content/nnUNet_preprocessed/Dataset501_AneuLocMRA"
if not os.path.isdir(target):
    t = time.time()
    if ZIP_PATH.startswith("/content/drive"):              # reading from Drive is slow: copy first
        shutil.copy(ZIP_PATH, "/content/data.zip")
        zipfile.ZipFile("/content/data.zip").extractall("/content/nnUNet_preprocessed")
        os.remove("/content/data.zip")
    else:
        zipfile.ZipFile(ZIP_PATH).extractall("/content/nnUNet_preprocessed")
    print(f"unpacked in {time.time() - t:.0f} s")
print(len(os.listdir(f"{target}/{PLANS}_3d_fullres")), "files in", target)
""")

md(r"""
## 5. Train (or resume) the fold
- nothing there yet → train from scratch
- `checkpoint_latest.pth` → continue (`--c`)
- `checkpoint_final.pth` but no validation → only predict the held-out fold (`--val`)
- validation `summary.json` → fold is finished

Progress is printed per epoch (~210 s on a T4). Keep the browser tab open and the laptop awake (lid open);
free Colab disconnects idle sessions.

**Check around epoch 10:** `train_loss` should no longer sit at about -0.92 and the `Pseudo dice` list should
show values above 0 for at least the frequent groups (1st = ICA C1-C6, 5th = MCA bifurcation). If it is still all
zeros by epoch 15, stop the cell.
""")

code(r"""
fold_dir = (f"{os.environ['nnUNet_results']}/Dataset501_AneuLocMRA/"
            f"{TRAINER}__{PLANS}__3d_fullres/fold_{FOLD}")
done = os.path.isfile(f"{fold_dir}/validation/summary.json")
if done:
    flag = None
    print(f"fold {FOLD} is already finished")
elif os.path.isfile(f"{fold_dir}/checkpoint_final.pth"):
    flag = "--val"
elif os.path.isfile(f"{fold_dir}/checkpoint_latest.pth"):
    flag = "--c"
else:
    flag = ""
print("fold dir:", fold_dir, "| mode:", {None: "done", "": "new", "--c": "resume", "--val": "validation only"}[flag])
""")

code(r"""
if flag is not None:
    !nnUNetv2_train {DATASET_ID} 3d_fullres {FOLD} -p {PLANS} -tr {TRAINER} {flag}
""")

md("## 6. Result of the fold\nTraining curves, and nnU-Net's own voxel Dice per group on the held-out fold. "
   "Our task metrics (per-scan group presence: precision, recall, MCC, micro/macro, per center) are computed later "
   "with the evaluation script from the predictions in `validation/`.")

code(r"""
import json
from IPython.display import Image, display
if os.path.isfile(f"{fold_dir}/progress.png"):
    display(Image(f"{fold_dir}/progress.png"))
summary_file = f"{fold_dir}/validation/summary.json"
if os.path.isfile(summary_file):
    s = json.load(open(summary_file))
    names = {str(v): k for k, v in json.load(open(f"{target}/dataset.json"))["labels"].items()}
    for label, m in s["mean"].items():
        print(f"{names.get(label, label):<22} Dice {m['Dice']:.3f}")
    print("foreground mean Dice:", round(s["foreground_mean"]["Dice"], 3))
    print("\npredictions:", len([f for f in os.listdir(f"{fold_dir}/validation") if f.endswith(".nii.gz")]),
          "files in", f"{fold_dir}/validation")
""")

md("## 7. Download the results (only needed with `RESULTS_ON_DRIVE = False`)\n"
   "Zips the predictions of the held-out fold, the training log and curves (no checkpoints), then downloads it.")

code(r"""
if not RESULTS_ON_DRIVE and os.path.isfile(summary_file):
    out = f"/content/aneuloc_fold{FOLD}_results"
    keep = shutil.ignore_patterns("*.pth")                 # skip checkpoints (~250 MB each)
    shutil.copytree(fold_dir, out, ignore=keep, dirs_exist_ok=True)
    shutil.make_archive(out, "zip", out)
    from google.colab import files
    files.download(out + ".zip")
""")

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1], "w"), indent=1)
print("wrote", sys.argv[1])
