# Baseline: nnU-Net, jedna faza, 9 grupa lokacija

nnU-Net v2 `3d_fullres`, samo MRA (307 skenova), resampling na 0.8 mm izotropno, 10 klasa (pozadina + 9 grupa lokacija iz `location_groups.csv`), naši foldovi po pacijentu iz `splits.csv`. Treniran je fold 0: 50 epoha na Colabu (T4), oko 3 h.

## Rezultati (fold 0, 102 validacijska skena)

U foldu je 65 skenova s aneurizmom i 76 pozitivnih parova (sken, grupa). Evaluacija se radi po skenu: postoji li u skenu aneurizma iz grupe X. Prag na veličinu predikcije se ne koristi (`min_voxels = 0`).

| | precision | recall | MCC |
|---|---|---|---|
| ima li aneurizmu (bilo koja grupa) | 0.765 | 0.600 | 0.265 |
| lokacija, micro (svi parovi) | 0.232 | 0.289 | 0.183 |
| lokacija, macro (prosjek grupa) | 0.222 | 0.172 | 0.055 |

| grupa | pozitivni | TP | FP | FN | recall | MCC |
|---|---|---|---|---|---|---|
| ICA C1-C6 | 21 | 10 | 34 | 11 | 0.48 | 0.05 |
| MCA bifurcation | 14 | 9 | 24 | 5 | 0.64 | 0.27 |
| VA-PICA | 7 | 3 | 15 | 4 | 0.43 | 0.18 |
| ICA C7 Pcom/AChA, ICA C7 other, MCA M1, ACA, Acom, Posterior | 4–9 | 0 | 0 | sve | 0 | 0 |

Rezultati po centrima (micro MCC): center1 0.21, center2 0.33, center5 ≈ 0. U foldu 0 center2 i center5 imaju samo pozitivne skenove, pa MCC za "ima li aneurizmu" tamo nije definiran.

Zapažanja:
- Model često pronađe aneurizmu, ali je svrsta u pogrešnu grupu. Kad nije siguran, najčešće bira ICA C1-C6.
- Šest rijetkih grupa model nikad ne predviđa.
- Kad se odbace predikcije manje od 100 voksela, detekcija "ima li aneurizmu" raste na P 0.91 i MCC 0.42. Taj prag je odabran na istom foldu na kojem se mjeri, pa je rezultat optimističan.

Sve brojke, i za pragove 0, 20 i 100 voksela, nalaze se u `results/fold0_detection.csv`. Krivulje treninga su u `results/fold0_progress.png`, a nnU-Netov voxel Dice u `results/fold0_nnunet_summary.json`.

**Prijedlog:** sve sljedeće modele uspoređivati na foldu 0 i to skriptom `evaluate_detection.py`.

## Važno: Dice smoothing

Prvi run s nnU-Netovim defaultima već je u prvoj epohi kolabirao na predikciju same pozadine. Pseudo Dice je 70 epoha ostao 0. Uzrok je soft Dice sa smoothingom 1e-5: grupa koje nema u patchu dobije Dice ≈ 1 kad je mreža sigurna da je nema. Zato samo "ne predviđaj ništa" daje loss −0.94, a savršena predikcija −1.0. Rješenje: `nnUNetTrainerDiceCELoss_noSmooth` (smooth = 0) i `oversample_foreground_percent = 1.0`. Trainer `nnUNetTrainer_noSmooth_fg100_50ep` je definiran u bilježnici.

## Kako ponoviti

1. Konverzija u nnU-Net format i planiranje (lokalno):
   ```bash
   python scripts/convert_to_nnunet.py <raw_data> <aneuloc_repo> nnUNet_raw nnUNet_preprocessed
   nnUNetv2_extract_fingerprint -d 501
   nnUNetv2_plan_experiment -d 501 -overwrite_target_spacing 0.8 0.8 0.8 -overwrite_plans_name nnUNetPlans_0.8mm
   nnUNetv2_preprocess -d 501 -plans_name nnUNetPlans_0.8mm -c 3d_fullres
   ```
   Koriste se `nnunetv2==2.8.1` i `blosc2==4.17.0`.
2. Folder `nnUNet_preprocessed/Dataset501_AneuLocMRA` treba zipati i staviti na Google Drive (`MyDrive/aneuloc/`).
3. Trening se pokreće bilježnicom `nnunet_baseline_colab.ipynb`: postavi se `FOLD` i pokrene Run all. Bilježnica podržava nastavak treninga nakon prekida, a checkpointi se spremaju svakih 5 epoha. Bilježnica se generira skriptom `scripts/build_colab_notebook.py`.
   - Validacija na Colabu zahtijeva `nnUNet_def_n_proc=1`, inače spremanje predikcija ostane bez RAM-a.
4. Evaluacija:
   ```bash
   python scripts/evaluate_detection.py <fold_X/validation> splits.csv --min_voxels 0 20 100 --out results/foldX_detection.csv
   ```

Checkpoint modela (oko 250 MB) nije u repozitoriju i dijeli se preko Google Drivea.
