# Segmentation quality control with nnQC
[[`Paper`](https://doi.org/10.1109/TMI.2026.3714697)] [[`Code`](https://github.com/robustml-eurecom/nnQC)] [[`Checkpoints`](https://huggingface.co/sanbast/nnQC)]

## Overview

Segmentation models sometimes produce bad masks, and in practice there is no ground truth to check them against. **nnQC** (no-new Quality Control) estimates the quality of a mask without ground truth. Given a scan and a candidate mask, it redraws the mask it believes is correct, the pseudo ground truth (pGT), and reports the Dice between the candidate and the pGT as a quality score: high means the candidate agrees with the model, low flags a likely error.

nnQC is a 2D latent diffusion model built from MONAI's `AutoencoderKL`, `DiffusionModelUNet` and `DDIMScheduler`. Its redrawing is conditioned on the scan slice (UniMedCLIP features), the slice's position in the organ and, with the spleen preset, how much of the slice the candidate mask covers.

The tutorial demonstrates nnQC on the MSD Task09 Spleen dataset. It uses nnQC's published code unchanged (commit [`04fa2eb`](https://github.com/robustml-eurecom/nnQC/tree/04fa2ebf51f5a92e648fd97045ff4116cf3bfc5f)) and only lowers settings such as the number of epochs and the slice size, so that it runs on a single 8 GB GPU.

In summary, the tutorial [`nnqc_tuto_annotated.ipynb`](./nnqc_tuto_annotated.ipynb) covers the following:
- Running the released nnQC spleen model on one patient with `nnqc.check`, on the expert mask and on a damaged copy
- Visualization of the scan, the candidate masks and the pseudo ground truths, and of the score slice by slice
- Training a small nnQC in two stages (autoencoder, then diffusion UNet) with nnQC's own training functions and the `spleen` preset
- Visualization of the validation losses logged during training
- A calibration check: damaging expert masks at four severities and comparing the QC score with the true Dice, for the released model and the small model

For more advanced use, please refer to the [nnQC repository](https://github.com/robustml-eurecom/nnQC), which covers other organs, the command-line interface and full-scale training.

## Requirements

- **One CUDA GPU with 8 GB of memory.** nnQC's code calls `.cuda()` directly, so it does not run on CPU.
- **About 9 GB of disk space:** MSD Spleen (about 1.5 GB), the released spleen checkpoints (0.9 GB), the UniMedCLIP backbone (2.35 GB, re-saved as 0.78 GB of weights only) and the small model trained in the tutorial (1.9 GB).
- **Python packages**, installed by the first cell if missing: MONAI, the UniMed-CLIP fork of `open_clip`, `opencv-python-headless`, `transformers`, `lpips`, `scipy`, `tensorboard`, `huggingface_hub` and `ipywidgets`. nnQC itself is downloaded at commit `04fa2eb`, checked against its sha256 hash, and imported from source, because it cannot be installed with pip at that commit.

## Run time

Measured on an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) under Windows, in two full runs of the notebook. The same laptop gave noticeably different times from one run to the next:

| Step | First run | Second run |
|---|---|---|
| Stage 1, autoencoder (50 epochs) | 17 min | 19 min |
| Stage 2, diffusion UNet (150 epochs) | 1 h 40 min | 2 h 14 min |
| Calibration check (64 runs of `nnqc.check`) | 13 min | 13 min |

Both runs gave the same results.

## Expected results

![Can the grades be trusted?](../../figures/nnqc_4_can_we_trust.png)

Mean QC score over the 8 validation patients, for each damage severity:

| Severity | True Dice | Released model | Small model |
|---|---|---|---|
| 0 (expert mask) | 1.000 | 0.909 | 0.638 |
| 2 | 0.652 | 0.656 | 0.500 |
| 4 | 0.312 | 0.321 | 0.294 |
| 6 | 0.173 | 0.180 | 0.182 |

Across all candidates, the released model reaches Pearson r = 0.994, Spearman ρ = 0.985 and a mean absolute error of 0.039; the small model reaches 0.973, 0.964 and 0.148. The small model puts masks in the right order but scores good masks too low: it trains for 150 epochs on 128 x 128 slices, where the released model trains for 7,000 epochs on 256 x 256 slices.

The validation patients never train the small model, but nnQC's training uses them to choose which saved version of each network to keep, so these results are slightly optimistic.

## Data

[MSD Task09 Spleen](http://medicaldecathlon.com/) (41 labelled CT volumes), downloaded by `monai.apps.DecathlonDataset` into the folder named by `MONAI_DATA_DIRECTORY`, or `./data` if that variable is not set. The data is released under the [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.

## License

The tutorial code is under Apache 2.0, like the rest of MONAI's tutorials. nnQC's code is under the [MIT License](https://github.com/robustml-eurecom/nnQC/blob/main/LICENSE). The released nnQC checkpoints and the UniMedCLIP weights are distributed by their authors; see the [nnQC](https://github.com/robustml-eurecom/nnQC) and [UniMed-CLIP](https://github.com/mbzuai-oryx/UniMed-CLIP) repositories for their terms.

## Reference

```
@article{marciano2026nnqc,
  title={Diffusion-Based Quality Control of Medical Image Segmentations across Organs},
  author={Marcian{\`o}, Vincenzo and Chaptoukaev, Hava and Fernandez, Virginia and Cardoso, M. Jorge and Antonelli, Michela and Ourselin, S{\'e}bastien and Zuluaga, Maria A.},
  journal={IEEE Transactions on Medical Imaging},
  year={2026},
  doi={10.1109/TMI.2026.3714697}
}

@article{khattak2024unimedclip,
  title={UniMed-CLIP: Towards a Unified Image-Text Pretraining Paradigm for Diverse Medical Imaging Modalities},
  author={Khattak, Muhammad Uzair and Kunhimon, Shahina and Naseer, Muzammal and Khan, Salman and Khan, Fahad Shahbaz},
  journal={arXiv preprint arXiv:2412.10372},
  year={2024}
}

@article{antonelli2022msd,
  title={The Medical Segmentation Decathlon},
  author={Antonelli, Michela and Reinke, Annika and Bakas, Spyridon and others},
  journal={Nature Communications},
  volume={13},
  pages={4128},
  year={2022}
}
```

## Acknowledgement
- [nnQC](https://github.com/robustml-eurecom/nnQC)
- [UniMed-CLIP](https://github.com/mbzuai-oryx/UniMed-CLIP)
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/)
