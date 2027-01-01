# Brain MRI-to-CT synthesis: U-Net, GAN and diffusion models

Code and per-patient scores for "Does Diffusion Earn Its Cost? External Evaluation of U-Net, GAN, and Diffusion Models for Brain MRI-to-CT Synthesis".

- `evaluation/`: inference, metrics, statistics, and U-Net training. Set your paths in `config.py`.
- `training_code/`: training scripts for Pix2Pix, CycleGAN and diffusion.
- `results/`: scores for every patient.

Data are not included. Download SynthRAD2023 and the external dataset (Zenodo 10.5281/zenodo.17486320) from their sources.
