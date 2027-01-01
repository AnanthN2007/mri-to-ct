# Brain MRI-to-CT synthesis: U-Net, GAN and diffusion models

Code and per-patient scores for "Accuracy, Computational Cost, and Metric Bias in Brain MRI-to-CT Synthesis: An External Evaluation of U-Net, GAN, and Diffusion Models".

- `evaluation/`: inference, metrics, statistics, and U-Net training. Set your paths in `config.py`.
- `training_code/`: training scripts for Pix2Pix, CycleGAN and diffusion.
- `results/`: scores for every patient.

Data are not included. Download SynthRAD2023 and the external dataset (Zenodo 10.5281/zenodo.17486320) from their sources.

## Note on the Pix2Pix training code
The Pix2Pix model in the paper is the epoch-50 checkpoint of the batch-size-4 run.
`training_code/train_pix2pix_batch4.py` is the version of that run's script used after epoch 50.
Up to epoch 50, both networks were updated once per batch.
`training_code/train.py` belongs to a later run (batch size 16, L1 weight 150) that is not used in the paper.
