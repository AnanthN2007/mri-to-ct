import os
import numpy as np
import torch
from torch.utils.data import Dataset

class MRICTDataset(Dataset):
    def __init__(self, mri_dir, ct_dir):
        self.mri_dir = mri_dir
        self.ct_dir  = ct_dir
        self.files   = sorted(f for f in os.listdir(mri_dir) if f.endswith('.npy'))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        f   = self.files[idx]
        mri = np.load(os.path.join(self.mri_dir, f)).astype(np.float32)
        ct  = np.load(os.path.join(self.ct_dir,  f)).astype(np.float32)
        mri = np.clip(mri, -1.0, 1.0)
        ct  = np.clip(ct,  -1.0, 1.0)
        return (
            torch.from_numpy(mri).unsqueeze(0),
            torch.from_numpy(ct).unsqueeze(0)
        )
