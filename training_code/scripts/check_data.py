import nibabel as nib
import numpy as np

real = nib.load('dice_results/nifti_tmp/1BB082_real_ct.nii.gz').get_fdata()
fake = nib.load('dice_results/nifti_tmp/1BB082_synthetic_ct.nii.gz').get_fdata()

print('Real CT:')
print(f'  Shape: {real.shape}')
print(f'  HU range: {real.min():.0f} to {real.max():.0f}')
print(f'  Soft tissue pixels (0-80 HU): {((real>0)&(real<80)).mean()*100:.1f}%')
print(f'  Bone pixels (>400 HU): {(real>400).mean()*100:.1f}%')

print('Synthetic CT:')
print(f'  Shape: {fake.shape}')
print(f'  HU range: {fake.min():.0f} to {fake.max():.0f}')
print(f'  Soft tissue pixels (0-80 HU): {((fake>0)&(fake<80)).mean()*100:.1f}%')
print(f'  Bone pixels (>400 HU): {(fake>400).mean()*100:.1f}%')