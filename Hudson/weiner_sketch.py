from lensless.recon.rfft_convolve import RealFFTConvolve2D
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
import time


# TODO could be improved by using the spectrum decay of the PSF?
def wiener_filter(psf, lensless, K):

    convolver = RealFFTConvolve2D(psf=psf)

    # set deconvoler PSF to that of Wiener filter
    convolver._Hadj = convolver._H.conj() / (np.abs(convolver._H) ** 2 + K)

    # apply Wiener filter
    wiener_out = convolver.deconvolve(lensless)

    return wiener_out

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

psf = cv2.imread('Hudson/weiner_data/psf.jpg')
psf = np.array(psf).squeeze()
psf = cv2.cvtColor(psf, cv2.COLOR_BGR2GRAY)
print(f'psf shape {psf.shape}')
psf = psf[np.newaxis, :, :, np.newaxis] #need to do this because some bs legacy code bs fuck

# Convert PSF to float and normalize
psf = np.array(psf, dtype=np.float32)

max_val = int(np.ceil(np.log2(psf.max())))
### subtract background to reduce noise
bg_pix=(5, 25)
bg = []
for i in range(psf.shape[3]):
    bg_i = np.mean(psf[:, bg_pix[0] : bg_pix[1], bg_pix[0] : bg_pix[1], i])
    psf[:, :, :, i] -= bg_i
    bg.append(bg_i)
    
psf = np.clip(psf, a_min=0, a_max=psf.max())
bg = np.array(bg)
psf /= np.linalg.norm(psf.ravel())
bg /= max_val
psf = torch.from_numpy(psf).type(torch.float32).to(device)

lensless = cv2.imread('Hudson/weiner_data/raw_0040.png')
lensless = cv2.cvtColor(lensless, cv2.COLOR_BGR2GRAY)
# if bg is float vector, turn into int-valued vector
lensless = lensless - bg
lensless = np.clip(lensless, a_min=0, a_max=lensless.max())
lensless = lensless.astype(np.float32)
lensless /= lensless.max()
lensless = lensless[np.newaxis, :, :, np.newaxis]
lensless = torch.from_numpy(lensless).type(torch.float32).to(device)


print(f'psf shape {psf.shape}')
# try different values of K
K_vals = [1e-6,5e-5,2e-5, 1e-5, 1e-4, 1e-3, 1e-2]
# K_vals = [1e-5]

fig, axs = plt.subplots(1, len(K_vals)+1, figsize=(15, 15))
axs[0].imshow(lensless.squeeze().detach().cpu().numpy(), cmap="gray")
axs[0].set_title("Lensed")
axs[0].set_xticks([])
axs[0].set_yticks([])

total_t0 = time.perf_counter()

for i, K in enumerate(K_vals):
    iter_t0 = time.perf_counter()
    wiener_out = wiener_filter(psf, lensless, K).cpu
    iter_dt = time.perf_counter() - iter_t0

    # clamp + convert for plotting/saving
    if isinstance(wiener_out, torch.Tensor):
        wiener_out = torch.clamp(wiener_out, min=0)
        wiener_out_np = wiener_out.squeeze().detach().cpu().numpy()
    else:
        wiener_out_np = np.clip(np.squeeze(wiener_out), a_min=0, a_max=None)

    print(f"K={K:.0e} compute time: {iter_dt:.4f}s | min={wiener_out_np.min():.4g}, max={wiener_out_np.max():.4g}")

    # matplotlib plot
    axs[i+1].imshow(wiener_out_np, cmap="gray")
    axs[i+1].set_title(f"Wiener filter (K={K})")
    axs[i+1].set_xticks([])
    axs[i+1].set_yticks([])

    # save uint8 image
    denom = max(float(wiener_out_np.max()), 1e-12)
    wiener_u8 = (wiener_out_np * 255.0 / denom).astype(np.uint8)
    cv2.imwrite(f"Hudson/wiener_{K}.png", wiener_u8)

total_dt = time.perf_counter() - total_t0
print(f"Total Wiener sweep time: {total_dt:.4f}s")
plt.tight_layout()
