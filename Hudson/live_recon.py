from lensless import ADMM
import cv2
from camera import Camera
import torch
import numpy as np
import matplotlib.pyplot as plt
from lensless.utils.plot import plot_image
import os
from pathlib import Path
from datetime import datetime
import time

#1) set this to be the path to your PSF, results will automatically save in that directory
PSF_PATH = "/home/hudson/Documents/MQP/LenslessPiCam/data/20260305_experament_smaller_diffuser/psf.jpg"  # Update this path
SAVE_EVERY_N = 1  # Save every 3rd image

GRAYSCALE = True

SAVE_DIR = "outdoor_2"

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # Create output directory in same location as PSF
    psf_dir = Path(PSF_PATH).parent
    output_dir = psf_dir / SAVE_DIR
    output_dir.mkdir(exist_ok=True)
    print(f"Reconstructed images will be saved to: {output_dir}")
    print(f"Automatically saving every {SAVE_EVERY_N} images")

    # Camera parameters
    index = 0  # Camera index
    
    # Set up arducam usb3 - pass width and height to constructor
    cap = Camera(index=index, width=800, height=450)
    cap.open()
    if not cap.isOpened():
        print("Can't open camera")
        exit()
    
    # Load PSF
    psf = cv2.imread(PSF_PATH, cv2.IMREAD_UNCHANGED)
    if psf is None:
        print(f"Can't load PSF from {PSF_PATH}")
        cap.close()
        exit()

    if GRAYSCALE:
        psf = cv2.cvtColor(psf, cv2.COLOR_BGR2GRAY)
        print(f'psf shape {psf.shape}')
        psf = psf[np.newaxis, :, :, np.newaxis] #need to do this because some bs legacy code bs fuck
    else:
        psf = psf[np.newaxis, :, :, :] #need to do this because some bs legacy code bs fuck
    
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
    print(f'loaded psf, {psf.shape}')

    # Initialize ADMM optimizer 
    recon = ADMM(psf, dtype="float32") #, mu1=1e-6, mu2=1e-5, mu3=4e-5, tau=0.0001

    # Set up matplotlib for live display
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.set_title("Raw Camera Image")
    ax2.set_title("ADMM Reconstruction")
    ax1.axis('off')
    ax2.axis('off')
    
    print("Starting live reconstruction. Close matplotlib window to exit.")
    
    frame_count = 0
    saved_count = 0
    
    try:
        while True:
            # Capture frame
            ret, img = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            frame = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if GRAYSCALE:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                

            # if bg is float vector, turn into int-valued vector
            frame = frame - bg
            frame = np.clip(frame, a_min=0, a_max=frame.max())
            frame = frame.astype(np.float32)
            frame /= frame.max()


            # Convert frame to float - keep raw values, don't normalize by 255
            if GRAYSCALE:
                data = frame[np.newaxis, :, :, np.newaxis] # frame.astype(np.float32)
            else:
                data = frame[np.newaxis, :, :, :] # frame.astype(np.float32)

            # print(f'data shape {data.shape}')
            data_torch = torch.from_numpy(data).type(torch.float32).to(device)
            
            # print(f' PSF data properties: shape {psf.shape}, min {psf.min()}, max {psf.max()}, ')
            # print(f' blended data properties: shape {data_torch.shape}, min {data_torch.min()}, max {data_torch.max()}, ')
            start_time = time.perf_counter()

            # Run ADMM reconstruction
            with torch.no_grad():
                recon.set_data(data_torch)
                res = recon.apply(n_iter=5, plot=False)  #!!! Adjust iterations HERE as needed
                img_recon = res[0].cpu().numpy()
            
            # Normalize reconstructed image to 0-255 range for display
            img_recon_display = cv2.normalize(img_recon, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            print(f"The step took: {elapsed_time:.4f} seconds")


            # Update matplotlib display
            ax1.clear()
            ax2.clear()
            ax1.imshow(frame)
            ax2.imshow(img_recon_display)
            ax1.set_title("Raw Camera Image")
            ax2.set_title("ADMM Reconstruction")
            ax1.axis('off')
            ax2.axis('off')
            plt.pause(0.001)
            
            frame_count += 1
            
            # Automatically save every N images
            if frame_count % SAVE_EVERY_N == 0:
                recon_save_path = output_dir / f"recon_{frame_count:04d}.png"
                raw_save_path = output_dir / f"raw_{frame_count:04d}.png"
                # Convert RGB to BGR for OpenCV
                img_recon_bgr = cv2.cvtColor(img_recon_display, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(recon_save_path), img_recon_bgr)
                cv2.imwrite(str(raw_save_path), img)
                saved_count += 1
                # print(f"Auto-saved reconstruction to: {raw_save_path} (#{saved_count})")
            
            # Check if window is closed
            if not plt.fignum_exists(fig.number):
                break
            
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cap.close()
        plt.close('all')
        print("Cleanup complete")
        print(f"Total frames processed: {frame_count}")
        print(f"Total images saved: {saved_count}")
        print(f"Reconstructed images saved to: {output_dir}")