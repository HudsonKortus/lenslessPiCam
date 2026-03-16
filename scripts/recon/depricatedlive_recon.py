from lensless import ADMM
import cv2
from Hudson.camera import Camera
import torch
import numpy as np
import matplotlib.pyplot as plt

PSF_PATH = "/home/hudson/Documents/MQP/LenslessPiCam/data/20260304_experament_3/0x0_2026-03-04_20_16_01.jpg"  # Update this path


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f'Using device: {device}')

    # Camera parameters
    index = 0  # Camera index
    
    # Set up arducam usb3 - pass width and height to constructor
    cap = Camera(index=index, width=800, height=450)
    cap.open()
    if not cap.isOpened():
        print("Can't open camera")
        exit()
    
    # # Flush initial frames to let camera stabilize
    # print("Flushing initial frames...")
    # for i in range(10):
    #     ret, frame = cap.read()
    #     if ret:
    #         print(f'Frame {i} shape: {frame.shape}')
    #     else:
    #         print("Failed to grab frame during flush")
    #         break


    # Load PSF
    psf = cv2.imread(PSF_PATH, cv2.IMREAD_UNCHANGED)
    if psf is None:
        print(f"Can't load PSF from {PSF_PATH}")
        cap.close()
        exit()
    
    # Convert PSF to float and normalize
    psf = psf = np.array(psf, dtype=np.float32)
    psf = psf[np.newaxis, :, :, :] #need to do this because some bs legacy code bs fuck
    psf = torch.from_numpy(psf).type(torch.float32).to(device)
    print(f'loaded psf, {psf.shape}')
    # Initialize ADMM optimizer 
    recon = ADMM(psf, dtype="float32", mu1=1e-6, mu2=1e-5, mu3=4e-5, tau=0.0001)

    # Set up matplotlib for live display
    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.set_title("Raw Camera Image")
    ax2.set_title("ADMM Reconstruction")
    ax1.axis('off')
    ax2.axis('off')
    
    print("Starting live reconstruction. Press 'q' in OpenCV window or close matplotlib window to exit.")
    
    try:
        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Convert frame to float - keep raw values, don't normalize by 255
            data = frame.astype(np.float32)
            print(f'data shape {data.shape}')
            data_torch = torch.from_numpy(data).type(torch.float32).to(device)
            # # Convert to torch tensor and add batch dimension
            # data_torch = torch.from_numpy(data).unsqueeze(0)
            # if len(data_torch.shape) == 3:  # Grayscale
            #     data_torch = data_torch.unsqueeze(-1)
            
            # Run ADMM reconstruction
            with torch.no_grad():
                recon.set_data(data_torch)
                res = recon.apply(n_iter=10)  # Adjust iterations as needed
                img_recon = res[0].cpu().numpy()
            
            print(f'recon image shape {img_recon.min()}, {img_recon.max()}')
            # Normalize reconstructed image for display
            # img_recon = np.clip(img_recon, 0, 1)
            
            # Update matplotlib display
            ax1.clear()
            ax2.clear()
            ax1.imshow(frame, cmap='gray' if len(frame.shape) == 2 else None)
            ax2.imshow(img_recon, cmap='gray' if len(img_recon.shape) == 2 else None)
            ax1.set_title("Raw Camera Image")
            ax2.set_title("ADMM Reconstruction")
            ax1.axis('off')
            ax2.axis('off')
            plt.pause(0.001)
            
            # Check if window is closed
            if not plt.fignum_exists(fig.number):
                break
            
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        cap.close()
        plt.close('all')
        print("Cleanup complete")