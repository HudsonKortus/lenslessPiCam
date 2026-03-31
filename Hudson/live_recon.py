from reconstruction import ADMMReconstructor, CameraSource, DirectorySource, WienerReconstructor
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ── Config ──────────────────────────────────────────────────────────────────
PSF_PATH     = "./data/20260305_experament_smaller_diffuser/psf.jpg"
SAVE_DIR     = "weinder_script_testing"
SAVE_EVERY_N = 1
GRAYSCALE    = True
N_ITER       = 5
# ────────────────────────────────────────────────────────────────────────────


if __name__ == "__main__":
    output_dir = Path(PSF_PATH).parent / SAVE_DIR
    output_dir.mkdir(exist_ok=True)
    print(f"Saving every {SAVE_EVERY_N} frames to: {output_dir}")

    # recon = ADMMReconstructor(PSF_PATH, n_iter=N_ITER, grayscale=GRAYSCALE)
    recon = WienerReconstructor(psf_path=PSF_PATH, K=1e-6, grayscale=GRAYSCALE)
    print(f"Using device: {recon.device}")

    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.axis('off')
    ax2.axis('off')

    window_open = [True]
    fig.canvas.mpl_connect('close_event', lambda _: window_open.__setitem__(0, False))
    print("Starting live reconstruction. Close the window or press Ctrl-C to exit.")

    frame_count = 0
    saved_count = 0

    try:
        with CameraSource(index=0, width=800, height=450) as src:
        # with DirectorySource(
        #     directory="/home/hudson/Documents/MQP/LenslessPiCam/data/20260305_experament_smaller_diffuser/outdoor_1", 
        #     prefix= "raw_" 
        #     ) as src:

            for img in src:
                t0 = time.perf_counter()
                img_recon = recon.run(img)
                print(f"Reconstruction: {time.perf_counter() - t0:.4f}s")

                img_recon_u8 = cv2.normalize(
                    img_recon, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
                )

                ax1.clear(); ax2.clear()
                ax1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                ax2.imshow(img_recon_u8, cmap="gray" if GRAYSCALE else None)
                ax1.set_title("Raw"); ax2.set_title("ADMM Reconstruction")
                ax1.axis('off'); ax2.axis('off')
                plt.pause(0.001)

                frame_count += 1
                if frame_count % SAVE_EVERY_N == 0:
                    cv2.imwrite(str(output_dir / f"recon_{frame_count:04d}.png"), img_recon_u8)
                    cv2.imwrite(str(output_dir / f"raw_{frame_count:04d}.png"),   img)
                    saved_count += 1

                if not window_open[0]:
                    break

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        plt.close('all')
        print(f"Frames processed: {frame_count} | Saved: {saved_count}")
        print(f"Output: {output_dir}")
