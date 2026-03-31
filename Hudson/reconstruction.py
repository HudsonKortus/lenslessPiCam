"""
Lensless image reconstruction pipeline.

Usage:
    # Image sources
    with CameraSource(index=0) as src:
        img = next(src)          # single frame

    with DirectorySource("data/raw", prefix="raw") as src:
        for img in src:          # iterates raw_0001.png, raw_0002.png, …
            result = recon.run(img)

    # Reconstructors
    recon = ADMMReconstructor("path/to/psf.jpg", n_iter=5)
    result = recon.run(raw_image_np)   # returns H×W or H×W×3 numpy array

    recon = WienerReconstructor("path/to/psf.jpg", K=1e-4)
    result = recon.run(raw_image_np)
"""

from abc import ABC, abstractmethod
import re
from pathlib import Path

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).type(torch.float32).to(device)


# ---------------------------------------------------------------------------
# Image sources
# ---------------------------------------------------------------------------

class ImageSource(ABC):
    """
    Abstract base for image acquisition.  Instances are iterators that yield
    BGR uint8 numpy arrays (H×W×3), matching cv2 conventions.

    Supports use as a context manager for clean resource teardown::

        with CameraSource() as src:
            for img in src:
                ...
    """

    @abstractmethod
    def __next__(self) -> np.ndarray:
        """Return the next frame, or raise StopIteration when exhausted."""

    def __iter__(self):
        return self

    def close(self):
        """Release any held resources."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CameraSource(ImageSource):
    """
    Live frames from a USB/CSI camera via the Camera class.

    Parameters
    ----------
    index : int
        Camera device index.
    width, height : int
        Capture resolution.
    """

    def __init__(self, index: int = 0, width: int = 800, height: int = 450):
        self._cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, 30)

        for i in range(0,5):
            ret, frame = self._cap.read()
            if not ret:
                raise RuntimeError(f"Cannot open camera at index {index}")
                break

    def __next__(self) -> np.ndarray:
        ret, img = self._cap.read()
        if not ret:
            raise StopIteration
        return img  # BGR

    def close(self):
        self._cap.release()


class DirectorySource(ImageSource):
    """
    Yields images from a directory whose filenames match
    ``<prefix>_<number>.<ext>``, in ascending numeric order.

    For example, with ``prefix="raw"`` it will yield
    ``raw_1.png``, ``raw_2.png``, ``raw_10.png``, … (numeric, not lexicographic).

    Parameters
    ----------
    directory : str
        Path to the directory containing the images.
    prefix : str
        Filename prefix to match (the part before ``_<number>``).
    """

    def __init__(self, directory: str, prefix: str):
        self._files = self._collect(Path(directory), prefix)
        self._index = 0

    @staticmethod
    def _collect(directory: Path, prefix: str) -> list[Path]:
        pattern = re.compile(
            rf'^{re.escape(prefix)}(\d+)\.[^.]+$', re.IGNORECASE
        )
        matches = []
        for f in directory.iterdir():
            m = pattern.match(f.name)
            if m:
                matches.append((int(m.group(1)), f))
        matches.sort(key=lambda x: x[0])
        return [f for _, f in matches]

    def __len__(self) -> int:
        return len(self._files)

    def __next__(self) -> np.ndarray:
        if self._index >= len(self._files):
            raise StopIteration
        path = self._files[self._index]
        img = cv2.imread(str(path))
        if img is None:
            raise IOError(f"Cannot read image: {path}")
        self._index += 1
        return img  # BGR

    @property
    def current_path(self) -> Path:
        """Path of the image most recently returned by ``__next__``."""
        return self._files[self._index - 1]


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class LenslessReconstructor(ABC):
    """
    Abstract base for lensless reconstruction algorithms.

    Subclasses must implement :meth:`_build_reconstructor` and
    :meth:`reconstruct`.

    Parameters
    ----------
    psf_path : str
        Path to the PSF image file.
    grayscale : bool
        Whether to operate in grayscale (single channel) mode.
    device : torch.device | None
        Torch device to run on.  Defaults to CUDA if available.
    bg_pix : tuple[int, int]
        Pixel range (row/col slice) used to estimate background from the PSF.
    """

    def __init__(
        self,
        psf_path: str,
        grayscale: bool = True,
        device: torch.device | None = None,
        bg_pix: tuple[int, int] = (5, 25),
    ):
        self.grayscale = grayscale
        self.bg_pix = bg_pix
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.psf, self.bg = self._load_psf(psf_path)
        self._build_reconstructor(self.psf)

    # ------------------------------------------------------------------
    # PSF loading & preprocessing
    # ------------------------------------------------------------------

    def _load_psf(self, psf_path: str) -> tuple[torch.Tensor, np.ndarray]:
        """Load and preprocess the PSF; return (psf_tensor, bg_vector)."""
        raw = cv2.imread(psf_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Cannot load PSF from '{psf_path}'")

        if self.grayscale:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
            raw = raw[np.newaxis, :, :, np.newaxis]   # (1, H, W, 1)
        else:
            raw = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            raw = raw[np.newaxis, :, :, :]             # (1, H, W, 3)

        psf = raw.astype(np.float32)
        max_val = int(np.ceil(np.log2(psf.max())))

        # Subtract per-channel background estimated from a corner patch
        r0, r1 = self.bg_pix
        n_channels = psf.shape[3]
        bg = np.array([
            np.mean(psf[:, r0:r1, r0:r1, c])
            for c in range(n_channels)
        ])
        for c in range(n_channels):
            psf[:, :, :, c] -= bg[c]

        psf = np.clip(psf, 0, psf.max())
        psf /= np.linalg.norm(psf.ravel())
        bg /= max_val

        return _to_tensor(psf, self.device), bg

    # ------------------------------------------------------------------
    # Image preprocessing  (overide for custom reconstructions)
    # ------------------------------------------------------------------

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess a raw lensless capture for reconstruction.

        Accepts an H×W (grayscale) or H×W×3 (BGR, from cv2) uint8/float array.
        Returns a (1, H, W, C) float32 tensor on :attr:`device`.
        """
        img = image.copy().astype(np.float32)

        if self.grayscale:
            # Accept BGR or already-gray input
            if img.ndim == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            # Subtract background (single-element vector)
            img = img - float(self.bg[0])
        else:
            if img.ndim == 2:
                img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR).astype(np.float32)
            else:
                img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32)
            # Subtract per-channel background
            for c in range(img.shape[2]):
                img[:, :, c] -= float(self.bg[c])

        img = np.clip(img, 0, None)
        if img.max() > 0:
            img /= img.max()

        # Add batch and channel dims: (H, W) -> (1, H, W, 1)
        if img.ndim == 2:
            img = img[np.newaxis, :, :, np.newaxis]
        else:
            img = img[np.newaxis, :, :, :]

        return _to_tensor(img, self.device)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _build_reconstructor(self, psf: torch.Tensor) -> None:
        """Instantiate the algorithm-specific reconstructor using the PSF."""

    @abstractmethod
    def reconstruct(self, data: torch.Tensor) -> np.ndarray:
        """
        Run reconstruction on a preprocessed tensor.

        Parameters
        ----------
        data : torch.Tensor
            Shape (1, H, W, C), float32, already normalised.

        Returns
        -------
        np.ndarray
            Reconstructed image, shape (H, W) for grayscale or (H, W, 3) for
            colour, float32 in [0, 1].
        """

    # ------------------------------------------------------------------
    # Convenience end-to-end method
    # ------------------------------------------------------------------

    def run(self, image: np.ndarray) -> np.ndarray:
        """Preprocess *image* and reconstruct it in one call."""
        data = self.preprocess(image)
        return self.reconstruct(data)


# ---------------------------------------------------------------------------
# ADMM
# ---------------------------------------------------------------------------

class ADMMReconstructor(LenslessReconstructor):
    """
    Reconstruction via ADMM (Alternating Direction Method of Multipliers).

    Parameters
    ----------
    psf_path : str
        Path to PSF image.
    n_iter : int
        Number of ADMM iterations.
    grayscale : bool
        Single-channel mode.
    device : torch.device | None
        Compute device.
    """

    def __init__(
        self,
        psf_path: str,
        n_iter: int = 5,
        grayscale: bool = True,
        device: torch.device | None = None,
    ):
        self.n_iter = n_iter
        super().__init__(psf_path, grayscale=grayscale, device=device)

    def _build_reconstructor(self, psf: torch.Tensor) -> None:
        from lensless import ADMM
        self._recon = ADMM(psf, dtype="float32")

    def reconstruct(self, data: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            self._recon.set_data(data)
            result = self._recon.apply(n_iter=self.n_iter, plot=False)
        return result[0].cpu().numpy()


# ---------------------------------------------------------------------------
# Wiener
# ---------------------------------------------------------------------------

class WienerReconstructor(LenslessReconstructor):
    """
    Reconstruction via Wiener deconvolution.

    Parameters
    ----------
    psf_path : str
        Path to PSF image.
    K : float
        Wiener regularisation constant.
    grayscale : bool
        Single-channel mode.
    device : torch.device | None
        Compute device.
    """

    def __init__(
        self,
        psf_path: str,
        K: float = 1e-4,
        grayscale: bool = True,
        device: torch.device | None = None,
    ):
        self.K = K
        super().__init__(psf_path, grayscale=grayscale, device=device)

    def _build_reconstructor(self, psf: torch.Tensor) -> None:
        from lensless.recon.rfft_convolve import RealFFTConvolve2D
        self._convolver = RealFFTConvolve2D(psf=psf)
        # Pre-compute the Wiener filter kernel
        H = self._convolver._H
        self._convolver._Hadj = H.conj() / (H.abs() ** 2 + self.K)

    def reconstruct(self, data: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            result = self._convolver.deconvolve(data)
            if isinstance(result, torch.Tensor):
                result = torch.clamp(result, min=0).cpu().numpy()
            else:
                result = np.clip(result, 0, None)
        return np.squeeze(result)
