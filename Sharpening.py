# Sharpening.py
# Run in Spyder with the "Run" button. No command-line arguments needed.

# ---- MUST BE AT VERY TOP (before any imports that may load OpenMP) ----
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # Workaround for OMP Error #15 in Spyder/Windows
os.environ["OMP_NUM_THREADS"] = "1"          # Stability + avoids oversubscription
os.environ["MKL_NUM_THREADS"] = "1"          # Same for MKL
# ----------------------------------------------------------------------

import sys
import numpy as np
import cv2

# Reduce OpenCV threading conflicts (helps avoid OpenMP runtime clashes)
try:
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass

import matplotlib.pyplot as plt

# ---- Patch for old code paths expecting torchvision.transforms.functional_tensor ----
# Some packages (or older code inside deps) may import:
#   torchvision.transforms.functional_tensor
# which does not exist in newer torchvision. We alias it to:
#   torchvision.transforms.functional
try:
    import torchvision.transforms.functional as _tvF
    sys.modules["torchvision.transforms.functional_tensor"] = _tvF
    print("✅ Patched: torchvision.transforms.functional_tensor -> torchvision.transforms.functional")
except Exception as _e:
    print("⚠️ torchvision patch skipped:", repr(_e))
# -------------------------------------------------------------------------------

from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet


# ==========================
# USER SETTINGS (edit here)
# ==========================
PROJECT_DIR = r"C:\Users\Morteza\OneDrive\Desktop\YouTube\Image_Sharpening_AI"

INPUT_IMAGE = os.path.join(PROJECT_DIR, "input", "EPuGx.jpg")
WEIGHTS_PATH = os.path.join(PROJECT_DIR, "weights", "RealESRGAN_x4plus.pth")

# Output saving (optional)
SAVE_OUTPUTS = True
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output")

# Classic sharpening parameters (face-friendly defaults)
CLASSIC_UNSHARP_SIGMA = 1.1   # 0.8 ~ 1.4 (higher = softer)
CLASSIC_UNSHARP_AMOUNT = 1.0  # 0.6 ~ 1.2 (higher = sharper)
BILATERAL_SIGMA_COLOR = 25    # higher = more smoothing (but keeps edges)
BILATERAL_SIGMA_SPACE = 7

# AI settings
PREFERRED_DEVICE = "cuda"     # "cuda" or "cpu"
TILE = 0                      # set 256 (or 128) if you run out of VRAM (MX350 may need it)
MODEL_NAME = "RealESRGAN_x4plus"
# ==========================


def classic_sharpen_bilateral_unsharp(bgr: np.ndarray) -> np.ndarray:
    """
    Classic "gentle" sharpening:
      1) bilateral filter to reduce noise while preserving edges
      2) unsharp masking via Gaussian blur + weighted subtraction
    """
    smooth = cv2.bilateralFilter(
        bgr, d=0,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE
    )
    blur = cv2.GaussianBlur(
        smooth, (0, 0),
        sigmaX=CLASSIC_UNSHARP_SIGMA,
        sigmaY=CLASSIC_UNSHARP_SIGMA
    )
    sharp = cv2.addWeighted(
        smooth, 1.0 + CLASSIC_UNSHARP_AMOUNT,
        blur, -CLASSIC_UNSHARP_AMOUNT,
        0
    )
    return sharp


def ai_sharpen_realesrgan(bgr: np.ndarray, device: str) -> np.ndarray:
    """
    Real-ESRGAN enhancement.
    outscale=1 keeps original size (acts like enhancement/sharpening rather than upscaling).
    """
    # Build model
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3,
        num_feat=64, num_block=23, num_grow_ch=32, scale=4
    )

    # Create upsampler
    upsampler = RealESRGANer(
        scale=4,
        model_path=WEIGHTS_PATH,
        model=model,
        tile=TILE,
        tile_pad=10,
        pre_pad=0,
        half=(device == "cuda"),
        device=device
    )

    out_bgr, _ = upsampler.enhance(bgr, outscale=1)
    return out_bgr


def pick_device(preferred: str) -> str:
    """
    Pick CUDA if available and requested, otherwise CPU.
    Prints debug info.
    """
    if preferred.lower() != "cuda":
        return "cpu"
    try:
        import torch
        print("torch:", torch.__version__)
        print("cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            try:
                print("gpu:", torch.cuda.get_device_name(0))
            except Exception:
                pass
            return "cuda"
        return "cpu"
    except Exception as e:
        print("⚠️ Torch import/device check failed, using CPU. Reason:", repr(e))
        return "cpu"


def main():
    # Basic checks
    if not os.path.exists(INPUT_IMAGE):
        raise FileNotFoundError(f"Input image not found:\n{INPUT_IMAGE}")
    if not os.path.exists(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Weights not found:\n{WEIGHTS_PATH}\n\n"
            "Place RealESRGAN_x4plus.pth in:\n"
            f"{os.path.dirname(WEIGHTS_PATH)}"
        )

    # Print versions for sanity
    try:
        import torch
        import torchvision
        print("python:", sys.executable)
        print("numpy:", np.__version__)
        print("torch:", torch.__version__)
        print("torchvision:", torchvision.__version__)
        print("opencv:", getattr(cv2, "__version__", "NO_VERSION_ATTR"))
    except Exception as e:
        print("⚠️ Version print failed:", repr(e))

    # Determine device (no globals)
    device = pick_device(PREFERRED_DEVICE)
    print("✅ Using device:", device)

    # Read image
    bgr = cv2.imread(INPUT_IMAGE, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("OpenCV failed to read the input image.")

    # Run classic + AI
    classic = classic_sharpen_bilateral_unsharp(bgr)
    ai = ai_sharpen_realesrgan(bgr, device=device)

    # Display side-by-side (matplotlib expects RGB)
    orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    classic_rgb = cv2.cvtColor(classic, cv2.COLOR_BGR2RGB)
    ai_rgb = cv2.cvtColor(ai, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(18, 6))
    plt.subplot(1, 3, 1)
    plt.imshow(orig_rgb)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(classic_rgb)
    plt.title(f"Classic (bilateral+unsharp, amt={CLASSIC_UNSHARP_AMOUNT}, σ={CLASSIC_UNSHARP_SIGMA})")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(ai_rgb)
    plt.title(f"AI ({MODEL_NAME}, outscale=1, device={device})")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # Optional saving
    if SAVE_OUTPUTS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        base = os.path.splitext(os.path.basename(INPUT_IMAGE))[0]
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base}_classic.png"), classic)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base}_ai.png"), ai)
        print("✅ Saved outputs to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
