"""Find every QR code in PDFs and images, including damaged ones, with a fine-tuned RF-DETR detector."""

from importlib.metadata import PackageNotFoundError, version

from .detector import QRDetector
from .scan import BROKEN, DECODED, QRCode, ScanResult, scan

try:
    __version__ = version("qr-code-sentry")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"

__all__ = ["BROKEN", "DECODED", "QRCode", "QRDetector", "ScanResult", "__version__", "scan"]
