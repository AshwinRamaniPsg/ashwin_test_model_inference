"""Every setting shared between the stages lives here, so all stages agree."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"

SEED = 0

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# How the 60,000 Fashion-MNIST training images are divided. The fine-tuning
# images are held out from base training, so they are genuinely new data.
BASE_TRAIN_SIZE = 50_000  # base model trains on these (clean)
BASE_VAL_SIZE = 5_000     # clean validation: also used to measure forgetting
FT_TRAIN_SIZE = 4_000     # shifted, used to fine-tune
FT_VAL_SIZE = 1_000       # shifted, used to watch fine-tuning progress

# The "shift" is what the new domain looks like: images photographed at an
# angle with a noisy sensor. Every image is rotated by an angle between
# these two values (random sign), then Gaussian noise is added.
SHIFT_ROTATION_DEG = (10.0, 30.0)
SHIFT_NOISE_STD = 0.05
