"""Configuration constants and settings."""

# Image processing
DEFAULT_IMAGE_SIZE = (512, 512)
DEFAULT_BLUR_KERNEL = (5, 5)
DEFAULT_BLUR_SIGMA = 1.0

# Puzzle piece detection
MIN_PIECE_AREA = 100
MAX_PIECE_AREA = 100000
MIN_PIECE_ASPECT_RATIO = 0.3
MAX_PIECE_ASPECT_RATIO = 3.0

# Synthetic puzzle generation (MVP)
DEFAULT_GRID_SIZE = (5, 5)
DEFAULT_PIECE_SIZE = 50
DEFAULT_BACKGROUND_COLOR = (255, 255, 255)  # White

# Feature matching
MATCH_THRESHOLD = 0.5
EDGE_SIMILARITY_WEIGHT = 0.6
SHAPE_SIMILARITY_WEIGHT = 0.4

# Feature extraction
num_hu_moments = 7
edge_histogram_bins = 36
