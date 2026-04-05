# Corner Detection Methods Usage Guide

The `PieceDetector` now supports three corner detection methods, giving you flexibility to choose the approach that best fits your puzzle piece images.

## Quick Start

### 1. Minimum-Area Rectangle (Default)
```python
from mandorlo.detection.piece_detector import PieceDetector
import cv2

image = cv2.imread("puzzle.png", cv2.IMREAD_COLOR)
detector = PieceDetector(min_area=500)  # Default method
result = detector.detect(image)

for piece in result.pieces:
    print(piece.corners)  # 4 corners per piece
```

### 2. Angle-Based Corner Detection
```python
# Detects sharp angles in the contour
detector = PieceDetector(
    min_area=500,
    corner_method="angle",
    corner_kwargs={
        "k": 5,  # Neighborhood size
        "angle_threshold": 60.0,  # Max angle for corner (degrees)
        "smooth_window": 0,  # Contour smoothing (0=none)
    },
)
result = detector.detect(image)
```

**Best for:**
- Finding actual corner locations with sharp angles
- Pieces with non-rectangular shapes
- When you need adaptive corner detection

**Tuning tips:**
- Increase `k` for contours with gradual curves
- Decrease `angle_threshold` for stricter corner detection
- Use `smooth_window` (3-5) for noisy contours

### 3. Polygon Approximation
```python
# Simplifies contour using Douglas-Peucker algorithm
detector = PieceDetector(
    min_area=500,
    corner_method="approx",
    corner_kwargs={"eps_ratio": 0.02},  # Approximation accuracy (0.01-0.05 typical)
)
result = detector.detect(image)
```

**Best for:**
- Fast approximation of corner-like features
- Efficient contour simplification
- General-purpose corner approximation

**Tuning tips:**
- Decrease `eps_ratio` for more detailed approximation
- Increase `eps_ratio` for more aggressive simplification
- Typical range: 0.01-0.05

## Method Comparison

| Method | Speed | Accuracy | Best For | Robustness |
|--------|-------|----------|----------|------------|
| angle | Slow | High | Sharp corners, shapes | Medium |
| approx | Fast | Medium | General use | High |

## CLI Usage

All three methods are available through the CLI. Use with piece detection:

```bash
# Default (approx)
mandorlo puzzle.png

# Angle-based (not exposed in current CLI, use Python API)
# Can be added if needed

# Approx_poly (not exposed in current CLI, use Python API)
# Can be added if needed
```

## Advanced Usage

### Comparing Methods
```python
from mandorlo.detection.piece_detector import PieceDetector
import cv2

image = cv2.imread("puzzle.png", cv2.IMREAD_COLOR)

methods = {"angle": {"k": 5, "angle_threshold": 60.0}, "approx": {"eps_ratio": 0.02}}

for method_name, kwargs in methods.items():
    detector = PieceDetector(
        min_area=500, corner_method=method_name, corner_kwargs=kwargs
    )
    result = detector.detect(image)
    print(f"{method_name}: detected {len(result.pieces)} pieces")

    # Check corner quality
    for piece in result.pieces:
        corners = piece.corners
        # Analyze corners as needed
```

### Angle-Based with Smoothing
```python
# For noisy contours, apply smoothing
detector = PieceDetector(
    min_area=500,
    corner_method="angle",
    corner_kwargs={
        "k": 5,
        "angle_threshold": 75.0,  # More lenient for smooth contours
        "smooth_window": 5,  # Apply Gaussian smoothing
    },
)
result = detector.detect(image)
```

### Parameter Search
```python
# Find optimal parameters for your images
import cv2
from mandorlo.detection.piece_detector import PieceDetector

image = cv2.imread("puzzle.png", cv2.IMREAD_COLOR)

# Try different angle thresholds
for threshold in [45, 60, 75, 90]:
    detector = PieceDetector(
        min_area=500,
        corner_method="angle",
        corner_kwargs={"angle_threshold": threshold},
    )
    result = detector.detect(image)
    print(f"Threshold {threshold}: {len(result.pieces)} pieces")

# Try different approximation ratios
for ratio in [0.01, 0.02, 0.03, 0.05]:
    detector = PieceDetector(
        min_area=500, corner_method="approx", corner_kwargs={"eps_ratio": ratio}
    )
    result = detector.detect(image)
    print(f"Eps ratio {ratio}: {len(result.pieces)} pieces")
```

## Visualization with Different Methods

```python
from mandorlo.detection.piece_detector import PieceDetector
from mandorlo.visualization.piece_plotter import PiecePlotter
import cv2
import matplotlib.pyplot as plt

image = cv2.imread("puzzle.png", cv2.IMREAD_COLOR)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
methods = [
    ("angle", {"k": 5, "angle_threshold": 60.0}),
    ("approx", {"eps_ratio": 0.02}),
]

for ax, (method_name, kwargs) in zip(axes, methods):
    detector = PieceDetector(
        min_area=500, corner_method=method_name, corner_kwargs=kwargs
    )
    result = detector.detect(image)

    plotter = PiecePlotter()
    vis = plotter.render_detection(
        image, result, show_corners=True, show_corner_indices=True, fill_alpha=0.3
    )

    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{method_name}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("corner_comparison.png")
plt.show()
```

## Troubleshooting

### Angle-based method returns fewer than 6 pieces
- Try increasing `angle_threshold` (e.g., 75, 90)
- Try smaller neighborhood `k` (e.g., 3, 4)
- Apply smoothing with `smooth_window=3`

### Approx method returns corners in odd positions
- Try different `eps_ratio` values (smaller = more detail)

### All methods return same corners
- This is expected for rectangular pieces
- Different methods shine with more complex shapes

## Performance Recommendations

- **Accuracy important**: Use `angle` with tuned parameters
- **Efficiency important**: Use `approx` with appropriate epsilon

## Implementation Details

All three methods ensure:
- Exactly 4 corners returned per piece
- Corners ordered clockwise (top-left, top-right, bottom-right, bottom-left)
- Integration with existing `Piece` dataclass (`corners` field)
