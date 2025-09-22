"""
Global constants and configuration for CivicScan pipeline.
"""

TILE_SIZE = 1024
TILE_OVERLAP = 0.5               # 50%
YOLO_CONF = 0.5
NEAR_TOL_FRAC = 0.01             # 1% of min(H, W)
DISCARD_TOP_FRAC = 0.40          # top 40% of image
MIN_AREA_FRAC_LARGEST = 0.10     # 10% of largest polygon per-frame
MIN_AREA_FRAC_FRAME = 0.0005     # 0.05% of total frame area (much more reasonable for cracks)
MORPH_KERNEL_FRAC = 0.002        # fraction of min(width, height), minimum 3x3
GRID_CELL_FRAC = 0.05            # 5% x 5% cells at 100% scale
MIN_PAIRS_PER_CELL = 3
SCALES = [1.0, 0.75, 0.5, 0.25, 0.125, 0.0625]
LOWE_RATIO = 0.85
RANSAC_REPROJ_THRESH_FRAC = 0.035  # fraction of min(width, height)
RANSAC_CONFIDENCE = 0.995
ALLOW_GAP_FRAMES = 0             # strict pairwise chaining per spec

# Scale-relative visual parameters
POLYGON_BUFFER_FRAC = 0.0005     # fraction of min(width, height) for polygon adjacency
KEYPOINT_RADIUS_FRAC = 0.002     # fraction of min(width, height) for keypoint circles
POLYGON_THICKNESS_FRAC = 0.001   # fraction of min(width, height) for polygon outlines
FONT_SCALE_BASE = 0.5            # base font scale, adjusted by image size

# Scale-relative detection parameters
NMS_RADIUS_FRAC = 0.0005         # fraction of min(width, height) for NMS radius (very small for cracks)
MIN_FEATURES_PER_CELL = 5        # minimum keypoints per grid cell

# Multi-filter feature detection
FILTER_TYPES = ["original", "lines", "blobs"]  # 3 filter types × 5 scales = 15 feature sets

# Localized motion vector RANSAC
LOCAL_RANSAC_CELL_SIZE_FRAC = 0.05      # 5% x 5% cells for local motion analysis
LOCAL_MOTION_ANGLE_THRESHOLD = 45       # degrees tolerance for motion direction
LOCAL_MOTION_MAGNITUDE_RATIO = 10.0     # very loose magnitude constraint (10x median)
LOCAL_RANSAC_MIN_VECTORS = 3            # minimum vectors per region

# Output directories
OUTPUT_DIRS = [
    "video_frames",
    "raw_detections",
    "cleaned_detections",
    "keypoint_traces",
    "keypoint_traces/pairs",
    "keypoint_traces/stats",
    "keypoint_traces/scales",
    "tracks"
]

# Feature detection limits per scale
FEATURE_LIMITS = {
    1.0: 4000,
    0.5: 3000,
    0.25: 2000,
    0.125: 1000,
    0.0625: 500
}

# Bipartite matching weights
MATCHING_ALPHA = 1.0    # keypoint count weight
MATCHING_BETA = 10.0    # IoU weight