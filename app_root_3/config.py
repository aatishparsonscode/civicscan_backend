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

# Dense optical flow estimation (Phase 3.5)
DENSE_FLOW_PATCH_SIZE_FRAC = 0.075       # 7.5% x 7.5% patches
DENSE_FLOW_OVERLAP_FRAC = 0.5            # 50% overlap between patches
DENSE_FLOW_SEARCH_RADIUS_FRAC = 0.10     # 10% search radius for matches
DENSE_FLOW_MIN_MATCHES = 5               # minimum matches per patch
DENSE_FLOW_AFFINE_THRESHOLD = 8          # upgrade to affine model threshold
SPARSE_GRID_SPACING_FRAC = 0.02          # 2% spacing for sparse grid (64px for 4K)

# Output directories
OUTPUT_DIRS = [
    "video_frames",
    "raw_detections",
    "cleaned_detections",
    "keypoint_traces",
    "keypoint_traces/pairs",
    "keypoint_traces/stats",
    "keypoint_traces/scales",
    "keypoint_traces/dense_flow",
    "tracks"
]

# Feature detection limits per scale
FEATURE_LIMITS = {
    1.0: 4000,
    0.75: 3500,
    0.5: 3000,
    0.25: 2000,
    0.125: 1000,
    0.0625: 500
}

# Bipartite matching weights
MATCHING_ALPHA = 1.0    # keypoint count weight
MATCHING_BETA = 10.0    # IoU weight

# Pixel-based polygon association tracking
MIN_SHARED_PIXELS_PERCENTAGE = 0.05    # 5% of source polygon
MIN_FRAME_AREA_PERCENTAGE = 0.0001     # 0.01% of frame area

# Enhanced visualization parameters
TRACK_COLOR_ALPHA = 0.6                # Transparency for track polygons
OVERLAP_HIGHLIGHT_COLOR = (0, 255, 255)  # Bright cyan for overlapping pixels
GHOST_POLYGON_ALPHA = 0.3              # Transparency for previous frame polygons
SHOW_PIXEL_VECTORS = True              # Whether to show dense flow vectors
VECTOR_SUBSAMPLE_RATE = 0.01           # Show 1% of flow vectors for clarity
TIMELINE_HEIGHT = 150                  # Height per frame in timeline visualizations

# Regional motion interpolation parameters
REGIONAL_GRID_SIZE = 3                 # 3x3 grid for regional motion analysis
REGIONAL_SAME_WEIGHT = 1.0             # Weight for patches in same region
REGIONAL_ADJACENT_WEIGHT = 0.5         # Weight for patches in adjacent regions
REGIONAL_DISTANT_WEIGHT = 0.1          # Weight for patches in distant regions (noise cancellation)
REGIONAL_MIN_PATCHES = 1               # Minimum patches required for interpolation

# Pixel overlap tracking parameters (no minimum thresholds)
RECORD_ALL_PIXEL_OVERLAPS = True       # Record any pixel overlap (no minimum thresholds)
POST_FILTER_STRATEGY = "all"           # Options: "all", "highest_percentage", "highest_absolute"

# Dense flow quality filtering
USE_INLIERS_ONLY_FOR_DENSE_FLOW = False  # Filter out homography outliers in dense flow processing

# Phase 5: Track merging parameters
MAX_MERGE_GAP_FRAMES = 10               # Maximum frame gap for track merging
MIN_OVERLAP_PIXELS_FOR_MERGE = 1        # Minimum pixel overlap required for merge
ENABLE_TRACK_MERGING = True             # Enable/disable track merging
MERGE_PROVENANCE_LOGGING = True         # Log detailed merge history

# Phase 5: Overlapping track merging parameters
ENABLE_OVERLAPPING_TRACK_MERGING = True  # Enable merging of temporally overlapping tracks
MIN_OVERLAP_FRAMES_FOR_SPATIAL_MERGE = 2 # Minimum overlapping frames to consider spatial merging
MIN_SPATIAL_CONTINUITY_THRESHOLD = 0.3   # Minimum spatial continuity score for overlap merge
MAX_SPATIAL_MERGE_FRAME_SPAN = 5         # Maximum frame span to analyze for spatial continuity

# Phase 5: GAP merging stricter policy
# Require successful chained flow across intermediate frames when bridging gaps
REQUIRE_CHAINED_FLOW_FOR_GAP = True
# Additionally require a minimum overlap ratio relative to target pixels in B (loosened)
MIN_OVERLAP_RATIO_FOR_MERGE = 0.001       # 0.1% of B's pixels

# Phase 5: Do not recompute keypoints; only use cached pairs/flows
NO_RECOMPUTE_KEYPOINTS_IN_PHASE5 = True

# Phase 5: Pixel mapping subsampling
# Subsample A's polygon pixels to this fraction of the total frame pixels (0.5% default)
FLOW_PIXEL_SUBSAMPLE_FRAC = 0.005

# Phase 5: ROI for densification/mapping (bbox area multiplier)
# Expand bbox area by this factor (side scale = sqrt(factor))
ROI_AREA_MULTIPLIER = 3.0
# Cap ROI area as a fraction of full frame area (fallback to full frame if exceeded)
ROI_MAX_AREA_FRAC = 0.8
# Minimum ROI size in pixels for width/height
ROI_MIN_SIZE = 64

# Phase 5: Low-signal step filtering (to drop occluded/non-moving hops)
# If all of these are below thresholds, treat the hop as unusable and drop the permutation
FLOW_MIN_NZ_RATIO = 0.1          # at least 10% of sampled pixels must have non-zero flow
FLOW_MIN_MED_FLOW_MAG = 0.1      # median |flow| per hop must be >= 0.1 px
FLOW_MIN_CENTROID_SHIFT = 0.1    # centroid must move by >= 0.1 px per hop

# Phase 5 (Second Pass): Global projection merge
ENABLE_GLOBAL_PROJECTION_MERGE = True      # Enable/disable second-pass projection merge
MAX_AGGREGATION_SPAN = 5                   # Frames +/- around reference to aggregate
OCCUPANCY_DECAY_ALPHA = 0.3                # Optional temporal decay (not used for binary IoU)
MIN_GLOBAL_IOU = 0.10                      # IoU threshold to merge based on global projection
MIN_GLOBAL_COVERAGE = 0.30                 # Coverage threshold (min of A,B) to merge
PROJECTION_VIZ = True                      # Save projection visuals into tracks_post_merge_2

# Phase 6: Best frame selection parameters
PHASE6_EDGE_TOL_FRAC = 0.01                # 1% of frame dimension
PHASE6_AREA_WEIGHT = 0.3                   # Weight for normalized area
PHASE6_CONF_WEIGHT = 0.5                   # Weight for average confidence
PHASE6_EDGE_WEIGHT = 0.2                   # Weight for edge bonus (1 if not near edge, else 0)

# Phase 7: Best-frames video
PHASE7_SLOWDOWN_FACTOR = 10                # 10x slower (repeat frames this many times)
PHASE7_OUTPUT_NAME = "best_highlight_slow.mp4"
