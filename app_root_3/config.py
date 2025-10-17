"""
Global constants and configuration for CivicScan pipeline.
"""

TILE_SIZE = 1024
TILE_OVERLAP = 0.5               # 50%
YOLO_CONF = 0.25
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

# =============================================================================
# GPU BATCH PROCESSING CONFIGURATION (Phases 0-3a)
# =============================================================================

# Phase 0: Frame Extraction (Batched Disk I/O)
PHASE0_WRITE_BATCH_SIZE = 64    # Frames to buffer before parallel write (~200MB RAM) - INCREASED for g4dn.2xlarge

# Phase 1: YOLO Inference (GPU Batch Inference)
PHASE1_FRAME_BATCH_SIZE = 32    # Frames loaded simultaneously (~384MB RAM) - INCREASED for better throughput
PHASE1_TILE_BATCH_SIZE = 192     # Tiles processed through GPU per batch - INCREASED to 96 (3x) for 16GB GPU
PHASE1_AUTO_BATCH_SIZE = True   # Automatically adjust batch size based on GPU memory

# Phase 2: Polygon Cleanup (CPU Parallel Processing)
PHASE2_NUM_WORKERS = None       # Number of parallel workers (None = CPU count - 1 for dedicated instance)
PHASE2_MAX_WORKERS = 8          # Maximum workers (8 vCPUs on g4dn.2xlarge) - UPDATED for instance

# Phase 3a: Feature Extraction (SuperPoint GPU Batching)
PHASE3A_DETECTOR_AUTO = True         # Auto-select SuperPoint (GPU) or SIFT (CPU)
PHASE3A_FRAME_BATCH_SIZE = 6        # Frames in memory simultaneously (SuperPoint can handle larger batches) - tuned for g4dn.2xlarge
PHASE3A_SUPERPOINT_MAX_BATCH = 4     # Max images per SuperPoint forward pass - tuned for 4K on 16GB GPUs
PHASE3A_SUPERPOINT_MAX_KEYPOINTS = {
    1.0: 30000,
    0.75: 30000,
    0.6: 30000,
    0.5: 20000,
    0.4: 30000,
    0.35: 20000,
    0.25: 17000,
    "default": 10000,
}  # Per-scale SuperPoint caps to keep batch padding bounded
PHASE3A_FORCE_DETECTOR = None        # Override detector: "SUPERPOINT", "SIFT", or None (auto)

# =============================================================================

# Scale-relative visual parameters
POLYGON_BUFFER_FRAC = 0.0005     # fraction of min(width, height) for polygon adjacency
KEYPOINT_RADIUS_FRAC = 0.002     # fraction of min(width, height) for keypoint circles
POLYGON_THICKNESS_FRAC = 0.001   # fraction of min(width, height) for polygon outlines
FONT_SCALE_BASE = 0.5            # base font scale, adjusted by image size

# Scale-relative detection parameters
NMS_RADIUS_FRAC = 0.0005         # fraction of min(width, height) for NMS radius (very small for cracks)
MIN_FEATURES_PER_CELL = 5        # minimum keypoints per grid cell

# Multi-filter feature detection with parameter variants
# Each filter variant is a tuple: (base_filter_type, variant_name, parameters_dict)
FILTER_VARIANTS = [
    # Original (no variants)
    ("original", "default", {}),

    # Lines filter variants (Gabor wavelength and sigma variations)
    ("lines", "current", {"wavelength": 8, "sigma": 2}),
    ("lines", "tight", {"wavelength": 4, "sigma": 1.5}),  # Fine cracks
    ("lines", "wide", {"wavelength": 16, "sigma": 3}),    # Major cracks

    # Blobs filter variants (LoG scale variations)
    ("blobs", "current", {"scales": [1.0, 2.0, 4.0, 8.0]}),
    ("blobs", "small", {"scales": [0.5, 1.0, 2.0, 4.0]}),   # Small potholes
    ("blobs", "large", {"scales": [2.0, 4.0, 8.0, 16.0]}),  # Large defects

    # Sharpening filter variants (unsharp masking strength)
    ("sharpening", "light", {"alpha": 0.3}),
    ("sharpening", "medium", {"alpha": 0.8}),
    ("sharpening", "strong", {"alpha": 1.5}),

    # Black-hat filter variants (kernel size for different crack widths)
    ("blackhat", "thin", {"kernel_size": (3, 15)}),     # Thin cracks
    ("blackhat", "medium", {"kernel_size": (5, 20)}),   # Standard cracks
    ("blackhat", "thick", {"kernel_size": (7, 25)}),    # Wide cracks

    # Frangi vesselness filter variants (multi-scale tubular structure detection)
    ("frangi", "fine", {"sigmas": [0.5, 1.0, 1.5], "beta1": 0.5, "beta2": 15}),      # Small crack networks
    ("frangi", "medium", {"sigmas": [1.0, 2.0, 3.0], "beta1": 0.5, "beta2": 15}),    # Standard crack networks
    ("frangi", "coarse", {"sigmas": [2.0, 4.0, 6.0], "beta1": 0.5, "beta2": 15}),    # Large crack networks

    # Ridge detection filter variants (steerable Gaussian derivatives)
    ("ridge", "thin", {"sigma": 1.0, "ridge_width": 2}),      # Thin linear cracks
    ("ridge", "medium", {"sigma": 2.0, "ridge_width": 4}),    # Standard linear cracks
    ("ridge", "thick", {"sigma": 3.0, "ridge_width": 6}),     # Wide linear cracks

    # Coherence enhancement filter variants (linear structure continuity)
    ("coherence", "conservative", {"sigma": 1.0, "rho": 2.0}),    # Mild enhancement
    ("coherence", "aggressive", {"sigma": 2.0, "rho": 4.0}),      # Strong enhancement

    # White top-hat filter variants (bright linear feature detection)
    ("tophat", "small", {"kernel_size": (3, 9)}),      # Small bright features
    ("tophat", "large", {"kernel_size": (7, 21)}),     # Large bright features

    # CUDA-accelerated base filters (fast GPU-friendly primitives)
    ("gaussian", "soft", {"ksize": (3, 3), "sigma": 0.0}),             # Mild denoising
    ("gaussian", "medium", {"ksize": (5, 5), "sigma": 1.2}),           # Balanced denoising
    ("gaussian", "strong", {"ksize": (9, 9), "sigma": 2.0}),           # Aggressive smoothing
    ("sobel", "x", {"dx": 1, "dy": 0, "ksize": 3}),                    # Horizontal gradients
    ("sobel", "y", {"dx": 0, "dy": 1, "ksize": 3}),                    # Vertical gradients
    ("laplacian", "default", {"ksize": 3}),                            # Second derivative emphasis
    ("scharr", "x", {"dx": 1, "dy": 0}),                               # High-precision horizontal
    ("scharr", "y", {"dx": 0, "dy": 1}),                               # High-precision vertical
    ("median", "denoise", {"ksize": 3}),                               # Salt-and-pepper cleanup
    ("median", "strong", {"ksize": 5}),                                # Stronger median denoise
]

# Backward compatibility - keep original FILTER_TYPES for any legacy code
FILTER_TYPES = ["original", "lines", "blobs"]  # 3 filter types × 5 scales = 15 feature sets

# Localized motion vector RANSAC
LOCAL_RANSAC_CELL_SIZE_FRAC = 0.05      # 5% x 5% cells for local motion analysis
LOCAL_MOTION_ANGLE_THRESHOLD = 45       # degrees tolerance for motion direction
LOCAL_MOTION_MAGNITUDE_RATIO = 10.0     # very loose magnitude constraint (10x median)
LOCAL_RANSAC_MIN_VECTORS = 3            # minimum vectors per region

# Dense optical flow estimation (Phase 3.5)
DENSE_FLOW_PATCH_SIZE_FRAC = 0.075        # 7.5% x 7.5% patches (optimized for speed)
DENSE_FLOW_OVERLAP_FRAC = 0.25            # 25% overlap (optimized for speed)
DENSE_FLOW_SEARCH_RADIUS_FRAC = 0.10     # 10% search radius for matches
DENSE_FLOW_MIN_MATCHES = 5               # minimum matches per patch
DENSE_FLOW_AFFINE_THRESHOLD = 8          # upgrade to affine model threshold
SPARSE_GRID_SPACING_FRAC = 0.02          # 2% spacing for sparse grid (64px for 4K)

# Phase 3a/3b: Separated feature extraction and matching
KEYPOINT_FEATURES_DIR = "keypoint_features"

# Output directories
OUTPUT_DIRS = [
    "video_frames",
    "raw_detections",
    "cleaned_detections",
    "keypoint_features",  # Phase 3a: cached features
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

# Phase 5: Class-gated merging policy after strict class tracking in Phase 4
# "strict": only merge when both tracks have same non-unknown class_label
# "allow_unknown": allow merge if classes match OR either side is 'unknown'
PHASE5_CLASS_POLICY = "strict"

# Phase 6: Best frame selection parameters
PHASE6_EDGE_TOL_FRAC = 0.01                # 1% of frame dimension
PHASE6_AREA_WEIGHT = 0.3                   # Weight for normalized area
PHASE6_CONF_WEIGHT = 0.5                   # Weight for average confidence
PHASE6_EDGE_WEIGHT = 0.2                   # Weight for edge bonus (1 if not near edge, else 0)

# Phase 7: Best-frames video
PHASE7_SLOWDOWN_FACTOR = 10                # 10x slower (repeat frames this many times)
PHASE7_OUTPUT_NAME = "best_highlight_slow.mp4"

# Phase 6.5: Cross-class arbitration (winner-per-polygon on best frames)
ENABLE_CROSS_CLASS_ARBITRATION = True
ARBITRATION_MAX_BEST_FRAME_GAP = 30        # Only arbitrate if |fA - fB| <= 30
ARBITRATION_MIN_OVERLAP_PIXELS = 1         # Minimum overlapping pixels to consider a collision
ARBITRATION_TIE_BREAK = "prefer_pothole"   # Options: "prefer_crack", "prefer_pothole", "larger_area"

# Phase 8: Crack classification parameters (PCA + ribbon coverage)
CRACK_CLS_EIGEN_RATIO_THRESH = 4.0          # Min lambda_max / lambda_min to call linear
CRACK_CLS_LINE_COVERAGE_THRESH = 0.70       # Min polygon area covered by principal-axis ribbon
CRACK_CLS_LINE_WIDTH_FRAC = 0.0125          # Ribbon width as frac of min(H, W)
CRACK_CLS_HORIZONTAL_DEG_THRESH = 15.0      # |angle to horizontal| <= thresh -> transverse
CRACK_CLS_MIN_POLY_AREA = 50                # Ignore tiny polygons (pixels)
CRACK_CLS_EIGEN_RATIO_STRICT = 8.0          # Stricter ratio for longitudinal gating
CRACK_CLS_LINE_COVERAGE_STRICT = 0.80       # Stricter coverage for longitudinal gating
CRACK_CLS_RIBBON_SIGMA = 6.0                # Width multiplier on sqrt(lambda2) (approx 3 sigma each side)
CRACK_CLS_RIBBON_SIGMA_STRICT = 4.0         # Narrower ribbon for longitudinal gating
CRACK_CLS_MAX_RESIDUAL_FRAC = 0.20          # Max RMSE(line residual)/line length to still be linear
CRACK_CLS_MIN_LINE_LENGTH_FRAC = 0.01       # Min line length as frac of min(H,W) for residual normalization
CRACK_CLS_MIN_ELONGATION = 60.0             # Global minimum PCA ratio (lambda1/lambda2) to be considered linear

# Phase 8: Verbose visualization controls
CRACK_CLS_VERBOSE_OVERLAY = True            # Save an additional debug overlay with metrics
CRACK_CLS_DRAW_RIBBON = True                # Draw the oriented ribbon used for coverage
CRACK_CLS_DRAW_AXIS = True                  # Draw the principal axis line
CRACK_CLS_DRAW_METRICS = True               # Draw per-polygon metrics text
CRACK_CLS_OVERLAY_ALPHA = 0.25              # Alpha for ribbon fill
CRACK_CLS_AXIS_COLOR = (255, 255, 255)      # White axis
CRACK_CLS_RIBBON_COLOR = (0, 255, 255)      # Cyan ribbon fill

# Phase 8: Optional polygon splitting (separate bundled cracks)
CRACK_SPLIT_ENABLE = True                   # Try to split multi-modal polygons into sub-polygons
CRACK_SPLIT_MIN_CENTER_GAP_FRAC = 0.15      # Min gap between 1D k-means centers relative to line length
CRACK_SPLIT_MIN_PART_FRAC = 0.20            # Each child must have at least this fraction of parent area
CRACK_SPLIT_MAX_SAMPLE_PIXELS = 100000      # Cap the number of sampled pixels from the mask for projection
CRACK_SPLIT_OVERLAP = True                  # Allow children to overlap after ribbon-based expansion
CRACK_SPLIT_OVERLAP_POLICY = "keep_both"    # Options: "keep_both", "assign_higher_lambda"
CRACK_SPLIT_SAVE_CHILD_OVERLAYS = True      # Save per-child overlays when a split is accepted
CRACK_SPLIT_SUBTRACT_LINEAR = True          # If one child is linear, subtract its mask from the other
CRACK_SPLIT_MORPH_JOIN = True               # Morphologically close leftover to join fragments
CRACK_SPLIT_JOIN_KERNEL_PX = 5              # Kernel size in pixels for closing leftover
CRACK_SPLIT_BRIDGE_JOIN = True              # Connect leftover fragments by thin bridges between nearest points
CRACK_SPLIT_BRIDGE_WIDTH_PX = 3            # Bridge thickness in pixels
CRACK_SPLIT_BRIDGE_SAMPLE_STEP = 8          # Sample step along contours when searching closest points
CRACK_SPLIT_MAX_BRIDGES = 8                 # Max number of bridges to add

# Phase 8: Width profiling via perpendicular strips (linear cracks only)
CRACK_STRIP_COUNT = 10                      # Number of strips per polygon
CRACK_STRIP_THICKNESS_PX = 5                # Thickness along axis to average (px)
CRACK_STRIP_MAX_LENGTH_PX = 150             # Half-to-half length across the perpendicular (px total length)
CRACK_STRIP_HIST_BINS = 32                  # Histogram bins per strip
CRACK_STRIP_USE_CLAHE = False               # Apply CLAHE before sampling profiles
CRACK_STRIP_DEBUG_COLOR = (0, 255, 0)       # Color for strips on debug overlay (green)
CRACK_STRIP_WIDTH_COLOR = (0, 0, 255)       # Color for measured width segment (red)
CRACK_STRIP_OVERLAY_ALPHA = 0.4            # Alpha to blend red width segments with frame
CRACK_STRIP_MODE = "dense"                  # "random" or "dense"
CRACK_STRIP_STEP_PX = 1                     # Step along axis in pixels for dense mode
CRACK_STRIP_MAX_STRIPS = 1000               # Safety cap on number of strips per polygon
CRACK_STRIP_FILTER_BY_CENTER = False        # Keep only strips centered around s=0
CRACK_STRIP_REQUIRE_CENTER_CROSS = False    # Require measured width segment to cross center (s=0)
CRACK_STRIP_CENTER_TOL_PX = 5               # Max allowed offset of segment midpoint from center (pixels)
CRACK_STRIP_CENTER_TOL_FRAC = 0.10          # Or as fraction of half-strip length
CRACK_STRIP_DRAW_REJECTED = False           # If True, draw rejected strips with a different color
CRACK_STRIP_REJECTED_COLOR = (128, 128, 128)# Color for rejected strips
CRACK_STRIP_MIN_CROSS_FRAC = 0.10          # Min fraction of width segment crossing center to keep
CRACK_STRIP_REQUIRE_INSIDE = True          # Keep only strips whose measured red segment lies inside polygon
CRACK_STRIP_INSIDE_STEP_PX = 1             # Sampling step (px) along red segment for inside test
CRACK_STRIP_KEEP_SINGLE = True             # Keep only one connected red segment per strip
CRACK_STRIP_BOUNDARY_MARGIN_PX = 2         # Discard segments whose endpoints are within this px of polygon boundary along the strip
CRACK_STRIP_BOUNDARY_MARGIN_FRAC = 0.02    # Or as fraction of inside span along the strip
CRACK_STRIP_MIN_AXIS_DIFF_DEG = 20.0       # Discard strips whose direction is within this angle of PCA axis (too parallel)

# Phase 8: Alligator width measurement via distance transform normals
ALLIGATOR_STRIP_ENABLE = True              # Enable alligator width measurement
ALLIGATOR_DT_THRESH_FRAC = 0.2             # Keep DT maxima >= this fraction of DT max
ALLIGATOR_NMS_KERNEL = 5                   # Kernel size for non-maximum suppression (odd)
ALLIGATOR_MAX_STRIPS = 200                 # Cap on skeleton sample points per polygon
ALLIGATOR_MIN_SPACING_PX = 5               # Minimum spacing between selected DT maxima
ALLIGATOR_MIN_GRAD = 0.01                  # Minimum DT gradient magnitude to define a normal
# Morphological smoothing
PHASE8_MORPH_KERNEL_SIZE = 3                # Kernel size for morphological operations (open/close)
PHASE8_SMOOTH_CRACK_MASK = False            # If True, apply morph smoothing to crack mask (off = no smoothing)

# Pure pavement reference sampling
PHASE8_ENABLE_PAVEMENT_REFERENCE = True     # Sample pure pavement from polygon-free regions
PHASE8_PAVEMENT_SAMPLE_REGIONS = 4          # Number of regions to sample for pavement reference
PHASE8_PAVEMENT_PATCHES_PER_REGION = 20     # Number of patches to sample per region
PHASE8_MIN_PAVEMENT_REGION_SIZE = 100       # Minimum size for pavement sampling regions (pixels)

# Phase 8: Segmentation overlay (mini_crack_seg)
PHASE8_SEG_MODEL_PATH = "app_root_3/mini_crack_seg.pt"  # Path to segmentation model (.pt)
PHASE8_SEG_THRESHOLD = 0.5                    # Threshold for binary mask if 1-channel output
PHASE8_SEG_DEVICE = "cpu"                     # Device for inference: "cpu" or "cuda"
PHASE8_SEG_TILE_SIZE = 640                    # Square tile size for YOLOv8n
PHASE8_SEG_TILE_OVERLAP = 0                   # Overlap in pixels between tiles (0 = none)
PHASE8_SEG_TILE_OVERLAP_FRAC = 0.0            # Preferred: overlap as fraction of frame min(H,W)
PHASE8_SEG_OVERLAY_ALPHA = 0.4                # Alpha for predicted mask overlay
PHASE8_SAVE_TILE_OVERLAYS = True              # Save per-tile overlay images for debugging
PHASE8_SEG_VERBOSE = True                     # Enable verbose logs from Ultralytics model

# Phase 8: Crack Measurement (orientation/type)
PHASE8_CLASSIFY_ELONGATION_THRESH = 2.0       # BBox elongation threshold to consider linear
PHASE8_CLASSIFY_LINEARITY_RATIO_THRESH = 5.0  # PCA variance ratio (lambda1/lambda2) to consider linear
PHASE8_LONGITUDINAL_ANGLE_THRESH_DEG = 30.0   # Angle to vertical <= this => longitudinal
PHASE8_MIN_POLYGON_POINTS = 5                 # Minimum polygon points to consider
PHASE8_MEASUREMENT_ENABLE_OVERLAY = True      # Save overlays with principal axis and label
PHASE8_STRICT_LINEARITY_RATIO_THRESH = 10.0   # Strict gate: lambda1/lambda2 >= this
PHASE8_STRICT_LINEARITY_R2_THRESH = 0.90      # Strict gate: lam1/(lam1+lam2) >= this
PHASE8_STRICT_ELONGATION_THRESH = 3.0         # Strict gate: axis elongation (L/W) >= this
PHASE8_TRANSVERSAL_ANGLE_THRESH_DEG = 20.0    # Angle to horizontal <= this => transversal

# Robust linear fit (residual-based) with outlier rejection
PHASE8_RANSAC_ENABLE = True                   # Use RANSAC if sklearn is available; fallback to PCA otherwise
PHASE8_EDGE_SAMPLE_STEP_PX = 2                # Sample polygon edges every N pixels for fitting
PHASE8_RESIDUAL_ORTH_THRESH_PX = 3.0          # Max orthogonal distance (px) to count as inlier
PHASE8_MIN_INLIER_RATIO = 0.7                 # Min fraction of inliers to accept a line
PHASE8_MAX_RMSE_INLIERS_PX = 3.0              # Max RMSE over inliers (px) to accept a line

# Overlay detail for Phase 8 measurement
PHASE8_MEASUREMENT_DRAW_POINTS = True         # Draw inlier (green) and outlier (red) points
PHASE8_MEASUREMENT_POINT_RADIUS = 2           # Radius (px) for point markers

# Conservative trimming controls
PHASE8_MAX_SHRINK_FRACTION = 0.2            # Max allowed polygon area reduction (e.g., 0.2 = at most 20% smaller)

# Far-field improvements (denser sampling near top of image)
PHASE8_TOP_HEAVY_SAMPLING = True            # Enable denser vertical sampling near top of frame
PHASE8_TOP_REGION_FRAC = 0.3                # Top region fraction of image height for dense sampling
PHASE8_TOP_ROW_STEP = 1                     # Row step (in pixels) within the top region when dense sampling is enabled
