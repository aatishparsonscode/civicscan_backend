"""
Phase 3: Multi-scale keypoint detection and pairwise matching.
"""
import cv2
import numpy as np
import os
from typing import List, Dict, Any, Tuple, Optional
import logging
import math
import torch

try:
    from lightglue import SuperPoint
    _HAS_LIGHTGLUE = True
except Exception:  # noqa: BLE001
    SuperPoint = None  # type: ignore
    _HAS_LIGHTGLUE = False

SUPERPOINT_SENTINEL_VALUE = -1.0

if _HAS_LIGHTGLUE:
    try:
        import lightglue.superpoint as _lightglue_superpoint

        if not getattr(_lightglue_superpoint, "_civicscan_padding_enabled", False):
            _ORIGINAL_TOP_K = _lightglue_superpoint.top_k_keypoints

            def _top_k_with_padding(keypoints: torch.Tensor, scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
                kp, sc = _ORIGINAL_TOP_K(keypoints, scores, k)
                if k is None or k <= 0:
                    return kp, sc

                target = int(k)
                if kp.shape[0] >= target:
                    return kp, sc

                pad = target - kp.shape[0]
                if pad <= 0:
                    return kp, sc

                coord_pad = kp.new_full((pad, kp.shape[1]), SUPERPOINT_SENTINEL_VALUE)
                score_pad = sc.new_full((pad,), SUPERPOINT_SENTINEL_VALUE)
                kp = torch.cat([kp, coord_pad], dim=0)
                sc = torch.cat([sc, score_pad], dim=0)
                return kp, sc

            _lightglue_superpoint.top_k_keypoints = _top_k_with_padding  # type: ignore[assignment]
            _lightglue_superpoint._civicscan_padding_enabled = True
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).debug(
            "Unable to patch SuperPoint top_k_keypoints for padding fallback",
            exc_info=True,
        )


from config import (
    SCALES, LOWE_RATIO, RANSAC_CONFIDENCE,
    GRID_CELL_FRAC, FEATURE_LIMITS, MIN_FEATURES_PER_CELL, FILTER_VARIANTS,
    LOCAL_RANSAC_CELL_SIZE_FRAC, LOCAL_MOTION_ANGLE_THRESHOLD,
    LOCAL_MOTION_MAGNITUDE_RATIO, LOCAL_RANSAC_MIN_VECTORS,
    PHASE3A_SUPERPOINT_MAX_KEYPOINTS,
)
from schemas import (
    KeypointMatch, TransformModel, GridCell, GridCoverage, KeypointPair,
    ImageSize, save_json
)
from utils import (
    draw_keypoint_overlay,
    get_ransac_threshold,
    get_nms_radius,
    ensure_spatial_distribution,
    apply_image_filter_variant,
    apply_image_filter_variant_gpu,
    get_filter_variant_suffix,
    should_save_debug_outputs,
)

logger = logging.getLogger(__name__)


GPU_OPTIMIZED_SCALES = [1.0, 0.6, 0.35]
GPU_FILTER_VARIANT_KEYS = {
    ("original", "default"),
    ("tophat", "small"),
    ("gaussian", "strong"),
    ("sobel", "x"),
    ("sobel", "y"),
    ("laplacian", "default"),
    ("median", "denoise"),
    ("median", "strong"),
}


class MultiScaleKeypointMatcher:
    """Multi-scale keypoint detection and matching."""

    def __init__(self, detector_type: str = "SIFT", use_cuda: bool = False):
        """
        Initialize keypoint detector.

        Args:
            detector_type: Type of detector ("SIFT", "AKAZE", "ORB")
        """
        self.detector_type = detector_type
        self.matcher: cv2.BFMatcher
        self.detector = None
        self.cuda_detector = None
        self.cuda_stream = None
        self.cuda_enabled = False
        self.cuda_matcher = None
        self.matcher_norm = cv2.NORM_L2
        self.device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
        self.superpoint = None
        self.superpoint_models: Dict[float, "SuperPoint"] = {}
        self.superpoint_cap_config: Dict[float, int] = {}
        self.superpoint_base_size = 5.5  # Approximate median SIFT keypoint size at 100% scale
        self.superpoint_min_size = 2.0   # Matches the smallest SIFT keypoints observed across scales
        self.scales: List[float] = list(SCALES)
        self.filter_variants = list(FILTER_VARIANTS)
        self.filter_variant_keys: List[str] = self._compute_filter_keys(self.filter_variants)

        if detector_type == "SIFT":
            self.detector = cv2.SIFT_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            self.matcher_norm = cv2.NORM_L2

            cuda_available = bool(
                use_cuda and
                hasattr(cv2, "cuda") and
                hasattr(cv2.cuda, "getCudaEnabledDeviceCount") and
                cv2.cuda.getCudaEnabledDeviceCount() > 0 and
                hasattr(cv2.cuda, "SIFT_create")
            )

            if cuda_available:
                try:
                    self.cuda_detector = cv2.cuda.SIFT_create()
                    self.cuda_stream = cv2.cuda.Stream()
                    self.cuda_enabled = True
                    self.cuda_matcher = cv2.cuda.DescriptorMatcher_createBFMatcher(cv2.NORM_L2)
                    logger.info("Initialized CUDA-accelerated SIFT detector")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to initialize CUDA SIFT; falling back to CPU: %s", exc)
                    self.cuda_detector = None
                    self.cuda_stream = None
                    self.cuda_enabled = False
        elif detector_type == "AKAZE":
            self.detector = cv2.AKAZE_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            self.matcher_norm = cv2.NORM_HAMMING
        elif detector_type == "ORB":
            self.detector = cv2.ORB_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            self.matcher_norm = cv2.NORM_HAMMING
        elif detector_type == "SUPERPOINT":
            if not _HAS_LIGHTGLUE:
                raise RuntimeError("LightGlue is required for SUPERPOINT keypoint detection. Install lightglue to continue.")
            if self.device.type == "cpu" and use_cuda:
                logger.warning("CUDA requested for SUPERPOINT but torch.cuda.is_available() is False; falling back to CPU")
            # Initialize SuperPoint with refinement for sub-pixel accuracy
            # Looser parameters for more keypoints, like SIFT
            self.superpoint_cap_config = self._normalize_superpoint_caps(PHASE3A_SUPERPOINT_MAX_KEYPOINTS)
            # Pre-create default SuperPoint model
            default_cap = self._get_superpoint_cap(1.0)
            self.superpoint = self._create_superpoint_model(default_cap)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
            # Set cuda_enabled flag for accurate logging
            if self.device.type == "cuda":
                self.cuda_enabled = True
                if hasattr(cv2, "cuda"):
                    try:
                        self.cuda_matcher = cv2.cuda.DescriptorMatcher_createBFMatcher(cv2.NORM_L2)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Failed to initialize CUDA BFMatcher; continuing with CPU matcher: %s", exc)
            logger.info(
                "Initialized SuperPoint with sub-pixel refinement on %s (default max_keypoints=%d)",
                self.device,
                default_cap,
            )
        else:
            raise ValueError(f"Unsupported detector type: {detector_type}")

        logger.info(
            "Initialized %s keypoint detector (cuda_enabled=%s)",
            detector_type,
            self.cuda_enabled,
        )

        self._apply_feature_budget()

    def _detect_and_compute(self, image: np.ndarray, gpu_image: Optional["cv2.cuda_GpuMat"] = None) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray]]:
        if self.cuda_enabled and self.cuda_detector is not None and self.cuda_stream is not None:
            try:
                if gpu_image is None:
                    gpu_img = cv2.cuda_GpuMat()
                    gpu_img.upload(image)
                else:
                    gpu_img = gpu_image
                keypoints_gpu, descriptors_gpu = self.cuda_detector.detectAndComputeAsync(
                    gpu_img, None, stream=self.cuda_stream
                )
                self.cuda_stream.waitForCompletion()
                keypoints = self.cuda_detector.convert(keypoints_gpu)
                descriptors = descriptors_gpu.download() if descriptors_gpu is not None else None
                return keypoints, descriptors
            except Exception as exc:  # noqa: BLE001
                logger.warning("CUDA detectAndCompute failed; disabling CUDA path: %s", exc)
                self.cuda_enabled = False

        keypoints, descriptors = self.detector.detectAndCompute(image, None)
        return keypoints, descriptors

    def _normalize_superpoint_caps(self, config: Any) -> Dict[Any, int]:
        caps: Dict[Any, int] = {}
        if isinstance(config, dict):
            for key, value in config.items():
                try:
                    cap_value = int(value)
                except (TypeError, ValueError):
                    continue
                if isinstance(key, str) and key.lower() == "default":
                    caps["default"] = cap_value
                else:
                    try:
                        caps[float(key)] = cap_value
                    except (TypeError, ValueError):
                        continue
        else:
            try:
                caps["default"] = int(config)
            except (TypeError, ValueError):
                caps["default"] = 20000

        if "default" not in caps and caps:
            caps["default"] = max(int(v) for v in caps.values())
        elif "default" not in caps:
            caps["default"] = 20000

        return caps

    def _get_superpoint_cap(self, scale: float) -> int:
        if not self.superpoint_cap_config:
            return 20000

        cap = self.superpoint_cap_config.get(scale)
        if cap is not None:
            return int(cap)

        return int(self.superpoint_cap_config.get("default", 20000))

    def _create_superpoint_model(self, cap: int) -> "SuperPoint":
        if not _HAS_LIGHTGLUE:
            raise RuntimeError("SuperPoint unavailable; LightGlue not installed")

        max_sp_keypoints = max(256, int(cap))
        model = SuperPoint(
            max_num_keypoints=max_sp_keypoints,
            nms_radius=2,
            detection_threshold=0.001,
            remove_borders=2,
            force_num_keypoints=True,
        ).to(self.device)
        model.eval()
        self.superpoint_models[float(max_sp_keypoints)] = model
        return model

    def _get_superpoint_model_for_scale(self, scale: float) -> "SuperPoint":
        cap = self._get_superpoint_cap(scale)
        model_key = float(max(256, int(cap)))
        model = self.superpoint_models.get(model_key)
        if model is None:
            model = self._create_superpoint_model(cap)
            logger.info(
                "Created SuperPoint model for scale %.3f with max_keypoints=%d",
                scale,
                max(256, int(cap)),
            )
        return model

    def _compute_descriptors(self, image: np.ndarray, keypoints: List[cv2.KeyPoint],
                              gpu_image: Optional["cv2.cuda_GpuMat"] = None) -> np.ndarray:
        if not keypoints:
            return np.array([])

        if self.cuda_enabled and self.cuda_detector is not None and self.cuda_stream is not None:
            try:
                gpu_img = gpu_image
                if gpu_img is None:
                    gpu_img = cv2.cuda_GpuMat()
                    gpu_img.upload(image)

                descriptors_gpu = cv2.cuda_GpuMat()
                self.cuda_detector.computeAsync(gpu_img, keypoints, descriptors_gpu, stream=self.cuda_stream)
                self.cuda_stream.waitForCompletion()
                descriptors = descriptors_gpu.download()
                return descriptors.astype(np.float32, copy=False)
            except Exception as exc:  # noqa: BLE001
                logger.warning("CUDA computeAsync failed; falling back to CPU descriptor computation: %s", exc)

        if self.detector is None:
            return np.array([])

        _, descriptors = self.detector.compute(image, keypoints)
        if descriptors is None:
            return np.array([])
        return descriptors.astype(np.float32, copy=False)

    @staticmethod
    def _filter_superpoint_padding(
        keypoints: np.ndarray,
        scores: np.ndarray,
        descriptors: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        if keypoints.size == 0:
            return keypoints, scores, descriptors

        valid_mask = (scores >= 0) & np.all(keypoints >= 0, axis=1)
        if not np.any(valid_mask):
            return keypoints[:0], scores[:0], descriptors[:0] if descriptors is not None else None

        filtered_kp = keypoints[valid_mask]
        filtered_scores = scores[valid_mask]
        filtered_desc = descriptors[valid_mask] if descriptors is not None else None
        return filtered_kp, filtered_scores, filtered_desc

    def _superpoint_detect_batch(
        self,
        superpoint_model: "SuperPoint",
        images: List[np.ndarray],
        scale_factor: float = 1.0,
    ) -> List[Tuple[List[cv2.KeyPoint], Optional[np.ndarray], Optional[np.ndarray]]]:
        """
        Batch SuperPoint detection - process multiple images in single forward pass.

        Args:
            images: List of grayscale images (all same size)
            scale_factor: Scale factor for keypoint size

        Returns:
            List of (keypoints, scores, descriptors) tuples, one per image
        """
        if superpoint_model is None:
            return [([], None, None) for _ in images]

        if not images:
            return []

        # Convert all images to tensors and stack into batch
        tensors = []
        for image in images:
            if image.dtype != np.float32:
                img_np = image.astype(np.float32)
            else:
                img_np = image

            tensor = torch.from_numpy(img_np).unsqueeze(0) / 255.0  # [1, H, W]
            tensors.append(tensor)

        # Stack into batch tensor [B, 1, H, W]
        batch_tensor = torch.stack(tensors, dim=0).to(self.device)

        # Single SuperPoint forward pass for entire batch!
        with torch.no_grad():
            output = superpoint_model({"image": batch_tensor})

        # Unbatch results - SuperPoint returns list of tensors, one per batch item
        results = []
        for i in range(len(images)):
            keypoints = output["keypoints"][i]
            scores = output["keypoint_scores"][i]
            descriptors = output["descriptors"][i]

            if keypoints.numel() == 0:
                results.append(([], None, None))
                continue

            # Convert tensors to numpy
            keypoints_np = keypoints.detach().cpu().numpy()
            scores_np = scores.detach().cpu().numpy().astype(np.float32, copy=False)

            descriptors_tensor = descriptors.detach()
            if descriptors_tensor.device.type != "cpu":
                descriptors_tensor = descriptors_tensor.cpu()

            # Handle descriptor shape alignment (same as single-image version)
            if descriptors_tensor.ndim > 2:
                descriptors_tensor = descriptors_tensor.reshape(descriptors_tensor.shape[0], -1)

            if descriptors_tensor.shape[0] == keypoints_np.shape[0]:
                aligned_descriptors = descriptors_tensor
            elif descriptors_tensor.shape[1] == keypoints_np.shape[0]:
                aligned_descriptors = descriptors_tensor.transpose(0, 1)
            else:
                total_elements = descriptors_tensor.numel()
                num_keypoints = keypoints_np.shape[0]
                if num_keypoints > 0 and total_elements % num_keypoints == 0:
                    aligned_descriptors = descriptors_tensor.reshape(num_keypoints, total_elements // num_keypoints)
                else:
                    logger.warning(f"Batch image {i}: descriptor shape mismatch")
                    results.append(([], None, None))
                    continue

            descriptors_np = aligned_descriptors.contiguous().numpy().astype(np.float32, copy=False)

            keypoints_np, scores_np, descriptors_np = self._filter_superpoint_padding(
                keypoints_np, scores_np, descriptors_np
            )
            if keypoints_np.size == 0:
                results.append(([], None, None))
                continue

            # Convert to cv2.KeyPoint objects
            scale_factor = max(scale_factor, 1e-6)
            keypoint_size = max(self.superpoint_min_size, self.superpoint_base_size * scale_factor)

            cv_keypoints = []
            for (x, y), score in zip(keypoints_np, scores_np):
                kp = cv2.KeyPoint(float(x), float(y), keypoint_size, -1.0, float(score), 0, 0)
                cv_keypoints.append(kp)

            results.append((cv_keypoints, scores_np, descriptors_np))

        return results

    def _superpoint_detect(
        self,
        superpoint_model: "SuperPoint",
        image: np.ndarray,
        scale_factor: float = 1.0,
    ) -> Tuple[List[cv2.KeyPoint], Optional[np.ndarray], Optional[np.ndarray]]:
        if superpoint_model is None:
            return [], None, None

        if image.dtype != np.float32:
            img_np = image.astype(np.float32)
        else:
            img_np = image

        tensor = torch.from_numpy(img_np).to(self.device)
        tensor = tensor.unsqueeze(0).unsqueeze(0) / 255.0

        # LightGlue SuperPoint expects a dict with an 'image' tensor key
        sp_input = {"image": tensor}

        with torch.no_grad():
            output = superpoint_model(sp_input)

        keypoints = output["keypoints"][0]
        scores = output["keypoint_scores"][0]
        descriptors = output["descriptors"][0]

        if keypoints.numel() == 0:
            return [], None, None

        keypoints_np = keypoints.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy()
        scores_np = scores_np.astype(np.float32, copy=False)

        descriptors_tensor = descriptors.detach()
        if descriptors_tensor.device.type != "cpu":
            descriptors_tensor = descriptors_tensor.cpu()

        # SuperPoint may return descriptors as (N, D) or (D, N); normalize to (N, D)
        if descriptors_tensor.ndim > 2:
            descriptors_tensor = descriptors_tensor.reshape(descriptors_tensor.shape[0], -1)

        if descriptors_tensor.shape[0] == keypoints_np.shape[0]:
            aligned_descriptors = descriptors_tensor
        elif descriptors_tensor.shape[1] == keypoints_np.shape[0]:
            aligned_descriptors = descriptors_tensor.transpose(0, 1)
        else:
            total_elements = descriptors_tensor.numel()
            num_keypoints = keypoints_np.shape[0]
            if num_keypoints > 0 and total_elements % num_keypoints == 0:
                aligned_descriptors = descriptors_tensor.reshape(num_keypoints, total_elements // num_keypoints)
            else:
                raise RuntimeError(
                    "SuperPoint descriptors shape mismatch: "
                    f"{descriptors_tensor.shape} vs {num_keypoints} keypoints"
                )

        descriptors_np = aligned_descriptors.contiguous().numpy()
        descriptors_np = descriptors_np.astype(np.float32, copy=False)

        keypoints_np, scores_np, descriptors_np = self._filter_superpoint_padding(
            keypoints_np, scores_np, descriptors_np
        )
        if keypoints_np.size == 0:
            return [], None, None

        scale_factor = max(scale_factor, 1e-6)
        keypoint_size = max(self.superpoint_min_size, self.superpoint_base_size * scale_factor)

        cv_keypoints = []
        for (x, y), score in zip(keypoints_np, scores_np):
            kp = cv2.KeyPoint(float(x), float(y), keypoint_size, -1.0, float(score), 0, 0)
            cv_keypoints.append(kp)

        return cv_keypoints, scores_np, descriptors_np

    @staticmethod
    def _compute_filter_keys(variants: List[Tuple[str, str, Dict[str, Any]]]) -> List[str]:
        keys: List[str] = []
        for base_filter, variant, _ in variants:
            if base_filter == "original":
                keys.append("original")
            else:
                keys.append(f"{base_filter}_{variant}")
        return keys

    def _using_gpu(self) -> bool:
        if self.detector_type == "SUPERPOINT":
            return self.device.type == "cuda"
        return self.cuda_enabled

    def _apply_feature_budget(self) -> None:
        if self._using_gpu():
            self.scales = list(GPU_OPTIMIZED_SCALES)
            limited_variants = [
                variant for variant in FILTER_VARIANTS
                if (variant[0], variant[1]) in GPU_FILTER_VARIANT_KEYS
            ]
            if limited_variants:
                self.filter_variants = limited_variants
            else:
                self.filter_variants = list(FILTER_VARIANTS)
            self.filter_variant_keys = self._compute_filter_keys(self.filter_variants)
            logger.info(
                "GPU optimization active: scales=%s filters=%s",
                self.scales,
                self.filter_variant_keys,
            )
        else:
            self.scales = list(SCALES)
            self.filter_variants = list(FILTER_VARIANTS)
            self.filter_variant_keys = self._compute_filter_keys(self.filter_variants)

    def detect_multiscale_features(self, image: np.ndarray, frame_id: int = None,
                                   save_scale_images: bool = True) -> Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]]:
        """
        Detect keypoints and descriptors at multiple scales and filters.

        Args:
            image: Input grayscale image
            frame_id: Frame ID for saving scale visualizations
            save_scale_images: Whether to save scaled frame images

        Returns:
            Dictionary mapping (scale, filter_key) -> (keypoints, descriptors)
        """
        save_scale_images = bool(save_scale_images and should_save_debug_outputs())

        features: Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]] = {}
        use_cuda_detector = self.cuda_enabled and self.cuda_detector is not None
        use_cuda_filters = use_cuda_detector and hasattr(cv2, "cuda")

        base_gpu = None
        if use_cuda_filters:
            base_gpu = cv2.cuda_GpuMat()
            base_gpu.upload(image)
            if frame_id is not None:
                logger.info(f"[GPU] Frame {frame_id}: Using CUDA for resizing and filtering")

        for scale in self.scales:
            superpoint_model: Optional["SuperPoint"] = None
            superpoint_batch_requests: List[Dict[str, Any]] = []
            new_height = int(image.shape[0] * scale)
            new_width = int(image.shape[1] * scale)

            scaled_gpu = None
            scaled_img: Optional[np.ndarray] = None

            if use_cuda_filters:
                if scale == 1.0:
                    scaled_gpu = base_gpu
                else:
                    scaled_gpu = cv2.cuda.resize(base_gpu, (new_width, new_height), stream=self.cuda_stream)
                if scaled_gpu is not None and self.cuda_stream is not None:
                    self.cuda_stream.waitForCompletion()
                if scaled_gpu is not None:
                    scaled_img = scaled_gpu.download()

            if scaled_img is None:
                if scale == 1.0:
                    scaled_img = image
                else:
                    scaled_img = cv2.resize(image, (new_width, new_height))

            if scaled_gpu is None and use_cuda_detector:
                scaled_gpu = cv2.cuda_GpuMat()
                scaled_gpu.upload(scaled_img)

            for base_filter, variant, params in self.filter_variants:
                filter_key = f"{base_filter}_{variant}" if base_filter != "original" else "original"
                filter_suffix = get_filter_variant_suffix(base_filter, variant)

                filtered_gpu = None
                filtered_img: Optional[np.ndarray] = None

                if scaled_gpu is not None:
                    filtered_gpu = apply_image_filter_variant_gpu(
                        scaled_gpu, base_filter, variant, params, stream=self.cuda_stream
                    )
                    if filtered_gpu is not None:
                        if self.cuda_stream is not None:
                            self.cuda_stream.waitForCompletion()
                        filtered_img = filtered_gpu.download()

                if filtered_img is None:
                    filtered_img = apply_image_filter_variant(scaled_img, base_filter, variant, params)
                    if use_cuda_detector:
                        filtered_gpu = cv2.cuda_GpuMat()
                        filtered_gpu.upload(filtered_img)

                if save_scale_images and frame_id is not None:
                    scale_dir = "keypoint_traces/scales"
                    os.makedirs(scale_dir, exist_ok=True)
                    scale_filename = f"frame_{frame_id:06d}_scale_{scale:.3f}{filter_suffix}.png"
                    scale_path = os.path.join(scale_dir, scale_filename)
                    cv2.imwrite(scale_path, filtered_img)

                if self.detector_type == "SUPERPOINT":
                    if filtered_img is None:
                        logger.warning(f"No filtered image generated at scale {scale} filter {filter_key} for frame {frame_id}")
                        features[(scale, filter_key)] = ([], np.array([]))
                        continue

                    if superpoint_model is None:
                        superpoint_model = self._get_superpoint_model_for_scale(scale)

                    superpoint_batch_requests.append({
                        "filter_key": filter_key,
                        "filter_suffix": filter_suffix,
                        "filtered_img": filtered_img,
                    })
                    continue

                keypoints, descriptors = self._detect_and_compute(filtered_img, filtered_gpu)

                if keypoints is None or descriptors is None or len(keypoints) == 0:
                    logger.warning(f"No features detected at scale {scale} filter {filter_key} for frame {frame_id}")
                    features[(scale, filter_key)] = ([], np.array([]))
                    continue

                logger.info(f"Scale {scale} filter {filter_key}: detected {len(keypoints)} features for frame {frame_id}")

                if save_scale_images and frame_id is not None:
                    filtered_img_color = cv2.cvtColor(filtered_img, cv2.COLOR_GRAY2BGR)
                    keypoint_img = cv2.drawKeypoints(
                        filtered_img_color,
                        keypoints,
                        None,
                        color=(0, 255, 0),
                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                    )

                    kp_filename = f"frame_{frame_id:06d}_scale_{scale:.3f}{filter_suffix}_keypoints.png"
                    kp_path = os.path.join(scale_dir, kp_filename)
                    cv2.imwrite(kp_path, keypoint_img)

                max_features = FEATURE_LIMITS.get(scale, 1000)
                if len(keypoints) > max_features:
                    kp_scores = [(kp, kp.response) for kp in keypoints]
                    kp_scores.sort(key=lambda x: x[1], reverse=True)
                    keypoints = [kp for kp, _ in kp_scores[:max_features]]
                    descriptors = descriptors[:max_features]

                grid_frac = GRID_CELL_FRAC / scale
                min_features = max(1, int(MIN_FEATURES_PER_CELL * scale))

                keypoints = ensure_spatial_distribution(
                    filtered_img, keypoints, grid_frac, min_features
                )

                descriptors = self._compute_descriptors(filtered_img, keypoints, filtered_gpu)

                renormalized_keypoints = []
                for kp in keypoints:
                    new_kp = cv2.KeyPoint(
                        x=kp.pt[0] / scale,
                        y=kp.pt[1] / scale,
                        size=kp.size,
                        angle=kp.angle,
                        response=kp.response,
                        octave=kp.octave,
                        class_id=kp.class_id
                    )
                    renormalized_keypoints.append(new_kp)

                features[(scale, filter_key)] = (renormalized_keypoints, descriptors)

            if self.detector_type == "SUPERPOINT" and superpoint_batch_requests:
                if superpoint_model is None:
                    superpoint_model = self._get_superpoint_model_for_scale(scale)
                batch_images = [req["filtered_img"] for req in superpoint_batch_requests]
                if frame_id is not None:
                    logger.info(f"[GPU] Frame {frame_id}: SuperPoint batch processing {len(batch_images)} filter variants at scale {scale}")
                batched_results = self._superpoint_detect_batch(superpoint_model, batch_images, scale)

                if len(batched_results) != len(superpoint_batch_requests):
                    logger.warning(
                        "SuperPoint batch result count mismatch at scale %s: expected %s got %s",
                        scale,
                        len(superpoint_batch_requests),
                        len(batched_results),
                    )

                for request, result in zip(superpoint_batch_requests, batched_results):
                    filter_key = request["filter_key"]
                    filter_suffix = request["filter_suffix"]
                    filtered_img = request["filtered_img"]
                    keypoints, scores, descriptors = result

                    if not keypoints or descriptors is None or scores is None:
                        logger.warning(
                            "No features detected at scale %s filter %s for frame %s",
                            scale,
                            filter_key,
                            frame_id,
                        )
                        features[(scale, filter_key)] = ([], np.array([]))
                        continue

                    logger.info(
                        "Scale %s filter %s: detected %d SUPERPOINT features for frame %s",
                        scale,
                        filter_key,
                        len(keypoints),
                        frame_id,
                    )

                    max_features = FEATURE_LIMITS.get(scale, 1000)
                    if len(keypoints) > max_features:
                        order = np.argsort(scores)[::-1][:max_features]
                        keypoints = [keypoints[idx] for idx in order]
                        descriptors = descriptors[order]
                        scores = scores[order]

                    descriptors = descriptors.astype(np.float32, copy=False)

                    if save_scale_images and frame_id is not None:
                        filtered_img_color = cv2.cvtColor(filtered_img, cv2.COLOR_GRAY2BGR)
                        keypoint_img = cv2.drawKeypoints(
                            filtered_img_color,
                            keypoints,
                            None,
                            color=(0, 255, 0),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                        )

                        scale_dir = "keypoint_traces/scales"
                        os.makedirs(scale_dir, exist_ok=True)
                        kp_filename = f"frame_{frame_id:06d}_scale_{scale:.3f}{filter_suffix}_keypoints.png"
                        kp_path = os.path.join(scale_dir, kp_filename)
                        cv2.imwrite(kp_path, keypoint_img)

                    renormalized_keypoints = []
                    for kp in keypoints:
                        new_kp = cv2.KeyPoint(
                            x=kp.pt[0] / scale,
                            y=kp.pt[1] / scale,
                            size=kp.size,
                            angle=kp.angle,
                            response=kp.response,
                            octave=kp.octave,
                            class_id=kp.class_id
                        )
                        renormalized_keypoints.append(new_kp)

                    features[(scale, filter_key)] = (renormalized_keypoints, descriptors)

        return features

    def detect_multiscale_features_batch(
        self,
        images: List[np.ndarray],
        frame_ids: Optional[List[int]] = None,
        save_scale_images: bool = True,
    ) -> List[Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]]]:
        """Batch variant of detect_multiscale_features for SuperPoint."""
        if not images:
            return []

        save_scale_images = bool(save_scale_images and should_save_debug_outputs())

        if frame_ids is None:
            frame_ids = [None] * len(images)
        elif len(frame_ids) != len(images):
            raise ValueError("frame_ids length must match images length")

        if self.detector_type != "SUPERPOINT":
            return [
                self.detect_multiscale_features(
                    image,
                    frame_id=frame_id,
                    save_scale_images=save_scale_images,
                )
                for image, frame_id in zip(images, frame_ids)
            ]

        features_per_image: List[Dict[Tuple[float, str], Tuple[List[cv2.KeyPoint], np.ndarray]]] = [
            {} for _ in images
        ]

        base_height, base_width = images[0].shape[:2]
        for image in images[1:]:
            if image.shape[:2] != (base_height, base_width):
                raise ValueError("All images in batch must have identical dimensions")

        use_cuda_filters = False
        cuda_stream = getattr(self, "cuda_stream", None)
        if (
            self.detector_type == "SUPERPOINT"
            and self.cuda_enabled
            and hasattr(cv2, "cuda")
        ):
            try:
                device_count = (
                    cv2.cuda.getCudaEnabledDeviceCount()
                    if hasattr(cv2.cuda, "getCudaEnabledDeviceCount")
                    else 0
                )
                use_cuda_filters = device_count > 0
            except Exception as exc:  # noqa: BLE001
                logger.debug("CUDA filters unavailable; falling back to CPU: %s", exc)
                use_cuda_filters = False

        base_gpu_mats: List[Optional["cv2.cuda_GpuMat"]] = [None] * len(images)
        if use_cuda_filters:
            try:
                logger.info(f"[GPU] Batch ({len(images)} images): Using CUDA for resizing and filtering")
                for idx, image in enumerate(images):
                    gpu_mat = cv2.cuda_GpuMat()
                    gpu_mat.upload(image)
                    base_gpu_mats[idx] = gpu_mat
            except Exception as exc:  # noqa: BLE001
                frame_label = frame_ids[idx] if frame_ids is not None and idx < len(frame_ids) else idx
                logger.warning(
                    "CUDA upload failed for frame %s; disabling CUDA filters: %s",
                    frame_label,
                    exc,
                )
                use_cuda_filters = False
                base_gpu_mats = [None] * len(images)
        else:
            logger.info(f"[CPU] Batch ({len(images)} images): Using CPU for resizing and filtering")

        for scale in self.scales:
            new_height = int(base_height * scale)
            new_width = int(base_width * scale)
            superpoint_model = self._get_superpoint_model_for_scale(scale) if self.detector_type == "SUPERPOINT" else None

            scaled_gpu_mats: List[Optional["cv2.cuda_GpuMat"]] = []
            scaled_cpu_cache: List[Optional[np.ndarray]] = [None] * len(images)

            for idx, image in enumerate(images):
                gpu_src = base_gpu_mats[idx]
                scaled_gpu = None
                if use_cuda_filters and gpu_src is not None:
                    try:
                        if scale == 1.0:
                            scaled_gpu = gpu_src
                        else:
                            scaled_gpu = cv2.cuda.resize(gpu_src, (new_width, new_height), stream=cuda_stream)
                            if cuda_stream is not None:
                                cuda_stream.waitForCompletion()
                    except Exception as exc:  # noqa: BLE001
                        frame_label = frame_ids[idx] if frame_ids is not None and idx < len(frame_ids) else idx
                        logger.warning(
                            "CUDA resize failed for frame %s at scale %.3f; disabling CUDA filters: %s",
                            frame_label,
                            scale,
                            exc,
                        )
                        use_cuda_filters = False
                        base_gpu_mats = [None] * len(images)
                        scaled_gpu = None

                scaled_gpu_mats.append(scaled_gpu)

                if scale == 1.0:
                    scaled_cpu_cache[idx] = image
                elif not use_cuda_filters or scaled_cpu_cache[idx] is None:
                    scaled_cpu_cache[idx] = cv2.resize(image, (new_width, new_height))

            for base_filter, variant, params in self.filter_variants:
                filter_key = f"{base_filter}_{variant}" if base_filter != "original" else "original"
                filter_suffix = get_filter_variant_suffix(base_filter, variant)

                filtered_images: List[np.ndarray] = []
                for idx, scaled_gpu in enumerate(scaled_gpu_mats):
                    frame_label = frame_ids[idx] if frame_ids is not None and idx < len(frame_ids) else idx
                    logger.debug("Processing frame %s at scale %.3f filter %s (idx=%d)",
                               frame_label, scale, filter_key, idx)

                    filtered_gpu = None
                    filtered_img = None
                    if use_cuda_filters and scaled_gpu is not None:
                        try:
                            logger.debug("Applying CUDA filter %s for frame %s", filter_key, frame_label)
                            filtered_gpu = apply_image_filter_variant_gpu(
                                scaled_gpu,
                                base_filter,
                                variant,
                                params,
                                stream=cuda_stream,
                            )
                            logger.info(f"Applied CUDA filter {filter_key} for frame {frame_ids[idx]} at scale {scale}")
                            if filtered_gpu is not None and cuda_stream is not None:
                                cuda_stream.waitForCompletion()
                        except Exception as exc:  # noqa: BLE001
                            logger.error(
                                "CUDA filter %s failed for frame %s; disabling CUDA filters: %s",
                                filter_key,
                                frame_label,
                                exc,
                            )
                            use_cuda_filters = False
                            base_gpu_mats = [None] * len(images)
                            filtered_gpu = None

                    if filtered_gpu is not None:
                        try:
                            filtered_img = filtered_gpu.download()
                            logger.debug("Downloaded filtered image for frame %s: shape=%s, dtype=%s",
                                       frame_label, filtered_img.shape if filtered_img is not None else "None",
                                       filtered_img.dtype if filtered_img is not None else "None")
                        except Exception as exc:  # noqa: BLE001
                            logger.error(
                                "CUDA download failed for frame %s; disabling CUDA filters: %s",
                                frame_label,
                                exc,
                            )
                            use_cuda_filters = False
                            base_gpu_mats = [None] * len(images)
                            filtered_img = None

                    if filtered_img is None:
                        scaled_cpu = scaled_cpu_cache[idx]
                        logger.debug("Using CPU filter for frame %s, scaled_cpu is %s",
                                   frame_label, "None" if scaled_cpu is None else f"array shape={scaled_cpu.shape}")

                        if scaled_cpu is None:
                            if scale == 1.0:
                                scaled_cpu = images[idx]
                                logger.debug("Using original image for frame %s at scale 1.0: shape=%s",
                                           frame_label, scaled_cpu.shape if scaled_cpu is not None else "None")
                            else:
                                logger.debug("Resizing image for frame %s from %s to %dx%d",
                                           frame_label, images[idx].shape, new_width, new_height)
                                scaled_cpu = cv2.resize(images[idx], (new_width, new_height))
                                logger.debug("Resized image for frame %s: shape=%s", frame_label, scaled_cpu.shape)
                            scaled_cpu_cache[idx] = scaled_cpu

                        logger.debug("Applying CPU filter %s to frame %s (input shape=%s)",
                                   filter_key, frame_label, scaled_cpu.shape if scaled_cpu is not None else "None")
                        filtered_img = apply_image_filter_variant(
                            scaled_cpu,
                            base_filter,
                            variant,
                            params,
                        )
                        logger.debug("CPU filter result for frame %s: shape=%s, dtype=%s, size=%s",
                                   frame_label,
                                   filtered_img.shape if filtered_img is not None else "None",
                                   filtered_img.dtype if filtered_img is not None else "None",
                                   filtered_img.size if filtered_img is not None else "None")

                    # Validate filtered image before adding to list
                    if filtered_img is None:
                        logger.error("Filtered image is None for frame %s at scale %.3f filter %s!",
                                   frame_label, scale, filter_key)
                    elif filtered_img.size == 0:
                        logger.error("Filtered image has size 0 for frame %s at scale %.3f filter %s: shape=%s",
                                   frame_label, scale, filter_key, filtered_img.shape)
                    else:
                        logger.debug("Filtered image valid for frame %s: shape=%s, size=%d",
                                   frame_label, filtered_img.shape, filtered_img.size)

                    filtered_images.append(filtered_img)

                if save_scale_images:
                    for frame_id, filtered_img in zip(frame_ids, filtered_images):
                        if frame_id is None:
                            logger.debug("Skipping save for None frame_id")
                            continue

                        scale_dir = "keypoint_traces/scales"
                        os.makedirs(scale_dir, exist_ok=True)
                        scale_filename = f"frame_{frame_id:06d}_scale_{scale:.3f}{filter_suffix}.png"
                        scale_path = os.path.join(scale_dir, scale_filename)

                        # Validate image before writing
                        if filtered_img is None:
                            logger.error("Cannot save scale image for frame %d: filtered_img is None (scale=%.3f, filter=%s)",
                                       frame_id, scale, filter_key)
                            continue

                        if not isinstance(filtered_img, np.ndarray):
                            logger.error("Cannot save scale image for frame %d: filtered_img is not ndarray, type=%s",
                                       frame_id, type(filtered_img))
                            continue

                        if filtered_img.size == 0:
                            logger.error("Cannot save scale image for frame %d: filtered_img has size 0 (shape=%s, scale=%.3f, filter=%s)",
                                       frame_id, filtered_img.shape, scale, filter_key)
                            continue

                        logger.debug("Saving scale image for frame %d: %s (shape=%s, dtype=%s, size=%d)",
                                   frame_id, scale_filename, filtered_img.shape, filtered_img.dtype, filtered_img.size)

                        try:
                            success = cv2.imwrite(scale_path, filtered_img)
                            if not success:
                                logger.error("cv2.imwrite returned False for frame %d at %s", frame_id, scale_path)
                            else:
                                logger.debug("Successfully saved scale image to: %s", scale_path)
                        except Exception as exc:
                            logger.error("Exception during cv2.imwrite for frame %d at %s: %s (image shape=%s, dtype=%s, size=%d)",
                                       frame_id, scale_path, exc, filtered_img.shape, filtered_img.dtype, filtered_img.size)

                logger.info(f"[GPU] SuperPoint batch processing {len(filtered_images)} images at scale {scale} filter {filter_key}")
                batched_results = self._superpoint_detect_batch(superpoint_model, filtered_images, scale)

                if len(batched_results) != len(filtered_images):
                    logger.warning(
                        "SuperPoint batch result count mismatch at scale %s filter %s: expected %s got %s",
                        scale,
                        filter_key,
                        len(filtered_images),
                        len(batched_results),
                    )

                for idx, (keypoints, scores, descriptors) in enumerate(batched_results):
                    frame_id = frame_ids[idx]

                    if not keypoints or descriptors is None or scores is None:
                        logger.warning(
                            "No features detected at scale %s filter %s for frame %s",
                            scale,
                            filter_key,
                            frame_id,
                        )
                        features_per_image[idx][(scale, filter_key)] = ([], np.array([]))
                        continue

                    logger.info(
                        "Scale %s filter %s: detected %d SUPERPOINT features for frame %s",
                        scale,
                        filter_key,
                        len(keypoints),
                        frame_id,
                    )

                    max_features = FEATURE_LIMITS.get(scale, 1000)
                    if len(keypoints) > max_features:
                        order = np.argsort(scores)[::-1][:max_features]
                        keypoints = [keypoints[idx] for idx in order]
                        descriptors = descriptors[order]
                        scores = scores[order]

                    grid_frac = GRID_CELL_FRAC / scale
                    min_features = max(1, int(MIN_FEATURES_PER_CELL * scale))
                    spatial_keypoints = ensure_spatial_distribution(
                        filtered_img,
                        keypoints,
                        grid_frac,
                        min_features,
                        fill_missing=False,
                    )
                    index_lookup = {id(kp): idx for idx, kp in enumerate(keypoints)}
                    selected_indices = [
                        index_lookup.get(id(kp)) for kp in spatial_keypoints
                    ]
                    selected_indices = [idx for idx in selected_indices if idx is not None]

                    if not selected_indices:
                        logger.warning(
                            "Spatial filtering removed all SuperPoint features at scale %s filter %s for frame %s",
                            scale,
                            filter_key,
                            frame_id,
                        )
                        features[(scale, filter_key)] = ([], np.array([]))
                        continue

                    keypoints = [keypoints[idx] for idx in selected_indices]
                    descriptors = descriptors[selected_indices]
                    scores = scores[selected_indices]

                    descriptors = descriptors.astype(np.float32, copy=False)

                    if save_scale_images and frame_id is not None:
                        filtered_img = filtered_images[idx]
                        filtered_img_color = cv2.cvtColor(filtered_img, cv2.COLOR_GRAY2BGR)
                        keypoint_img = cv2.drawKeypoints(
                            filtered_img_color,
                            keypoints,
                            None,
                            color=(0, 255, 0),
                            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                        )

                        scale_dir = "keypoint_traces/scales"
                        os.makedirs(scale_dir, exist_ok=True)
                        kp_filename = f"frame_{frame_id:06d}_scale_{scale:.3f}{filter_suffix}_keypoints.png"
                        kp_path = os.path.join(scale_dir, kp_filename)
                        cv2.imwrite(kp_path, keypoint_img)

                    renormalized_keypoints: List[cv2.KeyPoint] = []
                    for kp in keypoints:
                        renormalized_keypoints.append(
                            cv2.KeyPoint(
                                x=kp.pt[0] / scale,
                                y=kp.pt[1] / scale,
                                size=kp.size,
                                angle=kp.angle,
                                response=kp.response,
                                octave=kp.octave,
                                class_id=kp.class_id,
                            )
                        )

                    features_per_image[idx][(scale, filter_key)] = (renormalized_keypoints, descriptors)

        return features_per_image

    def match_features_between_scales(self, features_A: Dict, features_B: Dict) -> List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]:
        """
        Match features between two frames across all scales and filters.

        Args:
            features_A: Features from frame A
            features_B: Features from frame B

        Returns:
            List of (keypoint_A, keypoint_B, distance, (scale, filter_key)) tuples
        """
        all_matches = []
        use_gpu_matcher = self._using_gpu() and self.cuda_matcher is not None and hasattr(cv2, "cuda")

        for scale in self.scales:
            for base_filter, variant, params in self.filter_variants:
                # Create filter key for lookup
                filter_key = f"{base_filter}_{variant}" if base_filter != "original" else "original"
                key = (scale, filter_key)
                if key not in features_A or key not in features_B:
                    continue

                kp_A, desc_A = features_A[key]
                kp_B, desc_B = features_B[key]

                if len(desc_A) == 0 or len(desc_B) == 0:
                    continue

                # Match descriptors
                matches = None
                if use_gpu_matcher:
                    try:
                        desc_a_gpu = cv2.cuda_GpuMat()
                        desc_b_gpu = cv2.cuda_GpuMat()
                        desc_a_gpu.upload(desc_A)
                        desc_b_gpu.upload(desc_B)
                        matches_gpu = self.cuda_matcher.knnMatchAsync(
                            desc_a_gpu, desc_b_gpu, 2, None, self.cuda_stream
                        )
                        if self.cuda_stream is not None:
                            self.cuda_stream.waitForCompletion()
                        matches = self.cuda_matcher.knnMatchConvert(matches_gpu)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("CUDA knnMatchAsync failed; falling back to CPU matcher: %s", exc)
                        use_gpu_matcher = False

                if matches is None:
                    matches = self.matcher.knnMatch(desc_A, desc_B, k=2)

                # Apply Lowe's ratio test
                good_matches = []
                for match_pair in matches:
                    if len(match_pair) == 2:
                        m, n = match_pair
                        if m.distance < LOWE_RATIO * n.distance:
                            good_matches.append(m)

                # Convert to keypoint pairs (no cross-check validation)
                for match in good_matches:
                    kp_a = kp_A[match.queryIdx]
                    kp_b = kp_B[match.trainIdx]
                    all_matches.append((kp_a, kp_b, match.distance, (scale, filter_key)))

        logger.info(f"Found {len(all_matches)} matches across all scales and filters")
        return all_matches

    def estimate_transform_ransac(self, matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]],
                                 image_shape: Tuple[int, int]) -> Tuple[Optional[np.ndarray], List[bool], str]:
        """
        Estimate geometric transformation using RANSAC.

        Args:
            matches: List of keypoint matches
            image_shape: (height, width) of image for scale-relative threshold

        Returns:
            Tuple of (transform_matrix, inlier_mask, transform_type)
        """
        if len(matches) < 4:
            return None, [], "NONE"

        # Extract point correspondences
        pts_A = np.array([[kp_a.pt[0], kp_a.pt[1]] for kp_a, kp_b, _, _ in matches], dtype=np.float32)
        pts_B = np.array([[kp_b.pt[0], kp_b.pt[1]] for kp_a, kp_b, _, _ in matches], dtype=np.float32)

        # Get scale-relative RANSAC threshold
        ransac_thresh = get_ransac_threshold(image_shape)

        # Try homography first
        if len(matches) >= 4:
            H, mask_h = cv2.findHomography(
                pts_A, pts_B,
                cv2.RANSAC,
                ransacReprojThreshold=ransac_thresh,
                confidence=RANSAC_CONFIDENCE,
                maxIters=2000
            )

            if H is not None and mask_h is not None:
                inlier_count_h = np.sum(mask_h)
                inlier_ratio_h = inlier_count_h / len(matches)

                # If good homography found, use it
                if inlier_ratio_h > 0.05 and inlier_count_h >= 4:
                    logger.info(f"Homography: {inlier_count_h}/{len(matches)} inliers ({inlier_ratio_h:.2f})")
                    return H, mask_h.ravel().astype(bool), "HOMOGRAPHY"

        # Try affine transformation
        if len(matches) >= 3:
            A, mask_a = cv2.estimateAffinePartial2D(
                pts_A, pts_B,
                method=cv2.RANSAC,
                ransacReprojThreshold=ransac_thresh,
                confidence=RANSAC_CONFIDENCE,
                maxIters=2000
            )

            if A is not None and mask_a is not None:
                inlier_count_a = np.sum(mask_a)
                inlier_ratio_a = inlier_count_a / len(matches)

                logger.info(f"Affine: {inlier_count_a}/{len(matches)} inliers ({inlier_ratio_a:.2f})")
                return A, mask_a.ravel().astype(bool), "AFFINE"

        logger.warning("No reliable transformation found")
        return None, [False] * len(matches), "NONE"

    def calculate_motion_vectors(self, matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]) -> List[Dict[str, Any]]:
        """
        Calculate motion vectors from keypoint matches.

        Args:
            matches: List of keypoint matches

        Returns:
            List of motion vector dictionaries with position, angle, magnitude
        """
        motion_vectors = []
        for kp_a, kp_b, distance, scale_filter in matches:
            # Calculate motion vector
            dx = kp_b.pt[0] - kp_a.pt[0]
            dy = kp_b.pt[1] - kp_a.pt[1]

            # Calculate angle (in degrees) and magnitude
            angle = math.degrees(math.atan2(dy, dx))
            magnitude = math.sqrt(dx*dx + dy*dy)

            motion_vectors.append({
                'kp_a': kp_a,
                'kp_b': kp_b,
                'distance': distance,
                'scale_filter': scale_filter,
                'dx': dx,
                'dy': dy,
                'angle': angle,
                'magnitude': magnitude,
                'position': kp_a.pt  # Use frame A position for regionalization
            })

        return motion_vectors

    def apply_local_motion_filtering(self, motion_vectors: List[Dict[str, Any]],
                                   image_shape: Tuple[int, int]) -> List[Tuple[cv2.KeyPoint, cv2.KeyPoint, float, Tuple[float, str]]]:
        """
        Apply localized RANSAC to filter motion vectors by regional consistency.

        Args:
            motion_vectors: List of motion vector dictionaries
            image_shape: (height, width) of image

        Returns:
            Filtered list of keypoint matches
        """
        if len(motion_vectors) < LOCAL_RANSAC_MIN_VECTORS:
            # Convert back to original match format
            return [(mv['kp_a'], mv['kp_b'], mv['distance'], mv['scale_filter']) for mv in motion_vectors]

        H, W = image_shape
        cell_size_h = int(H * LOCAL_RANSAC_CELL_SIZE_FRAC)
        cell_size_w = int(W * LOCAL_RANSAC_CELL_SIZE_FRAC)

        # Create overlapping grid cells
        cells = []
        for i in range(0, H - cell_size_h//2, cell_size_h//2):
            for j in range(0, W - cell_size_w//2, cell_size_w//2):
                cells.append((i, j, min(i + cell_size_h, H), min(j + cell_size_w, W)))

        filtered_vectors = []

        for motion_vector in motion_vectors:
            x, y = motion_vector['position']
            vector_angle = motion_vector['angle']
            vector_magnitude = motion_vector['magnitude']

            # Find which cells contain this vector
            containing_cells = []
            for cell_top, cell_left, cell_bottom, cell_right in cells:
                if cell_left <= x < cell_right and cell_top <= y < cell_bottom:
                    containing_cells.append((cell_top, cell_left, cell_bottom, cell_right))

            # If vector is in no cells or only one cell, keep it (edge case)
            if len(containing_cells) <= 1:
                filtered_vectors.append(motion_vector)
                continue

            # Check local consistency across all containing cells
            is_consistent = False

            for cell_top, cell_left, cell_bottom, cell_right in containing_cells:
                # Get all vectors in this cell
                cell_vectors = []
                for mv in motion_vectors:
                    mx, my = mv['position']
                    if cell_left <= mx < cell_right and cell_top <= my < cell_bottom:
                        cell_vectors.append(mv)

                if len(cell_vectors) < LOCAL_RANSAC_MIN_VECTORS:
                    continue

                # Calculate local motion consensus
                angles = [mv['angle'] for mv in cell_vectors]
                magnitudes = [mv['magnitude'] for mv in cell_vectors]

                # Calculate dominant direction using circular mean
                sin_sum = sum(math.sin(math.radians(a)) for a in angles)
                cos_sum = sum(math.cos(math.radians(a)) for a in angles)
                dominant_angle = math.degrees(math.atan2(sin_sum, cos_sum))

                # Calculate median magnitude for loose constraint
                magnitudes.sort()
                median_magnitude = magnitudes[len(magnitudes)//2]

                # Check if current vector is consistent with local consensus
                angle_diff = abs(vector_angle - dominant_angle)
                if angle_diff > 180:
                    angle_diff = 360 - angle_diff

                magnitude_ratio = vector_magnitude / max(median_magnitude, 0.1)  # Avoid division by zero

                # Very loose constraints: mainly filter completely wrong directions
                if (angle_diff <= LOCAL_MOTION_ANGLE_THRESHOLD and
                    magnitude_ratio <= LOCAL_MOTION_MAGNITUDE_RATIO):
                    is_consistent = True
                    break

            if is_consistent:
                filtered_vectors.append(motion_vector)

        logger.info(f"Local motion filtering: {len(filtered_vectors)}/{len(motion_vectors)} vectors kept")

        # Convert back to original match format
        return [(mv['kp_a'], mv['kp_b'], mv['distance'], mv['scale_filter']) for mv in filtered_vectors]

    def enforce_grid_coverage(self, image_shape: Tuple[int, int], inlier_matches: List,
                            transform_matrix: np.ndarray, image_B: np.ndarray) -> GridCoverage:
        """
        Ensure adequate keypoint coverage across grid cells.

        Args:
            image_shape: (height, width) of image
            inlier_matches: List of inlier matches
            transform_matrix: Estimated transformation matrix
            image_B: Second image for reseeding

        Returns:
            GridCoverage object
        """
        H, W = image_shape
        cell_w = math.ceil(GRID_CELL_FRAC * W)
        cell_h = math.ceil(GRID_CELL_FRAC * H)

        grid_rows = math.ceil(H / cell_h)
        grid_cols = math.ceil(W / cell_w)

        # Count pairs per cell
        cell_counts = {}
        for kp_a, kp_b, _, _ in inlier_matches:
            cell_i = int(kp_a.pt[0] // cell_w)
            cell_j = int(kp_a.pt[1] // cell_h)

            # Ensure within bounds
            cell_i = min(cell_i, grid_cols - 1)
            cell_j = min(cell_j, grid_rows - 1)

            key = (cell_i, cell_j)
            cell_counts[key] = cell_counts.get(key, 0) + 1

        # Check coverage
        all_cells_ok = True
        grid_cells = []

        for j in range(grid_rows):
            for i in range(grid_cols):
                count = cell_counts.get((i, j), 0)
                grid_cells.append(GridCell(i=i, j=j, pairs=count))

                if count < MIN_PAIRS_PER_CELL:
                    all_cells_ok = False
                    logger.warning(f"Cell ({i},{j}) has only {count} pairs (need {MIN_PAIRS_PER_CELL})")

        coverage = GridCoverage(
            cell_size_px=[cell_w, cell_h],
            cells=grid_cells,
            ok=all_cells_ok
        )

        # TODO: Implement reseeding for sparse cells using goodFeaturesToTrack
        # This would require additional corner detection and matching in sparse regions

        return coverage


def find_keypoint_pairs_between_frames(image_A: np.ndarray, image_B: np.ndarray,
                                     frame_A_id: int = None, frame_B_id: int = None,
                                     detector_type: str = "SIFT",
                                     use_cuda: bool = False) -> Dict[str, Any]:
    """
    Find and match keypoints between two frames.

    Args:
        image_A: First image (grayscale)
        image_B: Second image (grayscale)
        frame_A_id: Frame ID for A (for saving scale visualizations)
        frame_B_id: Frame ID for B (for saving scale visualizations)

    Returns:
        Dictionary with matching results
    """
    matcher = MultiScaleKeypointMatcher(detector_type.upper(), use_cuda=use_cuda)

    # Detect features at multiple scales
    features_A = matcher.detect_multiscale_features(image_A, frame_A_id)
    features_B = matcher.detect_multiscale_features(image_B, frame_B_id)

    # Match features across scales
    raw_matches = matcher.match_features_between_scales(features_A, features_B)

    if not raw_matches:
        logger.warning("No matches found between frames")
        return {
            "transform": None,
            "inlier_matches": [],
            "coverage": GridCoverage(cell_size_px=[0, 0], cells=[], ok=False),
            "total_matches": 0,
            "scales": list(matcher.scales),
            "filter_keys": list(matcher.filter_variant_keys),
        }

    # Apply local motion vector filtering
    motion_vectors = matcher.calculate_motion_vectors(raw_matches)
    filtered_matches = matcher.apply_local_motion_filtering(motion_vectors, image_A.shape[:2])

    if not filtered_matches:
        logger.warning("No matches remain after local motion filtering")
        return {
            "transform": None,
            "inlier_matches": [],
            "coverage": GridCoverage(cell_size_px=[0, 0], cells=[], ok=False),
            "total_matches": len(raw_matches),
            "scales": list(matcher.scales),
            "filter_keys": list(matcher.filter_variant_keys),
        }

    # Estimate transformation with RANSAC
    transform_matrix, inlier_mask, transform_type = matcher.estimate_transform_ransac(filtered_matches, image_A.shape[:2])

    # Get inlier matches
    inlier_matches = [match for match, is_inlier in zip(filtered_matches, inlier_mask) if is_inlier]

    return {
        "transform": transform_matrix,
        "transform_type": transform_type,
        "inlier_matches": inlier_matches,
        "total_matches": len(raw_matches),
        "scales": list(matcher.scales),
        "filter_keys": list(matcher.filter_variant_keys),
    }


def process_frame_pair_keypoints(frame_A_id: int, frame_B_id: int,
                                frames_dir: str = "video_frames",
                                output_dir: str = "keypoint_traces",
                                detector_type: str = "SIFT",
                                use_cuda: bool = False,
                                features_dir: Optional[str] = None):
    """
    Process keypoint matching for a pair of frames.

    Args:
        frame_A_id: First frame ID
        frame_B_id: Second frame ID
        frames_dir: Directory containing frame images
        output_dir: Output directory
        detector_type: Type of keypoint detector
        use_cuda: Whether to use CUDA acceleration
        features_dir: Optional directory containing cached features from phase3a.
                      If provided, loads features instead of extracting them inline.
    """
    detector_type = detector_type.upper()

    # If features are pre-cached, use phase3b matching logic
    if features_dir is not None and os.path.exists(features_dir):
        from phase3b_feature_matching import process_frame_pair_matching
        return process_frame_pair_matching(
            frame_A_id, frame_B_id,
            features_dir=features_dir,
            output_dir=output_dir,
            frames_dir=frames_dir,
            detector_type=detector_type,
            use_cuda=use_cuda
        )

    # Original inline extraction + matching flow
    # Create output directories
    os.makedirs(os.path.join(output_dir, "pairs"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "stats"), exist_ok=True)

    # Load images
    frame_A_path = os.path.join(frames_dir, f"frame_{frame_A_id:06d}.png")
    frame_B_path = os.path.join(frames_dir, f"frame_{frame_B_id:06d}.png")

    image_A = cv2.imread(frame_A_path, cv2.IMREAD_GRAYSCALE)
    image_B = cv2.imread(frame_B_path, cv2.IMREAD_GRAYSCALE)

    if image_A is None or image_B is None:
        raise ValueError(f"Could not load frame pair: {frame_A_path}, {frame_B_path}")

    H, W = image_A.shape

    # Find keypoint matches
    result = find_keypoint_pairs_between_frames(
        image_A, image_B,
        frame_A_id, frame_B_id,
        detector_type=detector_type,
        use_cuda=use_cuda,
    )

    # Convert results to schema format
    matches = []
    keypoints_A = []
    keypoints_B = []
    scales_used = result.get("scales", SCALES)

    for kp_a, kp_b, distance, (scale, filter_key) in result["inlier_matches"]:
        match = KeypointMatch(
            scale=scale,
            filter_type=filter_key,
            kp_A={"x": float(kp_a.pt[0]), "y": float(kp_a.pt[1])},
            kp_B={"x": float(kp_b.pt[0]), "y": float(kp_b.pt[1])},
            quality={"dist": float(distance), "inlier": True}
        )
        matches.append(match)
        keypoints_A.append(kp_a.pt)
        keypoints_B.append(kp_b.pt)

    # Create transform model
    transform_matrix = result["transform"]
    if transform_matrix is not None:
        if result["transform_type"] == "HOMOGRAPHY":
            matrix_list = transform_matrix.tolist()
        else:  # AFFINE
            # Convert 2x3 affine to 3x3 format
            matrix_list = transform_matrix.tolist()
            matrix_list.append([0.0, 0.0, 1.0])
    else:
        matrix_list = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    model = TransformModel(
        type=result["transform_type"],
        matrix=matrix_list,
        inliers=len(result["inlier_matches"]),
        total=result["total_matches"]
    )

    # Create simple grid coverage (no longer validated)
    coverage = GridCoverage(cell_size_px=[0, 0], cells=[], ok=True)

    # Create pair result
    pair_result = KeypointPair(
        pair=[frame_A_id, frame_B_id],
        image_size=ImageSize(width=W, height=H),
        scales=scales_used,
        matches=matches,
        model=model,
        grid_coverage=coverage
    )

    # Save JSON
    pair_filename = f"{frame_A_id:06d}_{frame_B_id:06d}.json"
    pair_path = os.path.join(output_dir, "pairs", pair_filename)
    save_json(pair_result, pair_path)

    # Create overlay images
    save_debug = should_save_debug_outputs()
    image_A_color = cv2.imread(frame_A_path) if save_debug else None
    image_B_color = cv2.imread(frame_B_path) if save_debug else None

    if image_A_color is not None and image_B_color is not None:
        overlay_A = draw_keypoint_overlay(image_A_color, keypoints_A, keypoints_B, is_frame_A=True)
        overlay_B = draw_keypoint_overlay(image_B_color, keypoints_A, keypoints_B, is_frame_A=False)

        overlay_A_path = os.path.join(output_dir, "pairs", f"{frame_A_id:06d}_{frame_B_id:06d}_overlay_A.png")
        overlay_B_path = os.path.join(output_dir, "pairs", f"{frame_A_id:06d}_{frame_B_id:06d}_overlay_B.png")

        cv2.imwrite(overlay_A_path, overlay_A)
        cv2.imwrite(overlay_B_path, overlay_B)

    logger.info(f"Processed pair ({frame_A_id},{frame_B_id}): {len(matches)} matches")

    return len(matches), True  # Always return True since we're not validating coverage


def process_all_frame_pairs_keypoints(frames_dir: str = "video_frames",
                                     output_dir: str = "keypoint_traces",
                                     detector_type: str = "SIFT",
                                     use_cuda: bool = False,
                                     features_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Process keypoint matching for all consecutive frame pairs.

    Args:
        frames_dir: Directory containing frame images
        output_dir: Output directory
        detector_type: Type of keypoint detector
        use_cuda: Whether to use CUDA acceleration
        features_dir: Optional directory containing cached features from phase3a.
                      If provided, loads features instead of extracting them inline.

    Returns:
        Summary statistics
    """
    # Get frame IDs
    detector_type = detector_type.upper()

    # If features are pre-cached, use phase3b batch processing
    if features_dir is not None and os.path.exists(features_dir):
        from phase3b_feature_matching import process_all_frame_pairs_matching
        return process_all_frame_pairs_matching(
            features_dir=features_dir,
            output_dir=output_dir,
            frames_dir=frames_dir,
            detector_type=detector_type,
            use_cuda=use_cuda
        )

    # Original inline extraction + matching flow
    frame_files = []
    for filename in os.listdir(frames_dir):
        if filename.startswith("frame_") and filename.endswith(".png"):
            frame_num_str = filename[6:-4]
            try:
                frame_id = int(frame_num_str)
                frame_files.append(frame_id)
            except ValueError:
                continue

    frame_files.sort()

    if len(frame_files) < 2:
        raise ValueError(f"Need at least 2 frames, found {len(frame_files)}")

    logger.info(f"Processing {len(frame_files)-1} frame pairs")

    total_matches = 0
    coverage_ok_count = 0
    processed_pairs = 0

    # Process consecutive pairs
    for i in range(len(frame_files) - 1):
        frame_A_id = frame_files[i]
        frame_B_id = frame_files[i + 1]

        try:
            match_count, coverage_ok = process_frame_pair_keypoints(
                frame_A_id, frame_B_id,
                frames_dir=frames_dir,
                output_dir=output_dir,
                detector_type=detector_type,
                use_cuda=use_cuda,
            )
            total_matches += match_count
            if coverage_ok:
                coverage_ok_count += 1
            processed_pairs += 1

            if processed_pairs % 5 == 0:
                logger.info(f"Processed {processed_pairs}/{len(frame_files)-1} pairs")

        except Exception as e:
            logger.error(f"Error processing pair ({frame_A_id},{frame_B_id}): {e}")
            continue

    # Return summary
    summary = {
        "processed_pairs": processed_pairs,
        "total_pairs": len(frame_files) - 1,
        "total_matches": total_matches,
        "avg_matches_per_pair": total_matches / max(processed_pairs, 1),
        "coverage_ok_count": coverage_ok_count,
        "coverage_success_rate": coverage_ok_count / max(processed_pairs, 1)
    }

    logger.info(f"Phase 3 complete: {summary}")
    return summary
