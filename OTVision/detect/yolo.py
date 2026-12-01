"""
OTVision module to detect objects using yolov5
"""

# Copyright (C) 2022 OpenTrafficCam Contributors
# <https://github.com/OpenTrafficCam
# <team@opentrafficcam.org>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import logging
import os
from pathlib import Path
from time import perf_counter
from typing import AsyncIterator

import torch
from tqdm.asyncio import tqdm
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

from OTVision.abstraction.pipes_and_filter import Filter
from OTVision.application.config import DetectConfig
from OTVision.application.detect.detected_frame_factory import DetectedFrameFactory
from OTVision.application.get_current_config import GetCurrentConfig
from OTVision.domain.detection import Detection
from OTVision.domain.frame import DetectedFrame, Frame, FrameKeys
from OTVision.domain.object_detection import ObjectDetector, ObjectDetectorFactory
from OTVision.helpers.log import LOGGER_NAME

DISPLAYMATRIX = "DISPLAYMATRIX"

log = logging.getLogger(LOGGER_NAME)


def _prefer_coreml(weights: str | Path) -> str | Path:
    """Opt-in (OTVISION_COREML=1): for a bare pretrained name like "yolov8s",
    use the CoreML export "yolov8s.mlpackage" next to the program when there
    is one and CoreML can run here. About 1.3x faster on Apple Silicon, but it
    moved one car's movement on a 1080p reference clip, so it is off by
    default. An explicit file such as --weights yolov8s.pt is used as given."""
    if os.environ.get("OTVISION_COREML", "0") != "1" or Path(str(weights)).suffix:
        return weights
    package = Path(f"{weights}.mlpackage")
    if not package.is_dir():
        return weights
    try:
        import coremltools  # noqa: F401
    except ImportError:
        return weights
    log.info(f"Using CoreML model {package}")
    return str(package)


def _batch_size(weights: str | Path) -> int:
    """How many frames go to the model per call. 8 by default, which about
    halves detection time on Apple Silicon with the same detections (1080p reference clip
    still 19 with matching movements). OTVISION_BATCH=1 goes back to one
    frame at a time. CoreML models take one frame at a time."""
    if str(weights).endswith(".mlpackage"):
        return 1
    try:
        return max(1, int(os.environ.get("OTVISION_BATCH", "8")))
    except ValueError:
        return 8


def _inference_device() -> int | str:
    """A CUDA GPU if there is one, else the GPU of an Apple Silicon Mac
    (MPS), else the CPU. The OTVISION_DEVICE environment variable overrides
    this, e.g. OTVISION_DEVICE=cpu to force the CPU."""
    requested = os.environ.get("OTVISION_DEVICE")
    if requested:
        return requested
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YoloDetectionConverter:
    """Converts raw YOLO model detections into standardized detection objects."""

    def convert(
        self,
        raw_detections: Boxes,
        normalized: bool,
        classification_mapping: dict[int, str],
    ) -> list[Detection]:
        """Converts raw detection data into a list of Detection objects.

        Args:
            raw_detections: The YOLO detection data.
            normalized: A boolean indicating whether the bounding box coordinates are
                normalized or not.
            classification_mapping: A dictionary mapping integer class indices to their
                corresponding class names.

        Returns:
            list[Detection]: A list of Detection objects containing information for
                each detection.
        """
        bboxes = raw_detections.xywhn if normalized else raw_detections.xywh
        detections: list[Detection] = []
        for bbox, class_idx, confidence in zip(
            bboxes, raw_detections.cls, raw_detections.conf
        ):
            _class_idx = int(class_idx.item())
            detections.append(
                self._create_detection(
                    bbox=bbox,
                    classification=classification_mapping[_class_idx],
                    confidence=confidence.item(),
                )
            )
        return detections

    def _create_detection(
        self,
        bbox: torch.Tensor,
        classification: str,
        confidence: float,
    ) -> Detection:
        x, y, width, height = bbox.tolist()

        return Detection(
            label=classification,
            conf=confidence,
            x=x - width / 2,
            y=y - height / 2,
            w=width,
            h=height,
        )


class YoloDetector(ObjectDetector, Filter[Frame, DetectedFrame]):
    """Wrapper to YOLO object detection model.

    Args:
        get_current_config (GetCurrentConfig): use case to get current configuration.
    """

    @property
    def config(self) -> DetectConfig:
        return self._get_current_config.get().detect

    @property
    def classifications(self) -> dict[int, str]:
        """The model's classes that it is able to predict.

        Returns:
            dict[int, str]: the classes
        """
        return (
            self._model.names
            if self._model.names is not None
            else self._model.predictor.model.names
        )

    def __init__(
        self,
        model: YOLO,
        get_current_config: GetCurrentConfig,
        detection_converter: YoloDetectionConverter,
        detected_frame_factory: DetectedFrameFactory,
    ) -> None:
        self._model = model
        self._get_current_config = get_current_config
        self._detection_converter = detection_converter
        self._detected_frame_factory = detected_frame_factory

    async def filter(self, pipe: AsyncIterator[Frame]) -> AsyncIterator[DetectedFrame]:
        async for detected_frame in self.detect(pipe):
            yield detected_frame

    async def detect(
        self, frames: AsyncIterator[Frame]
    ) -> AsyncIterator[DetectedFrame]:
        batch_size = _batch_size(self._model.ckpt_path or self.config.weights)
        pending: list = []
        async for frame in tqdm(
            frames,
            desc="Detected frames",
            unit=" frames",
            disable=self.disable_tqdm_logging(),
        ):
            if batch_size <= 1:
                yield self._predict(frame)
                continue
            pending.append(frame)
            if len(pending) >= batch_size:
                for detected in self._predict_batch(pending):
                    yield detected
                pending = []
        for detected in self._predict_batch(pending):
            yield detected

    def disable_tqdm_logging(self) -> bool:
        return log.level > logging.INFO

    def _predict(self, frame: Frame) -> DetectedFrame:
        if frame[FrameKeys.data] is None:
            return self._create_empty_detection(frame)

        return self._process_frame(frame)

    def _predict_batch(self, frames: list) -> list:
        """Run the model on several frames in one call; frames without image
        data get an empty detection."""
        with_data = [f for f in frames if f[FrameKeys.data] is not None]
        results = {}
        if with_data:
            predictions = self._model.predict(
                source=[f[FrameKeys.data] for f in with_data],
                conf=self.config.confidence,
                iou=self.config.iou,
                half=self.config.half_precision,
                imgsz=self.config.img_size,
                device=_inference_device(),
                stream=False,
                verbose=False,
                agnostic_nms=True,
            )
            for f, prediction in zip(with_data, predictions):
                # Boxes to the CPU first: reading them one by one on the GPU
                # waits for the GPU once per detection.
                results[id(f)] = self._create_detection_from_boxes(
                    f, prediction.boxes.cpu()
                )
        return [
            results[id(f)] if id(f) in results else self._create_empty_detection(f)
            for f in frames
        ]

    def _process_frame(self, frame: Frame) -> DetectedFrame:
        """Process a single frame and return detected objects."""
        model_predictions = self._model.predict(
            source=frame[FrameKeys.data],
            conf=self.config.confidence,
            iou=self.config.iou,
            half=self.config.half_precision,
            imgsz=self.config.img_size,
            device=_inference_device(),
            stream=False,
            verbose=False,
            agnostic_nms=True,
        )

        for prediction in model_predictions:
            return self._create_detection_from_boxes(frame, prediction.boxes)

        # Return empty detection if no predictions
        return self._create_empty_detection(frame)

    def _create_detection_from_boxes(self, frame: Frame, boxes: Boxes) -> DetectedFrame:
        """Convert raw detection boxes to a DetectedFrame with detected objects."""
        detections = self._detection_converter.convert(
            boxes,
            normalized=self.config.normalized,
            classification_mapping=self.classifications,
        )
        return self._detected_frame_factory.create(frame, detections=detections)

    def _create_empty_detection(self, frame: Frame) -> DetectedFrame:
        """Create a DetectedFrame with no detections."""
        return self._detected_frame_factory.create(frame, detections=[])

    def preload(self) -> None:
        model_name = Path(self.config.weights).name
        log.info(f"Preloading YOLO model '{model_name}...'")
        self._model.predict(
            source=None,
            conf=self.config.confidence,
            iou=self.config.iou,
            half=self.config.half_precision,
            imgsz=self.config.img_size,
            device=_inference_device(),
            stream=False,
            verbose=False,
            agnostic_nms=True,
        )
        log.info(f"YOLO model '{model_name}' loaded and ready for inference.'")


class YoloFactory(ObjectDetectorFactory):
    """
    A factory class responsible for creating YOLO object detection instances.

    This class provides functionalities for initializing a YOLO model using specified
    configurations and dependencies. It supports custom or pretrained model weights
    and handles the setup of various model parameters.

    Args:
        get_current_config (GetCurrentConfig): Use case to get current configuration.
        detection_converter (YoloDetectionConverter): Convert yolo detection results
            to `Detection` objects.
        detected_frame_factory (DetectedFrameFactory): Factory to create`DetectedFrame`
            objects.
    """

    def __init__(
        self,
        get_current_config: GetCurrentConfig,
        detection_converter: YoloDetectionConverter,
        detected_frame_factory: DetectedFrameFactory,
    ) -> None:
        self._get_current_config = get_current_config
        self._detection_converter = detection_converter
        self._detected_frame_factory = detected_frame_factory

    def create(self, config: DetectConfig) -> ObjectDetector:
        """
        Creates an object detection model using YOLO with the specified configuration.

        This method initializes a YOLOv8 model using the parameters provided in the
        DetectConfig instance. It determines whether the provided weights reference
        a custom file or a pretrained model. The method configures the model with
        confidence threshold, intersection over union (IoU) threshold, image size,
        and other properties as defined in the input configuration. Additionally,
        it logs the loading time and specifies whether the model is utilizing CUDA
        or operating in CPU mode. After successful initialization, the method
        returns the prepared object detection model.

        Args:
            config (DetectConfig): A configuration instance containing YOLO
                model parameters including weights path, thresholds, image size,
                and other initialization settings.

        Returns:
            ObjectDetector: An initialized YOLO object detection model ready
                for inference.
        """
        weights = config.yolo_config.weights
        log.info(f"Try loading model {weights}")
        t1 = perf_counter()
        is_custom = Path(weights).is_file()
        model = YoloDetector(
            model=self._load_model(weights),
            get_current_config=self._get_current_config,
            detection_converter=self._detection_converter,
            detected_frame_factory=self._detected_frame_factory,
        )
        t2 = perf_counter()

        model_source = "Custom" if is_custom else "Pretrained"
        model_type = "CUDA" if torch.cuda.is_available() else "CPU"
        runtime = round(t2 - t1)
        log.info(f"{model_source} {model_type} model loaded in {runtime} sec")

        model_success_msg = f"Model {weights} prepared"
        log.info(model_success_msg)

        return model

    def _load_model(self, weights: str | Path) -> YOLO:
        """Load a custom trained or a pretrained YOLOv8 model.

        Args:
            weights (str | Path): Either path to custom model weights or pretrained
                model.

        Returns:
            YOLOv8: the YOLOv8 model.

        """
        model = YOLO(model=_prefer_coreml(weights), task="detect")
        return model
