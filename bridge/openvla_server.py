#!/usr/bin/env python3
"""Minimal HTTP inference server for an OpenVLA checkpoint.

Run this file in the conda environment that contains OpenVLA and
Transformers.  Isaac Sim stays in its own Python process and sends an RGB
image plus the LIBERO instruction to ``POST /predict``.

The server returns the unnormalised seven-element OpenVLA action.  Unit
conversion, gripper convention, frame calibration, IK, and robot commands
remain on the Isaac/robot side where they can be inspected and tested.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image


LOGGER = logging.getLogger("OpenVLAServer")

# The raw Isaac agentview is 640x480 while the native LIBERO policy view is
# square and visually tighter. Retain square aspect normalization and use a
# single server-authoritative zoom crop. An area of 0.70 corresponds to a
# conservative linear enlargement of about 1.20x (1 / sqrt(0.70)).
#
# This is an image-space change only. It does not change the USD camera pose,
# quaternion, FOV, robot/object poses, depth preview, or physics.
OPENVLA_LIBERO_CROP_AREA = 0.70
OPENVLA_LIBERO_IMAGE_SIZE = 224


def preprocess_openvla_image(
    image: Image.Image,
    *,
    center_crop: bool,
    square_crop: bool,
    center_crop_area: float = OPENVLA_LIBERO_CROP_AREA,
    output_size: int = OPENVLA_LIBERO_IMAGE_SIZE,
    policy_crop: dict[str, Any] | None = None,
) -> Image.Image:
    """Match the official OpenVLA-LIBERO image preprocessing.

    The bridge first normalizes a non-square raw camera frame to the square
    LIBERO policy aspect ratio, then applies one calibrated center crop and
    resizes the result to 224x224 before passing it to the OpenVLA processor.
    Cropping each dimension by sqrt(center_crop_area), rather than by the
    area value itself, preserves the requested crop *area*.
    """

    image = image.convert("RGB")

    if policy_crop is not None:
        image = crop_policy_fov(image, policy_crop)

    # The official LIBERO evaluator renders a square 256x256 agentview image.
    # For the D405 policy profile, ``crop_policy_fov`` already selected the
    # rectangular 45x45-degree optical ROI. Keep that rectangle and let the
    # final policy resize map it to the square model input; an additional
    # square crop would narrow the horizontal FOV and break the requested
    # camera correspondence. The normal profiles retain their old behavior.
    if square_crop and policy_crop is None:
        width, height = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))

    if not center_crop:
        return image

    if output_size < 1:
        raise ValueError(f"output_size must be positive, got {output_size}")

    try:
        crop_area = float(center_crop_area)
    except (TypeError, ValueError) as error:
        raise ValueError("center_crop_area must be a finite value in (0, 1]") from error
    if not math.isfinite(crop_area) or not 0.0 < crop_area <= 1.0:
        raise ValueError("center_crop_area must be a finite value in (0, 1]")

    crop_side_fraction = math.sqrt(crop_area)
    width, height = image.size
    crop_width = max(1, min(width, int(round(width * crop_side_fraction))))
    crop_height = max(1, min(height, int(round(height * crop_side_fraction))))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    right = left + crop_width
    bottom = top + crop_height

    cropped = image.crop((left, top, right, bottom))
    return cropped.resize(
        (int(output_size), int(output_size)),
        resample=Image.Resampling.BILINEAR,
    )


def crop_policy_fov(image: Image.Image, policy_crop: dict[str, Any]) -> Image.Image:
    """Crop a raw pinhole image to a requested effective field of view.

    This keeps the USD/D405 camera's optical FOV unchanged.  It only selects
    a central RGB ROI before the normal OpenVLA LIBERO crop.  The caller sends
    the source and target horizontal/vertical FOV values in degrees so this
    operation is explicit and cannot silently depend on the input aspect
    ratio.
    """

    required = (
        "source_horizontal_fov_deg",
        "source_vertical_fov_deg",
        "target_horizontal_fov_deg",
        "target_vertical_fov_deg",
    )
    try:
        source_h, source_v, target_h, target_v = (
            float(policy_crop[key]) for key in required
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "policy_crop must contain finite source/target horizontal and "
            "vertical FOV values"
        ) from error

    values = (source_h, source_v, target_h, target_v)
    if not all(math.isfinite(value) and 0.0 < value < 179.0 for value in values):
        raise ValueError(f"policy_crop FOV values are invalid: {values}")
    if target_h > source_h or target_v > source_v:
        raise ValueError(
            "policy_crop target FOV cannot exceed source FOV: "
            f"source=({source_h},{source_v}) target=({target_h},{target_v})"
        )

    image = image.convert("RGB")
    width, height = image.size
    width_fraction = math.tan(math.radians(target_h) * 0.5) / math.tan(
        math.radians(source_h) * 0.5
    )
    height_fraction = math.tan(math.radians(target_v) * 0.5) / math.tan(
        math.radians(source_v) * 0.5
    )
    crop_width = max(1, min(width, int(round(width * width_fraction))))
    crop_height = max(1, min(height, int(round(height * height_fraction))))

    # Preserve the requested horizontal/vertical FOV rectangle. The normal
    # OpenVLA preprocessing resizes this ROI to 224x224, just as the native
    # LIBERO evaluator turns its square camera image into the policy tensor.
    # This is an image-space operation only; the USD camera remains at the
    # D405 optical FOV and no world/object/physics state is changed.
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return image.crop((left, top, left + crop_width, top + crop_height))


def encode_rgb_png_base64(image: Image.Image) -> str:
    """Encode the exact RGB image passed to the OpenVLA processor."""

    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class OpenVLAInference:
    """Load an OpenVLA model once and provide thread-safe inference."""

    def __init__(
        self,
        *,
        model_name: str,
        unnorm_key: str,
        device: str,
        dtype_name: str,
        trust_remote_code: bool,
        center_crop: bool,
        square_crop: bool,
        center_crop_area: float,
        image_size: int,
    ) -> None:
        # Heavy imports are delayed so --help and the health endpoint remain
        # usable even when this file is inspected outside the OpenVLA env.
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        self.torch = torch
        self.unnorm_key = str(unnorm_key)
        self.center_crop = bool(center_crop)
        self.square_crop = bool(square_crop)
        self.center_crop_area = float(center_crop_area)
        if not math.isfinite(self.center_crop_area) or not 0.0 < self.center_crop_area <= 1.0:
            raise ValueError("center_crop_area must be a finite value in (0, 1]")
        self.image_size = int(image_size)
        if self.image_size < 1:
            raise ValueError("image_size must be positive")
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype_name == "auto":
            dtype_name = "bfloat16" if self.device.startswith("cuda") else "float32"
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if dtype_name not in dtype_map:
            raise ValueError("dtype must be auto, float32, float16, or bfloat16")
        self.dtype = dtype_map[dtype_name]

        LOGGER.info("loading processor: %s", model_name)
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
        )
        LOGGER.info("loading model: %s", model_name)
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        if self.device.startswith("cuda"):
            load_kwargs["torch_dtype"] = self.dtype
            # Let Accelerate place the model while keeping the request tensors
            # on CUDA.  The official OpenVLA examples use either this form or
            # a full .to("cuda:0") load for an unquantised checkpoint.
            load_kwargs["device_map"] = "auto"
        self.model = AutoModelForVision2Seq.from_pretrained(model_name, **load_kwargs)
        if not self.device.startswith("cuda"):
            self.model.to(self.device, dtype=self.dtype)
        self.model.eval()
        self.lock = threading.Lock()
        LOGGER.info(
            "OpenVLA ready: device=%s dtype=%s unnorm_key=%s "
            "center_crop=%s square_crop=%s crop_area=%.2f image_size=%dx%d",
            self.device,
            dtype_name,
            self.unnorm_key,
            self.center_crop,
            self.square_crop,
            self.center_crop_area,
            self.image_size,
            self.image_size,
        )

    def predict(
        self,
        image_bytes: bytes,
        instruction: str,
        policy_crop: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, Image.Image]:
        image = preprocess_openvla_image(
            Image.open(io.BytesIO(image_bytes)),
            center_crop=self.center_crop,
            square_crop=self.square_crop,
            center_crop_area=self.center_crop_area,
            output_size=self.image_size,
            policy_crop=policy_crop,
        )
        # Match the prompt form used by the official OpenVLA-LIBERO evaluator.
        prompt = f"In: What action should the robot take to {instruction.strip().lower()}?\nOut:"
        inputs = self.processor(prompt, image)

        # BatchFeature.to supports the dtype argument in common Transformers
        # versions.  Keep a fallback for older versions used in OpenVLA envs.
        try:
            inputs = inputs.to(self.device, dtype=self.dtype)
        except TypeError:
            inputs = inputs.to(self.device)
            inputs = {
                key: value.to(dtype=self.dtype)
                if hasattr(value, "dtype") and self.torch.is_floating_point(value)
                else value
                for key, value in inputs.items()
            }

        with self.lock, self.torch.inference_mode():
            action = self.model.predict_action(
                **inputs,
                unnorm_key=self.unnorm_key,
                do_sample=False,
            )
        if hasattr(action, "detach"):
            action = action.detach().float().cpu().numpy()
        values = np.asarray(action, dtype=np.float32).reshape(-1)
        if values.size != 7:
            raise RuntimeError(f"OpenVLA returned {values.size} values instead of 7")
        if not np.all(np.isfinite(values)):
            raise RuntimeError("OpenVLA returned NaN or infinity")
        # ``image`` is the RGB PIL image handed to ``self.processor``.  Return
        # it to the bridge as a lossless preview so the user can inspect the
        # exact policy input rather than only the original camera frame.
        return values, image


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "OpenVLAHTTP/1.0"

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path.rstrip("/") == "/health":
            inference = self.server.inference  # type: ignore[attr-defined]
            self._json(
                200,
                {
                    "ok": True,
                    "service": "openvla",
                    "center_crop": bool(inference.center_crop),
                    "square_crop": bool(inference.square_crop),
                    "image_size": int(inference.image_size),
                    "crop_area": float(inference.center_crop_area),
                    "linear_zoom": (
                        float(1.0 / math.sqrt(inference.center_crop_area))
                        if inference.center_crop
                        else 1.0
                    ),
                    "preprocess_owner": "server_only",
                    "returns_processed_rgb": True,
                    "supports_policy_crop": True,
                    # Official OpenVLA-LIBERO evaluation normalizes the
                    # gripper to [0, 1] and then flips it before env.step:
                    # 0 means close and 1 means open at this HTTP boundary.
                    "gripper_convention": "openvla_libero_0_close_1_open",
                },
            )
            return
        self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path.rstrip("/") != "/predict":
            self._json(404, {"ok": False, "error": "not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0 or content_length > 16 * 1024 * 1024:
                raise ValueError("request body must be between 1 byte and 16 MiB")
            request = json.loads(self.rfile.read(content_length).decode("utf-8"))
            instruction = str(request["instruction"]).strip()
            image_b64 = str(request["image_base64"])
            if not instruction:
                raise ValueError("instruction is empty")
            image_bytes = base64.b64decode(image_b64, validate=True)
            policy_crop = request.get("policy_crop")
            if policy_crop is not None and not isinstance(policy_crop, dict):
                raise ValueError("policy_crop must be a JSON object when provided")
            action, openvla_image = self.server.inference.predict(  # type: ignore[attr-defined]
                image_bytes,
                instruction,
                policy_crop=policy_crop,
            )
            self._json(
                200,
                {
                    "ok": True,
                    "action": action.tolist(),
                    "action_format": "[dx,dy,dz,drx,dry,drz,gripper]",
                    "unnorm_key": self.server.inference.unnorm_key,  # type: ignore[attr-defined]
                    "gripper_convention": "openvla_libero_0_close_1_open",
                    "openvla_rgb_base64": encode_rgb_png_base64(openvla_image),
                    "openvla_rgb_format": "png_rgb_before_processor_tensorization",
                    "openvla_rgb_size": [openvla_image.width, openvla_image.height],
                    "policy_crop_applied": policy_crop is not None,
                    "request_frame_id": request.get("frame_id"),
                    "request_sim_step": request.get("sim_step"),
                },
            )
        except Exception as error:  # keep the HTTP process alive for recovery
            LOGGER.exception("prediction failed")
            self._json(500, {"ok": False, "error": str(error)})

    def log_message(self, fmt: str, *args: Any) -> None:
        LOGGER.info("%s - %s", self.address_string(), fmt % args)


class OpenVLAServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], inference: OpenVLAInference):
        super().__init__(address, RequestHandler)
        self.inference = inference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openvla/openvla-7b-finetuned-libero-spatial")
    parser.add_argument("--unnorm-key", default="libero_spatial")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument(
        "--center-crop",
        dest="center_crop",
        action="store_true",
        default=True,
        help="apply the server-authoritative calibrated LIBERO crop",
    )
    parser.add_argument(
        "--no-center-crop",
        dest="center_crop",
        action="store_false",
        help="disable the server-authoritative LIBERO crop for an A/B comparison",
    )
    parser.add_argument(
        "--square-crop",
        dest="square_crop",
        action="store_true",
        default=True,
        help="center-crop non-square bridge RGB frames before OpenVLA preprocessing",
    )
    parser.add_argument(
        "--no-square-crop",
        dest="square_crop",
        action="store_false",
        help="preserve the incoming aspect ratio for an A/B comparison",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=OPENVLA_LIBERO_IMAGE_SIZE,
        help="square image size passed to the OpenVLA processor when center cropping",
    )
    parser.add_argument(
        "--center-crop-area",
        type=float,
        default=OPENVLA_LIBERO_CROP_AREA,
        help=(
            "fraction of the square-normalized RGB area retained by the "
            "single server crop (default: 0.70; smaller means more zoom)"
        ),
    )
    parser.add_argument("--no-trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    inference = OpenVLAInference(
        model_name=args.model,
        unnorm_key=args.unnorm_key,
        device=args.device,
        dtype_name=args.dtype,
        trust_remote_code=not args.no_trust_remote_code,
        center_crop=args.center_crop,
        square_crop=args.square_crop,
        center_crop_area=args.center_crop_area,
        image_size=args.image_size,
    )
    server = OpenVLAServer((args.host, args.port), inference)
    LOGGER.info("listening on http://%s:%d", args.host, args.port)
    LOGGER.info("health: GET /health; inference: POST /predict")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("stopping")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
