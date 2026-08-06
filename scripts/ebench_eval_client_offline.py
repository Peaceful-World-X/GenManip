#!/usr/bin/env python3
"""Unified offline EBench / GenManip eval client.

The EvalServer loop is shared across policy backends. Only model transport and
model-specific observation formatting differ between OpenPI and GigaBrain.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import os
import sys
import time
from typing import Any

import numpy as np


DEFAULT_EVAL_ENDPOINT = os.environ.get("EVAL_ENDPOINT", "http://127.0.0.1:8087")  # 默认仿真服务地址
STEP_TIMEOUT = 600.0  # 单步请求超时时间
RESET_TIMEOUT = 3000.0  # reset 请求超时时间
MAX_RECONNECTS = 3  # step 失败后的最大重连次数
RECONNECT_SLEEP = 2.0  # 重连前等待时间
GIGA_MODEL_TIMEOUT_MS = 600000  # GigaBrain 推理请求超时时间
GIGA_PING_TIMEOUT_MS = 15000  # GigaBrain ping 请求超时时间
BASE_ACTION_MODE = os.environ.get("BASE_ACTION_MODE", "").strip().lower()  # base 动作执行模式
CHUNK_BOUNDARY_SMOOTHING_STEPS = 5


ACTION_LAYOUT_SPECS = {
    "lift2_14d17d_first_gripper": {
        "action_dim": 17,
        "smooth_dims": np.r_[0:6, 7:13, 14:17],
        "base_slice": slice(14, 17),
    },
    "lift2_16d19d_four_gripper": {
        "action_dim": 19,
        "smooth_dims": np.r_[0:12, 16:19],
        "base_slice": slice(16, 19),
    },
}


# 解析单个 worker id
def parse_worker_id(s: str) -> str:
    parts = [x.strip() for x in s.split(",") if x.strip()]
    if len(parts) != 1:
        raise argparse.ArgumentTypeError("This client only supports one worker_id per process.")
    return parts[0]


# 解析 horizon，允许 None 表示完整输出
def parse_horizon(value: str | int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    value = value.strip()
    if value == "" or value.lower() == "none":
        return None
    return int(value)


# 规范化 EvalServer 地址
def normalize_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip()
    if not endpoint.startswith(("http://", "https://")):
        endpoint = "http://" + endpoint
    return endpoint.rstrip("/")


# 读取 observation 字段并给出清晰报错
def require_key(wobs: dict[str, Any], key: str, worker_id: str) -> Any:
    if key not in wobs:
        available = ", ".join(sorted(map(str, wobs.keys())))
        raise KeyError(
            f"worker {worker_id!r} observation missing key {key!r}. "
            f"Available keys: {available}"
        )
    return wobs[key]


# 判断服务端是否已无任务可分配给当前 worker
def has_no_assignable_task(obs: dict[str, Any], worker_id: str) -> bool:
    worker_data = obs.get(worker_id)
    return isinstance(worker_data, dict) and worker_data.get("obs") is None


# 将模型动作转为 numpy 数组
def numpy_action_chunk(action_chunk: Any) -> np.ndarray:
    if hasattr(action_chunk, "detach") and hasattr(action_chunk, "cpu"):
        action_chunk = action_chunk.detach().cpu().numpy()
    return np.asarray(action_chunk)


def get_action_layout_spec(action_layout: str) -> dict[str, Any]:
    try:
        return ACTION_LAYOUT_SPECS[action_layout]
    except KeyError as exc:
        raise ValueError(f"Unsupported EBench action layout: {action_layout!r}") from exc


def base_state_to_action_reference(state_base: Any) -> np.ndarray:
    """Convert simulator base state [x, y, yaw_rad] to model base action units."""
    reference = np.asarray(state_base, dtype=np.float32).reshape(-1).copy()
    if reference.shape != (3,):
        raise ValueError(f"state.base must have shape (3,), got {reference.shape}")
    if not np.isfinite(reference).all():
        raise ValueError("state.base contains NaN or Inf")
    reference[2] = np.rad2deg(reference[2])
    return reference


class ChunkBoundarySmoother:
    """Blend the start of each chunk with the last action sent previously."""

    def __init__(self, enabled: bool, transition_steps: int = CHUNK_BOUNDARY_SMOOTHING_STEPS):
        if transition_steps <= 0:
            raise ValueError("transition_steps must be positive")
        self.enabled = enabled
        self.transition_steps = transition_steps
        self.previous_action: np.ndarray | None = None
        self.chunk_index = 0

    def reset(self) -> None:
        self.previous_action = None
        self.chunk_index = 0

    def process(
        self,
        action_chunk: Any,
        horizon: int | None,
        action_layout: str,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        raw = numpy_action_chunk(action_chunk)
        if raw.ndim != 2:
            raise ValueError(f"Expected action_chunk shape (T, D), got {raw.shape}")

        usable_horizon = raw.shape[0] if horizon is None else min(horizon, raw.shape[0])
        if usable_horizon <= 0:
            raise ValueError(f"Empty action chunk from policy: shape={raw.shape}")

        spec = get_action_layout_spec(action_layout)
        if raw.shape[1] < spec["action_dim"]:
            raise ValueError(
                f"Expected EBench action dimension >= {spec['action_dim']}, got {raw.shape[1]}"
            )

        actions = np.array(raw[:usable_horizon], dtype=np.float32, copy=True)
        if not np.isfinite(actions).all():
            raise ValueError("Model action chunk contains NaN or Inf")

        previous = None if self.previous_action is None else self.previous_action.copy()
        if previous is not None and previous.shape != actions[0].shape:
            raise ValueError(
                "Previous action shape does not match current model output: "
                f"previous={previous.shape}, current={actions[0].shape}"
            )

        if self.enabled and previous is not None:
            dims = spec["smooth_dims"]
            raw_boundary_max = float(np.max(np.abs(actions[0, dims] - previous[dims])))
            transition_steps = min(self.transition_steps, len(actions))
            offset = previous[dims] - actions[0, dims]
            weights = np.arange(1, transition_steps + 1, dtype=np.float32) / transition_steps
            actions[:transition_steps, dims] += (1.0 - weights[:, None]) * offset[None, :]
            smoothed_boundary_max = float(np.max(np.abs(actions[0, dims] - previous[dims])))
            print(
                f"[SMOOTH] chunk={self.chunk_index} steps={transition_steps} "
                f"boundary_max={raw_boundary_max:.6f}->{smoothed_boundary_max:.6f}",
                flush=True,
            )
        elif self.enabled:
            print("[SMOOTH] chunk=0 initialized without boundary blending", flush=True)

        if self.enabled:
            self.previous_action = actions[-1].copy()
            self.chunk_index += 1
        return actions, previous


# 将 EBench 模型动作转为 GenManip 控制格式
def convert_ebench_action_chunk(
    action_chunk: Any,
    horizon: int | None,
    base_action_mode: str,
    action_layout: str = "lift2_16d19d_four_gripper",
    base_reference: Any | None = None,
) -> list[dict[str, Any]]:
    action_chunk = numpy_action_chunk(action_chunk)
    if action_chunk.ndim != 2:
        raise ValueError(f"Expected action_chunk shape (T, D), got {action_chunk.shape}")

    usable_horizon = action_chunk.shape[0] if horizon is None else min(horizon, action_chunk.shape[0])
    if usable_horizon <= 0:
        raise ValueError(f"Empty action chunk from policy: shape={action_chunk.shape}")

    actions: list[dict[str, Any]] = []
    if base_reference is None:
        last_base_motion = np.zeros(3, dtype=np.float32)
    else:
        last_base_motion = np.asarray(base_reference, dtype=np.float32).reshape(-1)
        if last_base_motion.shape != (3,):
            raise ValueError(f"base_reference must have shape (3,), got {last_base_motion.shape}")
        if not np.isfinite(last_base_motion).all():
            raise ValueError("base_reference contains NaN or Inf")

    for i in range(usable_horizon):
        action = np.asarray(action_chunk[i], dtype=np.float32)
        if action_layout == "lift2_14d17d_first_gripper":
            if action.shape[0] < 17:
                raise ValueError(f"Expected EBench action dimension >= 17, got {action.shape[0]}")
            base_action = action[14:17]
            joint = np.concatenate(
                [
                    action[:6],
                    np.repeat(action[6], 2),
                    action[7:13],
                    np.repeat(action[13], 2),
                ]
            ).astype(np.float32)
        elif action_layout == "lift2_16d19d_four_gripper":
            if action.shape[0] < 19:
                raise ValueError(f"Expected EBench action dimension >= 19, got {action.shape[0]}")
            gripper_joint = action[12:16]
            base_action = action[16:19]
            joint = np.concatenate(
                [
                    action[:6],
                    gripper_joint[0:2],
                    action[6:12],
                    gripper_joint[2:4],
                ]
            ).astype(np.float32)
        else:
            raise ValueError(f"Unsupported EBench action layout: {action_layout!r}")

        if base_action_mode == "delta":
            base_motion = base_action - last_base_motion
            last_base_motion = base_action.copy()
            base_is_rel = True
        elif base_action_mode == "absolute":
            base_motion = base_action
            base_is_rel = False
        else:
            raise ValueError(f"Unsupported base_action_mode: {base_action_mode}")

        actions.append(
            {
                "action": joint,
                "base_motion": base_motion.astype(np.float32),
                "control_type": "joint_position",
                "is_rel": False,
                "base_is_rel": base_is_rel,
            }
        )

    return actions


class PolicyClientBase:
    # 保存通用策略客户端配置
    def __init__(self, horizon: int | None, base_action_mode: str):
        self.horizon = horizon
        self.base_action_mode = base_action_mode

    # 单个 worker 推理，子类实现
    def infer_worker(self, obs: dict[str, Any], worker_id: str) -> list[dict[str, Any]]:
        raise NotImplementedError

    # 清空跨 chunk 的客户端状态
    def reset_episode(self) -> None:
        return None

    # 关闭策略客户端资源
    def close(self) -> None:
        return None


class OpenPIClient(PolicyClientBase):
    # 初始化 OpenPI websocket 客户端
    def __init__(
        self,
        model_host: str,
        model_port: int,
        horizon: int | None,
        base_action_mode: str,
    ):
        super().__init__(horizon=horizon, base_action_mode=base_action_mode)
        from openpi_client import websocket_client_policy

        self.client = websocket_client_policy.WebsocketClientPolicy(
            host=model_host,
            port=model_port,
        )

    # 构造 OpenPI 输入 observation
    def prep_input(self, obs: dict[str, Any], worker_id: str) -> dict[str, Any]:
        if worker_id not in obs:
            raise KeyError(f"worker_id {worker_id!r} not found in obs. obs keys={list(obs.keys())}")

        wobs = obs[worker_id].get("obs")
        if wobs is None:
            raise RuntimeError(f"worker {worker_id!r} returned obs=None")

        state_base = require_key(wobs, "state.base", worker_id)
        return {
            "images/head": require_key(wobs, "video.overlook_camera_view", worker_id),
            "images/hand_left": require_key(wobs, "video.left_camera_view", worker_id),
            "images/hand_right": require_key(wobs, "video.right_camera_view", worker_id),
            "states/joint": require_key(wobs, "state.joints", worker_id),
            "states/gripper": require_key(wobs, "state.gripper", worker_id),
            "states/base": state_base,
            "state.base": state_base,
            "prompt": require_key(wobs, "instruction", worker_id),
        }

    # 调用 OpenPI 并转换动作
    def infer_worker(self, obs: dict[str, Any], worker_id: str) -> list[dict[str, Any]]:
        policy_obs = self.prep_input(obs, worker_id)
        result = self.client.infer(policy_obs)
        if "actions" not in result:
            raise KeyError(f"openpi websocket result does not contain 'actions'. keys={list(result.keys())}")
        return convert_ebench_action_chunk(result["actions"], self.horizon, self.base_action_mode)

    # 关闭 OpenPI 客户端
    def close(self) -> None:
        close_fn = getattr(self.client, "close", None)
        if callable(close_fn):
            close_fn()


class TorchSerializer:
    # 将对象序列化为 torch 字节流
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        import torch

        buffer = BytesIO()
        torch.save(data, buffer)
        return buffer.getvalue()

    # 从 torch 字节流反序列化对象
    @staticmethod
    def from_bytes(data: bytes) -> Any:
        import torch

        buffer = BytesIO(data)
        return torch.load(buffer, map_location="cpu", weights_only=False)


class RobotInferenceClient:
    # 初始化 GigaBrain ZMQ 客户端
    def __init__(
        self,
        host: str,
        port: int,
        timeout_ms: int = 600000,
        ping_timeout_ms: int = 15000,
    ):
        import zmq

        self.zmq = zmq
        self.host = host
        self.port = port
        self.ping_timeout_ms = ping_timeout_ms
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.IMMEDIATE, 1)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        self.socket.connect(f"tcp://{host}:{port}")

    # 短超时检查 GigaBrain 服务可用性
    def ping(self) -> Any:
        old_recv_timeout = self.socket.getsockopt(self.zmq.RCVTIMEO)
        old_send_timeout = self.socket.getsockopt(self.zmq.SNDTIMEO)
        self.socket.setsockopt(self.zmq.RCVTIMEO, self.ping_timeout_ms)
        self.socket.setsockopt(self.zmq.SNDTIMEO, self.ping_timeout_ms)
        try:
            return self.call_endpoint("ping", requires_input=False)
        finally:
            self.socket.setsockopt(self.zmq.RCVTIMEO, old_recv_timeout)
            self.socket.setsockopt(self.zmq.SNDTIMEO, old_send_timeout)

    # 调用 GigaBrain ZMQ endpoint
    def call_endpoint(self, endpoint: str, data: dict | None = None, requires_input: bool = True) -> Any:
        request: dict[str, Any] = {"endpoint": endpoint}
        if requires_input:
            request["data"] = data

        try:
            self.socket.send(TorchSerializer.to_bytes(request))
            message = self.socket.recv()
        except self.zmq.Again as exc:
            timeout_ms = self.socket.getsockopt(self.zmq.RCVTIMEO)
            raise TimeoutError(
                f"Timed out calling GigaBrain endpoint {endpoint!r} at "
                f"tcp://{self.host}:{self.port} after {timeout_ms} ms. "
                "Check that inference_server.py is running, started with --host 0.0.0.0 "
                "when cross-machine, and that --model_host/--model_port point to it."
            ) from exc
        if message == b"ERROR":
            raise RuntimeError("GigaBrain server returned ERROR")
        return TorchSerializer.from_bytes(message)

    # 调用 GigaBrain 推理接口
    def inference(self, observations: dict[str, Any]) -> Any:
        return self.call_endpoint("inference", observations)

    # 读取 GigaBrain 服务端元信息
    def metadata(self) -> Any:
        return self.call_endpoint("metadata", requires_input=False)

    # 关闭 ZMQ 连接
    def close(self) -> None:
        self.socket.close(linger=0)
        self.context.term()


class GigaBrainClient(PolicyClientBase):
    # 初始化 GigaBrain 策略客户端
    def __init__(
        self,
        model_host: str,
        model_port: int,
        horizon: int | None,
        base_action_mode: str,
        smooth_chunk_boundary: bool,
    ):
        super().__init__(horizon=horizon, base_action_mode=base_action_mode)
        self.client = RobotInferenceClient(
            host=model_host,
            port=model_port,
            timeout_ms=GIGA_MODEL_TIMEOUT_MS,
            ping_timeout_ms=GIGA_PING_TIMEOUT_MS,
        )
        self.state_dim: int | None = None
        self.action_dim: int | None = None
        self.action_layout = "lift2_16d19d_four_gripper"
        self.boundary_smoother = ChunkBoundarySmoother(enabled=smooth_chunk_boundary)

    # 将图像转为 GigaBrain 需要的 CHW float tensor
    @staticmethod
    def _to_chw_float_image(image: Any) -> Any:
        import torch

        arr = np.asarray(image)
        if arr.ndim != 3:
            raise ValueError(f"Expected image shape (H,W,C) or (C,H,W), got {arr.shape}")

        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            chw = arr
        else:
            chw = np.transpose(arr, (2, 0, 1))

        tensor = torch.as_tensor(chw, dtype=torch.float32)
        if tensor.numel() and tensor.max().item() > 1.5:
            tensor = tensor / 255.0
        return tensor.contiguous()

    # 将状态转为 GigaBrain 需要的 float tensor
    @staticmethod
    def _to_float_state(value: Any) -> Any:
        import torch

        return torch.as_tensor(np.asarray(value, dtype=np.float32), dtype=torch.float32).reshape(-1)

    # 构造 GigaBrain 输入 observation
    def prep_input(self, obs: dict[str, Any], worker_id: str) -> dict[str, Any]:
        if worker_id not in obs:
            raise KeyError(f"worker_id {worker_id!r} not found in obs. obs keys={list(obs.keys())}")

        wobs = obs[worker_id].get("obs")
        if wobs is None:
            raise RuntimeError(f"worker {worker_id!r} returned obs=None")

        joints = np.asarray(require_key(wobs, "state.joints", worker_id), dtype=np.float32).reshape(-1)
        gripper = np.asarray(require_key(wobs, "state.gripper", worker_id), dtype=np.float32).reshape(-1)
        if self.action_layout == "lift2_14d17d_first_gripper":
            if joints.shape[0] != 12 or gripper.shape[0] < 3:
                raise ValueError(
                    f"worker {worker_id!r} expected joints/gripper dims 12/4, "
                    f"got {joints.shape[0]}/{gripper.shape[0]}"
                )
            state_parts = [joints[:6], gripper[0:1], joints[6:12], gripper[2:3]]
        else:
            state_parts = [joints, gripper]
        if self.state_dim is not None and self.state_dim >= 19:
            state_base = np.asarray(require_key(wobs, "state.base", worker_id), dtype=np.float32).reshape(-1)
            if state_base.shape[0] != 3:
                raise ValueError(f"worker {worker_id!r} expected state.base dim 3, got {state_base.shape}")
            state_parts.append(state_base)
        state = np.concatenate(state_parts)
        if self.state_dim is not None and state.shape[0] != self.state_dim:
            raise ValueError(f"worker {worker_id!r} expected observation.state dim {self.state_dim}, got {state.shape[0]}")

        return {
            "observation.images.cam_high": self._to_chw_float_image(
                require_key(wobs, "video.overlook_camera_view", worker_id)
            ),
            "observation.images.cam_left_wrist": self._to_chw_float_image(
                require_key(wobs, "video.left_camera_view", worker_id)
            ),
            "observation.images.cam_right_wrist": self._to_chw_float_image(
                require_key(wobs, "video.right_camera_view", worker_id)
            ),
            "observation.state": self._to_float_state(state),
            "task": require_key(wobs, "instruction", worker_id),
        }

    # 调用 GigaBrain 并转换动作
    def infer_worker(self, obs: dict[str, Any], worker_id: str) -> list[dict[str, Any]]:
        policy_obs = self.prep_input(obs, worker_id)
        start = time.time()
        result = self.client.inference(policy_obs)
        print(f"[MODEL] worker={worker_id} inference returned in {time.time() - start:.3f}s", flush=True)

        if isinstance(result, dict):
            if "actions" in result:
                action_chunk = result["actions"]
            elif "action" in result:
                action_chunk = result["action"]
            else:
                raise KeyError(f"GigaBrain result dict has no action key. keys={list(result.keys())}")
        else:
            action_chunk = result

        if not self.boundary_smoother.enabled:
            return convert_ebench_action_chunk(
                action_chunk,
                self.horizon,
                self.base_action_mode,
                self.action_layout,
            )

        smoothed_chunk, previous_action = self.boundary_smoother.process(
            action_chunk,
            self.horizon,
            self.action_layout,
        )
        base_reference = None
        if self.base_action_mode == "delta":
            spec = get_action_layout_spec(self.action_layout)
            if previous_action is None:
                wobs = obs[worker_id].get("obs")
                if wobs is None:
                    raise RuntimeError(f"worker {worker_id!r} returned obs=None")
                base_reference = base_state_to_action_reference(
                    require_key(wobs, "state.base", worker_id)
                )
            else:
                base_reference = previous_action[spec["base_slice"]]
        return convert_ebench_action_chunk(
            smoothed_chunk,
            None,
            self.base_action_mode,
            self.action_layout,
            base_reference=base_reference,
        )

    # episode 切换或重连后不得复用上一条轨迹的动作
    def reset_episode(self) -> None:
        self.boundary_smoother.reset()

    # 检查 GigaBrain 服务连接
    def ping(self) -> Any:
        ping_result = self.client.ping()
        metadata = self.client.metadata()
        if isinstance(metadata, dict):
            raw_state_dim = metadata.get("state_dim", metadata.get("state_input_dim"))
            if raw_state_dim is not None:
                self.state_dim = int(raw_state_dim)
            raw_action_dim = metadata.get("action_dim", metadata.get("action_output_dim"))
            if raw_action_dim is not None:
                self.action_dim = int(raw_action_dim)
            raw_layout = metadata.get("ebench_action_layout")
            if raw_layout is not None:
                self.action_layout = str(raw_layout)
            elif self.state_dim == 14 and self.action_dim == 17:
                self.action_layout = "lift2_14d17d_first_gripper"
            print(
                "[INFO] GigaBrain metadata "
                f"state_dim={self.state_dim}, action_dim={self.action_dim}, "
                f"action_layout={self.action_layout}",
                flush=True,
            )
        return ping_result

    # 关闭 GigaBrain 客户端
    def close(self) -> None:
        self.client.close()


# 构造 GenManip EvalClient
def build_eval_client(args: argparse.Namespace) -> Any:
    from genmanip_client import EvalClient
    return EvalClient(
        base_url=args.eval_endpoint,
        worker_ids=[args.worker_id],
        run_id=args.run_id,
        token=args.eval_token or None,
        save_result=False,
        save_process=False,
        step_timeout=STEP_TIMEOUT,
        reset_timeout=RESET_TIMEOUT,
    )


# 根据 backend 构造策略客户端
def build_policy_client(args: argparse.Namespace, base_action_mode: str) -> PolicyClientBase:
    if args.backend == "openpi":
        return OpenPIClient(
            model_host=args.model_host,
            model_port=args.model_port,
            horizon=args.horizon,
            base_action_mode=base_action_mode,
        )
    if args.backend == "gigabrain":
        return GigaBrainClient(
            model_host=args.model_host,
            model_port=args.model_port,
            horizon=args.horizon,
            base_action_mode=base_action_mode,
            smooth_chunk_boundary=args.smooth_chunk_boundary,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified local/offline EBench eval client for GenManip EvalServer."
    )
    parser.add_argument(
        "--backend",
        choices=("openpi", "gigabrain"),
        default=os.environ.get("POLICY_BACKEND", "openpi"),
        help="Policy backend to call. Defaults to $POLICY_BACKEND or openpi.",
    )
    parser.add_argument(
        "--worker_id",
        "--worker_ids",
        dest="worker_id",
        type=parse_worker_id,
        default="0",
        help="Single worker ID for this client process.",
    )
    parser.add_argument(
        "--eval_endpoint",
        "--endpoint",
        dest="eval_endpoint",
        type=str,
        default=DEFAULT_EVAL_ENDPOINT,
        help="EvalServer endpoint. Defaults to $EVAL_ENDPOINT or http://127.0.0.1:8087",
    )
    parser.add_argument("--run_id", type=str, default=os.environ.get("RUN_ID", ""))
    parser.add_argument(
        "--eval_token",
        type=str,
        default=os.environ.get("EVAL_TOKEN", os.environ.get("EBENCH_SUBMIT_TOKEN", "")),
        help="Online EvalServer bearer token. Defaults to $EVAL_TOKEN or $EBENCH_SUBMIT_TOKEN.",
    )
    parser.add_argument("--model_host", type=str, default=os.environ.get("MODEL_HOST", "127.0.0.1"))
    parser.add_argument("--model_port", type=int, default=int(os.environ.get("MODEL_PORT", "8000")))
    parser.add_argument("--horizon", type=parse_horizon, default=parse_horizon(os.environ.get("HORIZON", "10")))
    parser.add_argument(
        "--smooth-chunk-boundary",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Smooth the first five joint/base actions of each new GigaBrain chunk. "
            "Disabled by default; gripper actions are never smoothed."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.eval_endpoint = normalize_endpoint(args.eval_endpoint)
    args.model_host = args.model_host.strip()
    if not args.model_host:
        raise ValueError("--model_host is empty. Set MODEL_HOST or pass --model_host.")

    if BASE_ACTION_MODE not in ("delta", "absolute"):
        raise ValueError("BASE_ACTION_MODE must be set to 'delta' or 'absolute'.")
    if args.smooth_chunk_boundary and args.backend != "gigabrain":
        raise ValueError("--smooth-chunk-boundary is only supported with --backend gigabrain.")
    protocol = "tcp" if args.backend == "gigabrain" else "ws"

    print("=" * 80)
    print("ebench_eval_client_offline.py")
    print(f"Backend       : {args.backend}")
    print(f"Eval endpoint : {args.eval_endpoint}")
    print(f"Worker ID     : {args.worker_id}")
    print(f"Run ID        : {args.run_id or '<empty>'}")
    print(f"Model server  : {protocol}://{args.model_host}:{args.model_port}")
    print(f"Horizon       : {args.horizon if args.horizon is not None else 'full'}")
    print(f"Base mode     : {BASE_ACTION_MODE}")
    print(f"Chunk smooth  : {'on (5-step linear)' if args.smooth_chunk_boundary else 'off'}")
    print("=" * 80, flush=True)

    eval_client: Any | None = None
    policy_client: PolicyClientBase | None = None
    reconnect_count = 0
    total_executed_steps = 0

    try:
        policy_client = build_policy_client(args, BASE_ACTION_MODE)
        if args.backend == "gigabrain":
            print("[INFO] Pinging GigaBrain model server...", flush=True)
            ping_result = policy_client.ping()  # type: ignore[attr-defined]
            print(f"[INFO] Connected to GigaBrain model server: {ping_result}", flush=True)
        else:
            print("[INFO] Connected to OpenPI model server", flush=True)

        eval_client = build_eval_client(args)
        print(f"[INFO] Created eval client for worker {args.worker_id}", flush=True)

        obs = eval_client.reset()
        policy_client.reset_episode()
        print(f"[RESET] received obs for workers {list(obs.keys())}", flush=True)
        if has_no_assignable_task(obs, args.worker_id):
            print(
                f"[INFO] worker {args.worker_id!r} 已经没有可分配的任务，客户端正常结束。",
                flush=True,
            )
            return 0
        eval_finished = False

        while not eval_finished:
            if args.worker_id not in obs:
                raise RuntimeError(f"worker {args.worker_id!r} not found in obs: {list(obs.keys())}")
            worker_actions = policy_client.infer_worker(obs, args.worker_id)
            action_chunk = [{args.worker_id: action} for action in worker_actions]
            try:
                start = time.time()
                obs, eval_finished = eval_client.step(action_chunk)
                elapsed = time.time() - start
                total_executed_steps += len(action_chunk)
                reconnect_count = 0
                print(
                    f"[STEP] sent_chunk={len(action_chunk)} "
                    f"total_steps={total_executed_steps} "
                    f"elapsed={elapsed:.3f}s "
                    f"done={eval_finished}",
                    flush=True,
                )
            except Exception as exc:
                reconnect_count += 1
                print(
                    f"[WARN] eval step failed ({reconnect_count}/{MAX_RECONNECTS}): {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                if reconnect_count > MAX_RECONNECTS:
                    raise

                try:
                    eval_client.close()
                except Exception as close_exc:
                    print(f"[WARN] close after failure also failed: {close_exc}", file=sys.stderr)

                time.sleep(RECONNECT_SLEEP)
                eval_client = build_eval_client(args)
                obs = eval_client.reset()
                policy_client.reset_episode()
                if has_no_assignable_task(obs, args.worker_id):
                    print(
                        f"[INFO] worker {args.worker_id!r} 已经没有可分配的任务，客户端正常结束。",
                        flush=True,
                    )
                    return 0

        print("[INFO] Evaluation loop finished.", flush=True)
        return 0

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.", flush=True)
        return 130

    finally:
        if eval_client is not None:
            eval_client.close()
        if policy_client is not None:
            policy_client.close()


if __name__ == "__main__":
    raise SystemExit(main())
