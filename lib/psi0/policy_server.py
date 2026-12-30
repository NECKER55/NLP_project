"""Psi0 as the experiments use it: the server of the authors (psi.deploy.serve_psi0_simple) plus episodes, seeds and activation recording.

The model is never called directly: every inference goes through the same code that serves the SIMPLE simulator
(image transforms, state normalization, flow sampling, real-time chunking, action denormalization), so an
offline run on recorded data and a rollout in the simulator see the same policy.
"""

import argparse
import json
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse

from psi.deploy.helpers import RequestMessage, ResponseMessage
from psi.deploy.serve_psi0_simple import Server

from psi0.activations import Psi0ActivationRecorder

DEFAULT_PORT = 22085  # the port of the authors' serve scripts
IMAGE_KEY = "rgb_head_stereo_left"  # name the SIMPLE client gives to the head camera
SAMPLING_METHODS = ("predict_action", "predict_action_with_rtc_flow", "predict_action_with_training_rtc_flow")  # the samplers of Psi0Model the authors' server calls


class HarnessServer(Server):
    """The authors' Psi0 server, with what a benchmark needs around every episode.

    An episode is: begin_episode(seed), any number of inferences (act in process, or POST /act from the
    simulator), end_episode(path, metadata). The activations of the inferences in between are recorded
    if a recorder was requested.

    With a recorder, every call also stores two arrays next to the activations, the inputs of the two failure signals
    that need no training (see lib/track6/accel.py):
        action_chunk        (Tp, Da) the predicted chunk, normalized (the space the model samples in, every joint on the
                            same scale), all Tp rows, not only the Ta executed ones: consecutive chunks overlap when Ta < Tp;
        action_dispersion   scalar, with uncertainty_samples = K > 1: K chunks are sampled for the same request (the
                            executed one plus K - 1 from other noise), and this is the standard deviation across them,
                            averaged over rows and action dimensions. NaN with K = 1;
        denoise_velocities  (S, Tp, Da) the output of the action expert at each of the S denoising steps of the executed
                            chunk (the velocity of the flow, normalized space), the input of the accel signal
                            (lib/track6/accel.py). The extra samples of the dispersion are not recorded.
    """

    def __init__(self, run_dir: Path, ckpt_step: int | str = 40000, device: str = "cuda:0", rtc: bool = False,
                 action_exec_horizon: int | None = None, num_inference_steps: int = 10, recorder_args: argparse.Namespace | None = None,
                 instruction: str | None = None, uncertainty_samples: int = 1):
        """Load the checkpoint.

        Preconditions:
            - env.sh has been sourced; a CUDA GPU is available.
            - run_dir is a Psi0 run folder (argv.txt, run_config.json, checkpoints/ckpt_<ckpt_step>/model.safetensors).
            - With rtc, action_exec_horizon is smaller than the action chunk of the checkpoint.
            - recorder_args, if given, comes from a parser on which Psi0ActivationRecorder.add_args was called.
            - instruction, if given, replaces the instruction of every request (see add_args).
            - uncertainty_samples >= 1.

        Postconditions:
            - The model is on device, in eval mode; self.recorder is attached to it, or None.
            - No episode is open: the first inference behaves as the first of an episode.
            - The executed actions do not depend on uncertainty_samples: the extra samples are drawn with the random state
              saved and restored around them, and the recorder ignores them.
        """
        super().__init__("psi0", Path(run_dir), ckpt_step, device, enable_rtc=rtc, action_exec_horizon=action_exec_horizon,
                         num_inference_steps=num_inference_steps)
        self.recorder = Psi0ActivationRecorder.from_args(self.model, recorder_args) if recorder_args is not None else None
        self.step = 0  # environment step of the next inference: every call returns Ta actions and the client runs them all
        self.last_instruction = ""
        self.instruction = instruction
        self.calls = 0
        if uncertainty_samples < 1:
            raise ValueError(f"uncertainty_samples must be >= 1, got {uncertainty_samples}")
        self.uncertainty_samples = uncertainty_samples
        self._samples: list[np.ndarray] = []  # normalized chunks (Tp, Da) of the last inference, the executed one first
        self._velocities: list[np.ndarray] = []  # outputs of the action expert at each denoising step of the executed chunk
        for name in SAMPLING_METHODS:
            if hasattr(self.model, name):
                setattr(self.model, name, self._sampler(getattr(self.model, name)))

    def _sampler(self, sample):
        """Wrap a sampler of the model: keep the chunk it returns and draw the extra samples of the uncertainty."""
        def keep_velocity(module, args, output):
            self._velocities.append(output.action.reshape(-1, self.Da).float().cpu().numpy())

        def wrapped(**kwargs):
            self._velocities = []
            handle = self.model.action_header.register_forward_hook(keep_velocity)  # only reads: the actions are unchanged
            try:
                chunk = sample(**kwargs)
            finally:
                handle.remove()
            self._samples = [chunk.reshape(-1, self.Da).float().cpu().numpy()]
            if self.uncertainty_samples > 1:
                device = torch.device(self.device)
                with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []), \
                        (self.recorder.paused() if self.recorder is not None else nullcontext()):
                    for _ in range(self.uncertainty_samples - 1):
                        self._samples.append(sample(**kwargs).reshape(-1, self.Da).float().cpu().numpy())
            return chunk
        return wrapped

    @staticmethod
    def add_args(parser: argparse.ArgumentParser):
        """Add the options that choose the checkpoint and how it is sampled, so every Psi0 script exposes the same ones.

        Postconditions:
            - parser has a "psi0" argument group with --run-dir, --ckpt-step, --device, --rtc, --action-exec-horizon, --num-inference-steps,
              --instruction and --uncertainty-samples.
        """
        group = parser.add_argument_group("psi0")
        group.add_argument("--run-dir", required=True, help="Run folder of the checkpoint (argv.txt, run_config.json, checkpoints/).")
        group.add_argument("--ckpt-step", default="40000", help="Checkpoint of the run to load (checkpoints/ckpt_<step>).")
        group.add_argument("--device", default="cuda:0")
        group.add_argument("--rtc", action="store_true", help="Real-time chunking: every chunk is conditioned on the unexecuted part of the previous one (needs --action-exec-horizon below the chunk size).")
        group.add_argument("--action-exec-horizon", type=int, default=None, help="Actions executed from each predicted chunk (default: the value the checkpoint was trained with).")
        group.add_argument("--num-inference-steps", type=int, default=10, help="Denoising steps of the action expert.")
        group.add_argument("--instruction", default=None, help="Use this instruction instead of the one the client sends. SIMPLE asks e.g. 'bend to pick up the cracker box' "
                           "on a task whose demonstrations are labeled 'move forward to pick up the cracker box': this option gives the policy the text it was trained on.")
        group.add_argument("--uncertainty-samples", type=int, default=1, help="Chunks sampled per call (the executed one plus others from different noise); "
                           "with 2 or more the recordings get action_dispersion, their spread. Each extra sample costs about one more inference.")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "HarnessServer":
        """Build the server requested on the command line (args from a parser with add_args and the recorder's add_args)."""
        return cls(Path(args.run_dir), args.ckpt_step, args.device, args.rtc, args.action_exec_horizon, args.num_inference_steps,
                   recorder_args=args, instruction=args.instruction, uncertainty_samples=args.uncertainty_samples)

    def begin_episode(self, seed: int):
        """Start a new episode.

        Postconditions:
            - The random generators of torch and numpy are seeded: the noise the actions are sampled from is reproducible.
            - The previous chunk kept for real-time chunking is forgotten and the recorder is empty.
        """
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        self.previous_action = None
        self.step = self.calls = 0
        if self.recorder is not None:
            self.recorder.start()

    def end_episode(self, activations_path: str | Path | None = None, **metadata) -> int:
        """Close the episode and write its activations.

        Preconditions:
            - metadata values are JSON-serializable.

        Postconditions:
            - With a recorder and a path, the activations of the episode are in activations_path (see Psi0ActivationRecorder.save),
              with the metadata plus the checkpoint, the executed horizon, the RTC mode and its frozen rows.
            - Returns the number of inferences of the episode.
        """
        if self.recorder is not None and activations_path is not None:
            self.recorder.save(activations_path, **metadata, checkpoint=Path(self.run_dir).name, ckpt_step=str(self.ckpt_step),
                               action_exec_horizon=self.Ta, rtc_mode=self.rtc_mode,
                               rtc_inference_delay=getattr(self, "rtc_inference_delay", 0))
        return self.calls

    def predict_action(self, payload: dict = Body(...), http_request: Request = None) -> JSONResponse:  # type: ignore[assignment]
        """One inference, as the authors' server does it; then the activations it left are stored as a frame of the episode."""
        if self.instruction is not None and isinstance(payload, dict):
            payload = {**payload, "instruction": self.instruction}
        self.last_instruction = str(payload.get("instruction", "")) if isinstance(payload, dict) else ""  # what the policy was asked, for the records
        response = super().predict_action(payload, http_request)
        failed = isinstance(json.loads(response.body), str)  # the authors' server answers an error as a JSON string, with status 200
        if self.recorder is not None:
            if failed:
                self.recorder.discard()
            else:
                samples = np.stack(self._samples)  # (K, Tp, Da)
                dispersion = float(samples.std(axis=0, ddof=1).mean()) if len(samples) > 1 else float("nan")
                extras = {"action_chunk": samples[0], "action_dispersion": np.float32(dispersion)}
                if self._velocities:
                    extras["denoise_velocities"] = np.stack(self._velocities).astype(np.float32)  # (S, Tp, Da)
                self.recorder.end_frame(self.step, extras)
        if not failed:
            self.step += self.Ta
            self.calls += 1
        return response

    def act(self, image: np.ndarray, state: np.ndarray, instruction: str, reset: bool = False) -> np.ndarray:
        """One inference in process, with the request the SIMPLE client would send.

        Preconditions:
            - image is the head camera frame, (H, W, 3) uint8; state is the unnormalized state the checkpoint was trained on, (Ds,).

        Postconditions:
            - Returns the actions to execute, (action_exec_horizon, action_dim), denormalized.
            - Raises RuntimeError with the server's message if the inference failed.
        """
        request = RequestMessage(image={IMAGE_KEY: image}, instruction=instruction, history={"reset": True} if reset else {},
                                 state={"states": np.asarray(state, dtype=np.float32)[None]}, condition={}, gt_action=[],
                                 dataset_name="simple", timestamp="")
        body = json.loads(self.predict_action(request.serialize(), SimpleNamespace(client=None)).body)
        if isinstance(body, str):
            raise RuntimeError(f"Psi0 inference failed: {body}")
        return ResponseMessage.deserialize(body).action

    def build_app(self) -> FastAPI:
        """The HTTP interface of the authors for the SIMPLE client: POST /act, GET /info, GET /health."""
        app = FastAPI()
        app.post("/act")(self.predict_action)
        app.get("/info")(self.info)
        app.get("/health")(lambda: JSONResponse(content={"status": "ok"}))
        return app

    def run_in_thread(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, timeout: float = 30.0) -> threading.Thread:
        """Serve from a background thread of this process, so that the caller can open and close the episodes directly.

        Postconditions:
            - Returns once the server answers on host:port; the thread is a daemon, it ends with the process.
            - Raises RuntimeError if the server does not answer within timeout seconds (e.g. the port is taken).
        """
        import uvicorn

        server = uvicorn.Server(uvicorn.Config(self.build_app(), host=host, port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.monotonic() + timeout
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError(f"the Psi0 server did not start on {host}:{port}")
            time.sleep(0.1)
        return thread
