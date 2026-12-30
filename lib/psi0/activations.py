"""Recording of Psi0 internal activations during a rollout."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch


DEFAULT_VLM_LAYERS = (6, 13, 20, 27)  # four depths of the VLM (28 layers); the action expert reads the output of the last one (27)
DEFAULT_EXPERT_LAYERS = (0, 1, 2, 3, 4, 5)  # every block of the action expert (6 blocks)
NON_SITES = ("action_chunk", "action_dispersion")  # per-call arrays written by HarnessServer next to the sites (see policy_server)
CAMERAS = ("head",)  # the only camera Psi0 reads in SIMPLE (head_stereo_left)


def parse_layers(values: list[str]) -> str | tuple[int, ...]:
    """Convert the values of a --*-layers option: ["all"] -> "all", ["3", "14"] -> (3, 14), [] -> ()."""
    if "all" in values:
        return "all"
    return tuple(int(v) for v in values)


def resolve_layers(layers, n_layers: int, stage: str) -> list[int]:
    """Layer indices of a stage, sorted and without duplicates; "all" selects every layer."""
    if isinstance(layers, str):
        if layers != "all":
            raise ValueError(f"{stage} layers: expected layer indices or 'all', got {layers!r}")
        return list(range(n_layers))
    layers = sorted(set(layers))
    if layers and not 0 <= layers[0] <= layers[-1] < n_layers:
        raise ValueError(f"{stage} layers {layers} out of range: the {stage} has {n_layers} layers (0..{n_layers - 1})")
    return layers


class Psi0ActivationRecorder:
    """Reads the activations of a Psi0Model with forward hooks and stores one row per inference of a rollout.

    Sites (D_vlm = 2048 and D_expert = 1536 for the SIMPLE checkpoints), each a mean over the tokens:
        projector            image tokens handed to the VLM (output of the patch merger)                     -> (1, D_vlm)
        vlm_L<i>_img         residual stream after VLM layer i, mean over the image tokens                   -> (D_vlm,)
        vlm_L<i>_lang        same, mean over the other tokens (chat template and instruction)                -> (D_vlm,)
        vlm_L<i>_last        same, last token of the sequence: the VLM is causal, so it is the only one
                             that attends to every image and language token                                  -> (D_vlm,)
        expert_L<i>          action tokens after block i of the action expert, mean over them,
                             one row per denoising step                                                      -> (num_steps, D_expert)
        expert_L<i>_img      context tokens of block i (the VLM tokens, updated by the joint attention
        expert_L<i>_lang     with the action tokens), pooled like the VLM sites, one row per denoising step  -> (num_steps, D_expert)
        expert_L<i>_state    robot state token of block i: Psi0 appends it to the context of the action
                             expert, not to the VLM                                                          -> (num_steps, D_expert)

    The leading 1 of the projector is the camera axis. The last block of the expert does not update its context,
    so it has no _img, _lang and _state sites.

    Usage:
        recorder = Psi0ActivationRecorder(model)
        recorder.start()
        ... one inference ...; recorder.end_frame(step)
        recorder.save("activations.npz")
    """

    def __init__(self, model, vlm_layers=DEFAULT_VLM_LAYERS, expert_layers=DEFAULT_EXPERT_LAYERS):
        """Attach the hooks to model.

        Preconditions:
            - model is a Psi0Model (psi.models.psi0) whose action expert takes the state as a context token
              (use_obs="add_token", state_as_action_token=False) and only the last VLM layer (vlm_layer_indices=None).
            - vlm_layers and expert_layers are each "all" or a collection (possibly empty) of valid layer indices (0-based).

        Postconditions:
            - The hooks are attached: every inference of model fills the internal buffers until end_frame or start is called.
            - The outputs of model are unchanged (the hooks only read).
            - No frame is recorded yet.
        """
        header = model.action_header
        if getattr(header, "state_as_action_token", False) or model.vlm_layer_indices is not None:
            raise NotImplementedError("the pooling assumes the state as the last context token and one VLM layer as context")

        self.model = model
        self.image_token_id = model.vlm_model.config.image_token_id
        visual = model.vlm_model.model.visual
        self._raw = {}  # site -> tensors captured by the hooks during the current inference
        self._handles = []
        self._frames = []  # one dict per recorded frame
        self._paused = False  # while True the hooks capture nothing (extra samples drawn for the uncertainty of the actions)
        self.token_layout = None  # [[kind, start, end], ...] of the VLM sequence, set at the first frame

        self.vlm_layers = resolve_layers(vlm_layers, len(model.vlm_model.model.language_model.layers), "VLM")
        self._handles.append(model.vlm_model.register_forward_hook(self._hook_vlm, with_kwargs=True))
        self._handles.append(visual.register_forward_hook(
            lambda module, args, output: self._raw.setdefault("projector", []).append((output[0] if isinstance(output, tuple) else output).detach())))
        self.expert_sites = [self._hook_output(header.transformer_blocks[layer], f"expert_L{layer:02d}")
                             for layer in resolve_layers(expert_layers, len(header.transformer_blocks), "action expert")]

    @staticmethod
    def add_args(parser: argparse.ArgumentParser):
        """Add the activation arguments to a script's parser.

        Postconditions:
            - parser has an "activations" argument group with --save-activations, --vlm-layers and --expert-layers.
        """
        group = parser.add_argument_group("activations")
        group.add_argument("--save-activations", action="store_true", help="Save the internal activations of the policy at every call, next to the videos.")
        group.add_argument("--vlm-layers", nargs="*", default=[str(l) for l in DEFAULT_VLM_LAYERS], metavar="LAYER", help="VLM layers whose output is recorded (28 available): indices from 0, or 'all'.")
        group.add_argument("--expert-layers", nargs="*", default=[str(l) for l in DEFAULT_EXPERT_LAYERS], metavar="LAYER", help="Action-expert blocks whose output is recorded (6 available): indices from 0, or 'all'.")

    @classmethod
    def from_args(cls, model, args: argparse.Namespace) -> "Psi0ActivationRecorder | None":
        """Build the recorder requested on the command line.

        Preconditions:
            - args was produced by a parser on which add_args was called; model is a Psi0Model.

        Postconditions:
            - Returns None without --save-activations (the other activation options are then ignored),
              otherwise a recorder attached to model.
            - Exits with an error message if a layer option is not a list of integers or 'all'.
        """
        if not args.save_activations:
            return None
        try:
            layers = [parse_layers(v) for v in (args.vlm_layers, args.expert_layers)]
        except ValueError as e:
            raise SystemExit(f"layer options take integers or 'all': {e}")
        return cls(model, vlm_layers=layers[0], expert_layers=layers[1])

    def _hook_vlm(self, module, args, kwargs, output):
        """Capture the hidden states of every VLM layer and the token ids, from the single call of the VLM of an inference."""
        if not self._paused:
            self._raw.setdefault("vlm", []).append((output.hidden_states, kwargs["input_ids"].detach()))

    def _hook_output(self, module, site: str) -> str:
        """Capture every output of module under the name site (a tensor, or the tuple of an action-expert block), and return site."""
        def hook(module, args, output):
            if self._paused:
                return
            self._raw.setdefault(site, []).append(tuple(None if x is None else x.detach() for x in output) if isinstance(output, tuple) else output.detach())

        self._handles.append(module.register_forward_hook(hook))
        return site

    def start(self):
        """Begin the recording of a new rollout.

        Preconditions:
            - None.

        Postconditions:
            - The frames of the previous rollout and the pending captures are discarded.
        """
        self._frames = []
        self._raw = {}
        self.token_layout = None

    @contextmanager
    def paused(self):
        """Inferences run inside this block leave no capture: the frame of the inference before it is kept as it is."""
        self._paused = True
        try:
            yield
        finally:
            self._paused = False

    def discard(self):
        """Drop the captures of an inference that failed, so that they are not mixed with the next one."""
        self._raw = {}

    def end_frame(self, step: int, extras: dict | None = None):
        """Pool the activations captured by the last inference and store them as a new row, labeled with `step`.

        Preconditions:
            - Exactly one inference with batch size 1 was run since the previous end_frame (or start), outside paused().
            - step is the environment step the inference was run on.
            - extras maps names that are not sites to arrays (or numbers) of the same shape at every frame.

        Postconditions:
            - One frame is appended, with the arrays described in the class docstring (float32, on the CPU), plus the extras.
            - The capture buffers are empty.
        """
        raw, self._raw = self._raw, {}
        if len(raw.get("vlm", [])) != 1:
            raise RuntimeError(f"expected 1 call of the VLM per inference, got {len(raw.get('vlm', []))}")
        hidden_states, input_ids = raw["vlm"][0]  # hidden_states[0] is the embedding, [i + 1] the output of layer i
        if input_ids.shape[0] != 1:
            raise RuntimeError(f"the recorder reads one sample per inference, got a batch of {input_ids.shape[0]}")
        is_img = input_ids[0] == self.image_token_id  # (n_tokens,)
        n_tokens = is_img.shape[0]
        if self.token_layout is None:  # runs of image and text tokens, e.g. [["text", 0, 4], ["image", 4, 81], ["text", 81, 96]]
            edges = [0] + (torch.nonzero(is_img[1:] != is_img[:-1]).flatten() + 1).tolist() + [n_tokens]
            self.token_layout = [["image" if is_img[a] else "text", a, b] for a, b in zip(edges[:-1], edges[1:])]

        def pools(x: torch.Tensor) -> dict[str, torch.Tensor]:  # x: (..., n_tokens, D) -> means over the image and over the other tokens
            return {"img": x[..., is_img, :].mean(dim=-2), "lang": x[..., ~is_img, :].mean(dim=-2)}

        frame = {"step": step, **(extras or {})}
        projector = raw["projector"][0].float()[None]  # (1, n_image_tokens, D_vlm)
        frame["projector"] = projector.mean(dim=1)
        for layer in self.vlm_layers:
            site, x = f"vlm_L{layer:02d}", hidden_states[layer + 1][0].float()  # (n_tokens, D_vlm)
            for name, value in pools(x).items():
                frame[f"{site}_{name}"] = value
            frame[f"{site}_last"] = x[-1]

        for site in self.expert_sites:
            captures = raw.get(site, [])  # one (action tokens, context tokens or None) per denoising step
            if not captures:
                raise RuntimeError(f"{site}: no capture, the action expert was not run")
            actions = torch.cat([a.float() for a, _ in captures])  # (num_steps, chunk_size, D_expert)
            frame[site] = actions.mean(dim=1)
            if captures[0][1] is not None:
                context = torch.cat([c.float() for _, c in captures])  # (num_steps, n_tokens + 1, D_expert): the VLM tokens, then the state
                if context.shape[1] != n_tokens + 1:
                    raise RuntimeError(f"{site}: expected {n_tokens} VLM tokens and 1 state token in the context, got {context.shape[1]} tokens")
                for name, value in pools(context[:, :n_tokens]).items():
                    frame[f"{site}_{name}"] = value
                frame[f"{site}_state"] = context[:, -1]

        self._frames.append({k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in frame.items()})

    def save(self, file_path: str | Path, **metadata):
        """Write the recorded frames to a .npz file.

        Preconditions:
            - file_path ends with .npz; metadata values are JSON-serializable.
            - Every inference of the rollout ran the same number of denoising steps on the same instruction and image size.

        Postconditions:
            - If at least one frame was recorded, file_path exists (overwritten if present, parent folder created) with:
                step      (T,) int, environment step of each inference (T is the number of calls of the policy);
                one float32 array (T, ...) per site, see the class docstring;
                metadata  JSON string with the keyword arguments plus num_steps, the site names, the cameras and token_layout.
            - If no frame was recorded, no file is created.
            - The recorded frames are discarded.
        """
        if not self._frames:
            return
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.stack([frame.pop(key) for frame in self._frames]) for key in list(self._frames[0])}
        self._frames = []
        num_steps = next((arrays[s].shape[1] for s in self.expert_sites), None)
        metadata = {"cameras": list(CAMERAS), **metadata, "num_steps": num_steps, "token_layout": self.token_layout,
                    "sites": [k for k in arrays if k not in ("step", *NON_SITES)]}
        np.savez(file_path, metadata=json.dumps(metadata), **arrays)

    def close(self):
        """Detach the recorder from the model.

        Preconditions:
            - None: it can be called any number of times.

        Postconditions:
            - The hooks are removed: the model is as before the recorder was created.
        """
        for handle in self._handles:
            handle.remove()
        self._handles = []
