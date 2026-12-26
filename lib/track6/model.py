"""Psi0 opened up: the VLM run layer by layer, with writes on the residual stream, and the action expert with a chosen noise.

Facts of the architecture this module relies on (checked by scripts/step1/e0_checks.py):
  - the action expert reads ONLY the output of the last VLM layer, at every token (image and text), before the final norm;
  - the robot state enters the expert, not the VLM;
  - the six SIMPLE checkpoints share the same frozen VLM: only the expert changes, so one VLM is loaded and the expert swapped;
  - Qwen3-VL adds vision features ("deepstack") to the image tokens after layers 0, 1 and 2, besides the input embeddings.

Why not plain forward hooks on the layers: transformers records hidden_states inside the layer call, before the forward hooks
run, so a hook that replaces the output of layer 27 would not reach the expert. Running the layers here avoids it.

"Site l" is the residual stream after layer l, deepstack included (what layer l + 1 reads; site 27 is what the expert reads).
"""

import json
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from track6.data import IMAGE_SIZE, run_dir

N_LAYERS = 28
GROUPS = ("img", "lang", "last")


@dataclass
class Encoded:
    """Input of the language model for one (image, instruction), and the residual stream of the clean run."""
    embeds: torch.Tensor  # (1, S, D)
    kwargs: dict  # rotary embeddings, mask, ... shared by the layers
    deepstack: torch.Tensor  # (3, n_img, D) from de ViT for the first three layers, they are added to the residual stream to preserve the visual features  
    img: torch.Tensor  # (S,) bool
    states: torch.Tensor | None = None  # (28, S, D), sites 0..27
    native: torch.Tensor | None = None  # (S, D), hidden_states[-1] of the authors' forward

    def group(self, name: str) -> torch.Tensor:
        """Positions of a token group: image tokens, last token, or every other text token (chat template and instruction)."""
        last = torch.zeros_like(self.img)
        last[-1] = True
        return {"img": self.img, "last": last, "lang": ~self.img & ~last}[name]


class Psi0Bench:
    def __init__(self, task: str, num_steps: int = 10, device: str = "cuda:0"):
        from psi.models.psi0 import Psi0Model

        self.device, self.num_steps, self.task = device, num_steps, task
        self._configs = {}
        self.model = Psi0Model.from_pretrained(run_dir(task), 40000, self._config(task), device=device).to(device).eval()
        if self.model.vlm_layer_indices is not None:
            raise NotImplementedError("the expert is expected to read only the last VLM layer")
        self.lm = self.model.vlm_model.model.language_model
        if len(self.lm.layers) != N_LAYERS:
            raise ValueError(f"expected {N_LAYERS} VLM layers, found {len(self.lm.layers)}")

    def _config(self, task: str):
        if task not in self._configs:
            from psi.utils import apply_legacy_model_config_defaults, parse_args_to_tyro_config

            folder = run_dir(task)
            config = parse_args_to_tyro_config(folder / "argv.txt").model_validate(
                apply_legacy_model_config_defaults(json.loads((folder / "run_config.json").read_text())))
            size = tuple(config.data.transform.model.resize().size)
            if size != IMAGE_SIZE:
                raise ValueError(f"{task}: the checkpoint resizes to {size}, the frame bank to {IMAGE_SIZE}")
            self._configs[task] = config
        return self._configs[task]

    # ---- expert of a task -------------------------------------------------------------------------------------------------

    def use_task(self, task: str) -> None:
        """Load the action expert fine-tuned on a task (the VLM stays the same)."""
        if task == self.task:
            return
        with safe_open(run_dir(task) / "checkpoints/ckpt_40000/model.safetensors", "pt") as f:
            self.model.action_header.load_state_dict(
                {k.removeprefix("action_header."): f.get_tensor(k) for k in f.keys() if k.startswith("action_header.")}, strict=True)
        self.task = task

    def field(self, task: str | None = None):
        return self._config(task or self.task).data.transform.field

    def valid_dims(self, task: str | None = None) -> np.ndarray:
        """Action dimensions that move in the demonstrations of the task: the constant ones have no normalized scale."""
        f = self.field(task)
        low, high = np.array(f.action_min), np.array(f.action_max)
        return np.abs(high - low) >= 1e-4 * (np.abs(high) + np.abs(low) + 1e-8)

    def state(self, raw: np.ndarray) -> torch.Tensor:
        """Normalized robot state of the current task, (1, 1, Ds), as the authors' server prepares it."""
        field = self.field()
        padded = np.zeros((1, field.pad_state_dim), dtype=np.float32)
        padded[0, :len(raw)] = raw
        return torch.as_tensor(field.normalize_state_func(padded), dtype=torch.float32, device=self.device)[None]

    def noise(self, seed: int) -> torch.Tensor:
        """Initial noise of the expert, (1, Tp, Da): the one predict_action draws after torch.manual_seed(seed)."""
        generator = torch.Generator(self.device).manual_seed(int(seed))
        return torch.randn(1, self.model.action_horizon, self.model.action_dim, device=self.device, generator=generator)

    @staticmethod
    def noise_seed(row: int, k: int) -> int:
        return 1000 * row + k #row = the index of the frame used, k = the index of the noise drawn for that frame

    def noises(self, row: int, n: int) -> torch.Tensor:
        """The n noises of a frame of the bank, (n, Tp, Da): the same in every condition that has this frame as A."""
        return torch.cat([self.noise(self.noise_seed(row, k)) for k in range(n)])

    # ---- VLM --------------------------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def encode(self, image: np.ndarray, instruction: str) -> Encoded:
        """Run the authors' forward once, keep what enters the language model, and store the residual stream at every site."""
        inputs = self.inputs(image, instruction)
        seen = {}

        def on_lm(module, args, kwargs): #spy on the input of LLM
            seen["deepstack"], seen["img"] = kwargs["deepstack_visual_embeds"], kwargs["visual_pos_masks"]

        def on_layer(module, args, kwargs): #spy on the first layer
            seen["embeds"], seen["kwargs"] = args[0].clone(), dict(kwargs)

        handles = [self.lm.register_forward_pre_hook(on_lm, with_kwargs=True), self.lm.layers[0].register_forward_pre_hook(on_layer, with_kwargs=True)]
        try:
            with self.autocast():
                output = self.model.vlm_model(**inputs, output_hidden_states=True, return_dict=True, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        seen["kwargs"]["past_key_values"] = None
        enc = Encoded(seen["embeds"], seen["kwargs"], torch.stack(list(seen["deepstack"])), seen["img"][0], native=output.hidden_states[-1][0].clone())
        enc.states = self.run(enc)
        return enc

    def inputs(self, image: np.ndarray, instruction: str) -> dict:
        processor = self.model.vlm_processor
        pil = Image.fromarray(image)
        messages = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": instruction}]}]
        from qwen_vl_utils import process_vision_info

        images, videos = process_vision_info([messages], image_patch_size=16)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt").to(self.device)
        return {"input_ids": batch["input_ids"], "attention_mask": batch["input_ids"].ne(processor.tokenizer.pad_token_id),
                "pixel_values": batch["pixel_values"], "image_grid_thw": batch["image_grid_thw"]}

    def autocast(self): # some operations are made in bfloat16 for speed, but the expert is float32; the VLM is float32 except for the attention softmax and matmuls, which are bfloat16
        return torch.autocast("cuda", dtype=torch.bfloat16) # it activates the mixed precision for the VLM, but the expert is float32 anyway

    def _layer(self, l: int, h: torch.Tensor, enc: Encoded) -> torch.Tensor: # it runs only the VLM layer l, with the residual stream h and the kwargs of enc
        return self.lm.layers[l](h, **enc.kwargs)

    @torch.inference_mode()
    def run(self, enc: Encoded, skip: tuple = (), updates: list | None = None) -> torch.Tensor:
        """Clean run, or run with some layers skipped (their output is their input; deepstack is an input and stays): (28, S, D).

        updates, if given, receives for every layer the per-token ratio |layer(h) - h| / |h|, without deepstack.
        """
        h, states = enc.embeds, []
        with self.autocast():
            for l in range(N_LAYERS):
                new = h if l in skip else self._layer(l, h, enc)
                if updates is not None:
                    updates.append(((new.float() - h.float()).norm(dim=-1) / h.float().norm(dim=-1))[0]) # it shows the contribution of the layer to the residual stream, without deepstack
                h = new
                if l < len(enc.deepstack):
                    h = h.clone()
                    h[:, enc.img] += enc.deepstack[l].to(h.dtype)
                states.append(h[0])
        return torch.stack(states)

    @torch.inference_mode()
    def run_from_sites(self, enc: Encoded, rows: list[tuple[int, torch.Tensor]], deepstack: list[torch.Tensor] | None = None) -> torch.Tensor:
        """Finish many runs, each started from a given residual stream at a given site.

        rows are (site, (S, D)), S being the length of enc, whose positions are used; deepstack is the (3, n_img, D) of each row (default: the one of enc).
        Returns site 27 of every row, (len(rows), S, D). A row joins the batch after its site, so no layer is computed for nothing.
        """
        order = sorted(range(len(rows)), key=lambda i: rows[i][0])
        h, ids, out, next_row = None, [], [None] * len(rows), 0
        with self.autocast():
            for l in range(N_LAYERS):
                if h is not None:
                    h = self._layer(l, h, enc)
                    if l < len(enc.deepstack):
                        h = h.clone()
                        h[:, enc.img] += torch.stack([(enc.deepstack if deepstack is None else deepstack[i])[l] for i in ids]).to(h.dtype)
                new = []
                while next_row < len(order) and rows[order[next_row]][0] == l:
                    new.append(order[next_row])
                    next_row += 1
                if new:
                    start = torch.stack([rows[i][1] for i in new])
                    h, ids = start if h is None else torch.cat([h, start]), ids + new
        for k, i in enumerate(ids):
            out[i] = h[k]
        return torch.stack(out)

    # ---- expert -----------------------------------------------------------------------------------------------------------

    @torch.inference_mode()
    def act(self, features: torch.Tensor, state: torch.Tensor, noise: torch.Tensor, batch: int = 64) -> np.ndarray: # FLOW-MATCHING
        """Normalized action chunks (N, Tp, Da) of the current expert, from site 27 of N runs (N, S, D), one state and one noise (or one per run).

        Same loop as Psi0Model.predict_action, with the noise given instead of drawn.
        """
        n = max(len(features), len(noise))
        features, noise, state = (x.expand(n, *x.shape[1:]) for x in (features, noise, state))
        scheduler, chunks = self.model.noise_scheduler, []
        for i in range(0, n, batch):
            views, x, obs = features[i:i + batch, None], noise[i:i + batch], state[i:i + batch]
            mask = torch.ones(views.shape[0], views.shape[2], dtype=torch.bool, device=self.device)
            scheduler.set_timesteps(self.num_steps)
            with self.autocast():
                for t in scheduler.timesteps:
                    velocity = self.model.action_header(
                        hidden_states=None, timestep=t.expand(len(x)).to(self.device), pooled_projections=None,
                        joint_attention_kwargs=dict(action_hidden_embeds=x, views=views, obs=obs, traj2ds=None),
                        vlm_attn_mask=mask, return_dict=True).action
                    x = scheduler.step(model_output=velocity, timestep=t, sample=x).prev_sample
            chunks.append(x.float().cpu().numpy())
        return np.concatenate(chunks)


def graft(target: torch.Tensor, source: torch.Tensor, positions: torch.Tensor, source_positions: torch.Tensor | None = None,
          match_norm: torch.Tensor | None = None) -> torch.Tensor: # injection of a residual stream at some positions, optionally rescaled to the norms of match_norm
    """Copy of target (S, D) with the tokens at positions taken from source, optionally rescaled token by token to the norms of match_norm."""
    values = source[positions if source_positions is None else source_positions]
    if match_norm is not None:
        values = (values.float() * (match_norm.float().norm(dim=-1, keepdim=True) / values.float().norm(dim=-1, keepdim=True))).to(target.dtype)
    out = target.clone()
    out[positions] = values
    return out
