"""ReplicaAI Phase 28. Two independent vision-language-action simulations.
No hardware interfaces. Importing this module never downloads or runs a model.
"""
import argparse
import base64
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

JOB = None
MODEL = "openvla/openvla-7b-finetuned-libero-spatial"
REVISION = "962318cec55ac10993ff0f5f43eda9a270b4c873"
CHECKSUMS = {
    "config.json": "a2de1404c39c5608cc11917904ec610bf55a35b670b02db2ad71efb04a80b39e",
    "preprocessor_config.json": "52ca6dd7fb31a2757658f94775b659553bc3532ab04babef02779387b3dec214",
    "tokenizer.json": "8f5e2869e1807b8bb3c7717a294539c37e9de5d728ad60e31ef57e83cc5ea527",
    "model-00001-of-00004.safetensors": "094ba8d798d0e13152230897e893d4d12ca3fe11ddb218f27545b1e6e7536134",
    "model-00002-of-00004.safetensors": "086780bb21b61eee9fb54acc0b938017c599e9d741bcdda18da23c4617fa36d7",
    "model-00003-of-00004.safetensors": "d696e042cf49abd0b5846e73cbd4931d75a5467ae44857bf8e54a90ed6588308",
    "model-00004-of-00004.safetensors": "234f92229d4055749c17e904e4d3f1c9a9af3eb13f96f14eaaa4530c0c376473",
}
ASSETS = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
OPEN = "OpenVLA"
DIFF = "Diffusion"
COLORS = ("red", "blue")
STEPS = 50
HORIZON = 8
REPLAN = 2
DENOISE = 12
EPOCHS = 60


def validate(c):
    if not isinstance(c, dict) or c.get("policy") not in (OPEN, DIFF):
        raise ValueError("Choose OpenVLA or Diffusion")
    spatial = c["policy"] == OPEN
    fields = {"task", "episodes"} if spatial else {"demos", "scenes"}
    if set(c) != fields | {"policy", "seed"} or any(type(c[k]) is not int for k in fields | {"seed"}):
        raise ValueError("Invalid job fields or types")
    if not 0 <= c["seed"] < 2**31:
        raise ValueError("Invalid seed")
    if spatial:
        if not 0 <= c["task"] <= 9 or c["episodes"] not in (1, 5, 10, 50):
            raise ValueError("Use LIBERO-Spatial task 0–9 and 1, 5, 10 or 50 initial states")
    elif c["demos"] not in (32, 96, 192) or c["scenes"] not in (4, 16, 32):
        raise ValueError("Choose 32, 96 or 192 demonstrations and 4, 16 or 32 paired scenes")
    return c


def preview(rgb):
    from PIL import Image
    out = io.BytesIO()
    Image.fromarray(rgb).resize((160, 160), Image.Resampling.LANCZOS).save(out, "JPEG", quality=82)
    return base64.b64encode(out.getvalue()).decode("ascii")


def decode(tokens, stats):
    """OpenVLA uses the final 256 unpadded vocabulary IDs in reverse order."""
    import numpy as np
    ids = np.asarray(tokens)
    if ids.shape != (7,) or ids.dtype.kind not in "iu" or not np.all((ids >= 31744) & (ids < 32000)):
        raise ValueError("Model generated a non-action token")
    centers = 2 * (np.minimum(31999 - ids.astype(int), 254) + .5) / 255 - 1
    low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
    action = np.where(stats["mask"], low + (centers + 1) * (high - low) / 2, centers)
    # LIBERO expects +1 for closing and -1 for opening.
    action[6] = 1. if action[6] < .5 else -1.
    if not np.isfinite(action).all() or np.abs(action).max() > 1:
        raise ValueError("Invalid LIBERO action")
    return action


def checkpoint(folder=None):
    """Only load numeric tensors, tokenizer and configuration. No remote Python."""
    import hashlib
    if not folder:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(MODEL, revision=REVISION, allow_patterns=list(CHECKSUMS))
    root = Path(folder).resolve()
    for name, expected in CHECKSUMS.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"File does not match the pinned OpenVLA revision: {name}")
    return root


def load_openvla(folder):
    """Rebuild the frozen DINOv2 + SigLIP projector and Llama using local library classes."""
    import torch
    import timm
    import bitsandbytes as bnb
    from safetensors import safe_open
    from tokenizers import Tokenizer
    from transformers import LlamaConfig, LlamaForCausalLM

    dtype = torch.bfloat16
    cfg = json.loads((folder / "config.json").read_text())
    prep = json.loads((folder / "preprocessor_config.json").read_text())
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    stats = cfg["norm_stats"]["libero_spatial"]["action"]
    if cfg["n_action_bins"] != 256 or cfg["text_config"]["vocab_size"] != 32064:
        raise ValueError("Wrong OpenVLA configuration")
    tensors = {}
    for i in range(1, 5):
        with safe_open(folder / f"model-{i:05d}-of-00004.safetensors", framework="pt") as shard:
            for key in shard.keys():
                tensors[key.replace(".scale_factor", ".gamma")] = shard.get_tensor(key)
    def assign(module, prefix):
        state = {k: tensors.pop(prefix + k) for k in module.state_dict()}
        module.load_state_dict(state, strict=True, assign=True)
        return module.eval().requires_grad_(False)

    towers = []
    for name, arch in zip(("featurizer", "fused_featurizer"),
                          ("vit_large_patch14_reg4_dinov2.lvd142m", "vit_so400m_patch14_siglip_224")):
        net = timm.create_model(arch, pretrained=False, img_size=224, num_classes=0)
        towers.append(assign(net, "vision_backbone." + name + ".").to("cuda", dtype))
    project = []
    for i in range(1, 4):
        key = f"projector.fc{i}."
        project.append(tuple(tensors.pop(key + x).to("cuda", dtype) for x in ("weight", "bias")))
    with torch.device("meta"):
        llm = LlamaForCausalLM(LlamaConfig(vocab_size=32064, pad_token_id=32000, max_position_embeddings=4096))
    assign(llm, "language_model.")
    if tensors:
        raise ValueError(f"Unexpected checkpoint keys {list(tensors)[:3]}")
    # Keep the image towers, embeddings, action head and layer norms in BF16.
    # Quantize one Llama projection at a time to stay within a 16 GB GPU.
    for layer in llm.model.layers:
        for block in (layer.self_attn, layer.mlp):
            for name, linear in list(block.named_children()):
                if isinstance(linear, torch.nn.Linear):
                    q = bnb.nn.Linear4bit(linear.in_features, linear.out_features, bias=False,
                                         compute_dtype=dtype, quant_type="nf4", compress_statistics=True)
                    q.weight = bnb.nn.Params4bit(linear.weight.data, requires_grad=False,
                                                 quant_type="nf4", compress_statistics=True, module=q)
                    setattr(block, name, q.cuda())
    # Rotary frequencies are nonpersistent and were created on the meta device.
    llm.model.rotary_emb = type(llm.model.rotary_emb)(llm.config, device="cuda")
    llm.cuda().eval()
    norm = [tuple(torch.tensor(prep[k][i], device="cuda").view(1, 3, 1, 1)
                  for k in ("means", "stds")) for i in range(2)]

    @torch.inference_mode()
    def act(rgb, instruction):
        import numpy as np
        from PIL import Image
        from torch.nn import functional as F
        # Match the training orientation, JPEG round trip, resize and 90% area crop.
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=95)
        image = Image.open(buf).resize((224, 224), Image.Resampling.LANCZOS)
        x = torch.tensor(np.array(image), device="cuda").permute(2, 0, 1)[None].float() / 255
        s = math.sqrt(.90)
        grid = F.affine_grid(x.new_tensor([[[s, 0., 0.], [0., s, 0.]]]), x.shape, align_corners=True)
        x = F.grid_sample(x, grid, align_corners=True).mul(255).round().div(255)
        patches = []
        for tower, (mean, std) in zip(towers, norm):
            patches.append(tower.get_intermediate_layers(((x - mean) / std).to(dtype),
                           n={len(tower.blocks) - 2})[0])
        visual = torch.cat(patches, dim=-1)
        for i, (weight, bias) in enumerate(project):
            visual = F.linear(visual, weight, bias)
            if i < 2:
                visual = F.gelu(visual)
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        ids = [1] + tokenizer.encode(prompt, add_special_tokens=False).ids + [29871]
        words = llm.get_input_embeddings()(torch.tensor([ids], device="cuda"))
        context = torch.cat((words[:, :1], visual, words[:, 1:]), dim=1)
        cache, tokens = None, []
        for _ in range(7):
            result = llm(inputs_embeds=context, use_cache=True, past_key_values=cache, logits_to_keep=1)
            cache = result.past_key_values
            token = result.logits.argmax(-1)
            tokens.append(token)
            context = llm.get_input_embeddings()(token)
        ids = torch.cat(tokens, dim=1)[0].tolist()
        return decode(ids, stats), ids
    return act


def libero_environment(c, temp, assets=None):
    import importlib.util
    import shutil
    import numpy as np
    import torch
    import mujoco
    if sys.platform == "win32":
        # robosuite 1.4 assumes a sibling DLL, EGL and /tmp logging. Adapt a
        # disposable copy in this process without modifying the installation.
        base = Path(importlib.util.find_spec("robosuite").origin).parent
        target = Path(temp) / "robosuite"
        shutil.copytree(base, target, ignore=shutil.ignore_patterns("__pycache__"))
        binding = target / "utils/binding_utils.py"
        binding.write_text(binding.read_text(encoding="utf-8").replace(
            'os.path.join(os.path.dirname(__file__), "mujoco.dll")',
            repr(str(Path(mujoco.__file__).with_name("mujoco.dll")))), encoding="utf-8")
        with (target / "macros.py").open("a") as f:
            f.write("\nMUJOCO_GPU_RENDERING = False\nFILE_LOGGING_LEVEL = None\n")
        sys.path.insert(0, str(temp))
    if not assets:
        from huggingface_hub import snapshot_download
        assets = snapshot_download("lerobot/libero-assets", repo_type="dataset", revision=ASSETS)
    root = Path(importlib.util.find_spec("libero").origin).parent / "libero"
    os.environ["LIBERO_CONFIG_PATH"] = str(temp)
    paths = {"benchmark_root": str(root), "init_states": str(root / "init_files"),
             "bddl_files": str(root / "bddl_files"), "assets": str(Path(assets).resolve()),
             "datasets": str(temp)}
    (Path(temp) / "config.yaml").write_text(json.dumps(paths))
    import libero.libero as lib
    lib._assets_path_cache = paths["assets"]
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark("libero_spatial")()
    task = suite.get_task(c["task"])
    source = root / "init_files" / task.problem_folder / task.init_states_file
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype,
                                            type(np.dtype("float64"))]):
        states = torch.load(source, weights_only=True)
    if len(states) < c["episodes"] or not np.isfinite(states).all():
        raise ValueError("Check LIBERO initial states")
    env = OffScreenRenderEnv(bddl_file_name=str(root / "bddl_files" / task.problem_folder / task.bddl_file),
                             camera_heights=256, camera_widths=256, camera_names=["agentview"])
    env.seed(c["seed"])
    return env, task.language, states


def spatial_rollout(env, state, instruction, act):
    # Bypass the wrapper's unbounded reset retry so simulator faults surface.
    env.env.reset()
    obs = env.set_init_state(state)
    for _ in range(10):
        obs, _, _, _ = env.step([0.] * 6 + [-1.])
    if env.check_success():
        raise ValueError("Task already satisfied during settling")
    def camera():
        return obs["agentview_image"][::-1, ::-1].copy()
    shots = [[0, preview(camera())]]
    actions, tokens, positions = [], [], [obs["robot0_eef_pos"].tolist()]
    for step in range(1, 221):
        action, ids = act(camera(), instruction)
        obs, _, done, _ = env.step(action.tolist())
        success = bool(env.check_success())
        actions.append(action.tolist())
        tokens.append(ids)
        positions.append(obs["robot0_eef_pos"].tolist())
        if success or done or step % 5 == 0:
            shots.append([step, preview(camera())])
        if success or done:
            break
    return dict(success=success, actions=actions, tokens=tokens, positions=positions, shots=shots)


def run_open(c, out, model_dir=None, assets=None):
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("OpenVLA requires a CUDA GPU with BF16 and bitsandbytes NF4 support")
    folder = checkpoint(model_dir)
    with tempfile.TemporaryDirectory(prefix="vla28-") as temp:
        env, instruction, states = libero_environment(c, temp, assets)
        try:
            act = load_openvla(folder)
            rows = []
            for i in range(c["episodes"]):
                row = spatial_rollout(env, states[i], instruction, act)
                row["state"] = i
                rows.append(row)
                print("Initial state", i, "success", row["success"], "steps", len(row["actions"]), flush=True)
                (out / f"spatial-{i}.json").write_text(json.dumps(row, allow_nan=False))
        finally:
            env.close()
    return spatial_report(instruction, rows, model_dir, assets)


def spatial_report(instruction, rows, model_dir, assets):
    return dict(model=MODEL, revision=REVISION, precision="NF4", instruction=instruction,
                weightsSource="local" if model_dir else "hub", assetSource="local" if assets else ASSETS,
                rows=rows, success=sum(row["success"] for row in rows) / len(rows))


def verify_open(c, path, assets):
    """Rerun recorded actions in LIBERO without downloading a checkpoint."""
    import numpy as np
    report = json.loads(path.read_bytes())
    if (report["schema"] != 28 or report["config"] != c or report["model"] != MODEL
            or report["revision"] != REVISION or len(report["rows"]) != c["episodes"]):
        raise ValueError("Report does not match the selected job")
    with tempfile.TemporaryDirectory(prefix="verify28-") as temp:
        env, instruction, states = libero_environment(c, temp, assets)
        try:
            if instruction != report["instruction"]:
                raise ValueError("Mismatched instruction")
            for i, row in enumerate(report["rows"]):
                n = len(row["actions"])
                actions = np.asarray(row["actions"], dtype=float)
                if (row["state"] != i or not 1 <= n <= 220 or actions.shape != (n, 7)
                        or not np.isfinite(actions).all() or np.abs(actions).max() > 1):
                    raise ValueError("Malformed actions or state index")
                stream = iter(actions)
                def recorded_action(rgb, text):
                    action = next(stream, None)
                    if action is None:
                        raise ValueError("Recorded trial ended early")
                    return action, []
                fresh = spatial_rollout(env, states[i], instruction, recorded_action)
                if (row["success"] is not fresh["success"] or len(fresh["actions"]) != n
                        or np.shape(row["positions"]) != (n+1, 3)
                        or not np.allclose(row["positions"], fresh["positions"], rtol=0, atol=1e-5)):
                    raise ValueError(f"Simulator diverged for initial state {i}")
                print("Verified initial state", i, "success", fresh["success"], "steps", n, flush=True)
            if sum(x["success"] for x in report["rows"]) / c["episodes"] != report["success"]:
                raise ValueError("Incorrect success fraction")
        finally:
            env.close()


COMMANDS = tuple(f"Place the green block on the {color} pad." for color in COLORS)


def language(text):
    """A controlled instruction vocabulary with two color tokens."""
    import re
    m = re.fullmatch(r"(?:place|put|move) the (?:green )?(?:block|cube) (?:on|onto|to) the (red|blue) pad[.!]?",
                     " ".join(text.lower().split()))
    if not m:
        raise ValueError("Request the red or blue pad in a supported instruction")
    return [float(m[1] == color) for color in COLORS]


def pads(seed, start):
    import numpy as np
    rng = np.random.default_rng(seed + 50000)
    targets = []
    for _ in range(100):
        p = np.array([rng.uniform(1.20, 1.47), rng.uniform(.60, .90), .425])
        if math.dist(start, p) > .10 and all(math.dist(p, q) > .14 for q in targets):
            targets.append(p)
            if len(targets) == 2:
                return np.array(targets)
    raise ValueError("No separated targets")


class Table:
    """Use the Fetch dynamics with two visible pads and no Gym goal marker."""
    def __init__(self):
        import gymnasium as gym
        import gymnasium_robotics
        import mujoco
        gym.register_envs(gymnasium_robotics)
        self.env = gym.make("FetchPickAndPlace-v4")
        self.base = self.env.unwrapped
        model = self.base.model
        model.geom_group[:] = 4
        model.geom_group[model.body("table0").geomadr[0]] = 0
        model.geom("object0").group[0] = 0
        model.geom("object0").matid[0] = -1
        model.geom("object0").rgba[:] = [0, 1, 0, 1]
        model.vis.global_.fovy = 45
        self.r = mujoco.Renderer(model, height=224, width=224)

    def rgb(self, overview=False):
        import mujoco as m
        import numpy as np
        camera = m.MjvCamera()
        camera.lookat[:] = [1.34, .75, .45]
        camera.distance, camera.azimuth, camera.elevation = (.65, 90, -90) if overview else (.78, 133, -39)
        opt = m.MjvOption()
        opt.sitegroup[:] = 0
        opt.geomgroup[4] = int(not overview)
        self.r.update_scene(self.base.data, camera=camera, scene_option=opt)
        scene = self.r.scene
        for p, rgba in zip(self.targets, ([1, 0, 0, 1], [0, 0, 1, 1])):
            m.mjv_initGeom(scene.geoms[scene.ngeom], m.mjtGeom.mjGEOM_CYLINDER,
                           [.035, .001, 0.], [*p[:2], .401], np.eye(3).flatten(), rgba)
            scene.ngeom += 1
        return self.r.render()

    def reset(self, seed):
        obs, _ = self.env.reset(seed=seed)
        self.start = obs["achieved_goal"].copy()
        self.targets = pads(seed, self.start)
        return obs

    def step(self, a):
        return self.env.step(a)[0]

    def close(self):
        self.r.close()
        self.env.close()


def locate(rgb):
    """Color centroids under a calibrated, fixed overhead RGB camera."""
    import numpy as np
    img = rgb.astype(np.float32)
    centers = []
    for channel, z in ((1, .45), (0, .402), (2, .402)):
        mask = img[:, :, channel] - img[:, :, [i for i in range(3) if i != channel]].max(axis=-1) > 110
        # Discard background beyond the table.
        y, x = np.where(mask[30:194, 30:194])
        if not 100 <= len(x) <= 950:
            raise ValueError("Expected one green block and red and blue pads")
        scale = (1.10 - z) * math.tan(math.pi / 8) / 112
        centers.append([1.34 + (x.mean() - 81.5) * scale, .75 - (y.mean() - 81.5) * scale])
    return np.array(centers)


def phase(t):
    return sum(t >= cut for cut in (10, 16, 21, 28, 36, 42, 46))


def teacher(t, obs, start, target):
    import numpy as np
    k = phase(t)
    xyz = start if k < 4 else target
    z = (.11, .005, .005, .15, .15, .006, .006, .12)[k]
    shift = (xyz + [0., 0., z] - obs["observation"][:3]) * 12
    return np.array([*np.clip(shift, -1, 1), -1. if 2 <= k <= 5 else 1.], dtype=np.float32)


def condition(t, proprio, centers, words):
    import numpy as np
    relative = (centers - proprio[:2]) * 6
    return np.array([*relative.ravel(), (proprio[2] - .425) * 8, *proprio[3:5] * 20, *words,
                     t / STEPS, *[float(phase(t) == k) for k in range(8)]], dtype=np.float32)


def proprioception(obs):
    v = obs["observation"]
    return v[[0, 1, 2, 9, 10]]


def demonstrations(table, c, out):
    import numpy as np
    x, y, frames = [], [], []
    for i in range(c["demos"]):
        obs = table.reset(c["seed"] + i // 2)
        rgb = table.rgb(True)
        frames.append(rgb)
        centers = locate(rgb)
        words = language(COMMANDS[i % 2])
        actions = []
        for t in range(STEPS):
            x.append(condition(t, proprioception(obs), centers, words))
            a = teacher(t, obs, table.start, table.targets[i % 2])
            actions.append(a)
            obs = table.step(a)
        # Never cross an episode boundary when constructing prediction windows.
        actions.extend([actions[-1]] * (HORIZON - 1))
        y.extend(actions[t:t + HORIZON] for t in range(STEPS))
    x, y = np.array(x), np.array(y)
    np.savez_compressed(out / "demonstrations.npz", rgb=frames, conditions=x, chunks=y,
                        instructions=COMMANDS, seeds=c["seed"] + np.arange(c["demos"]) // 2)
    return x, y


def network():
    from torch import nn
    return nn.Sequential(nn.Linear(20 + 2 + HORIZON * 4, 192), nn.SiLU(),
                         nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(),
                         nn.Linear(128, HORIZON * 4))


def schedule():
    import torch
    return torch.linspace(0., math.pi / 2, DENOISE + 1).cos().square().clamp_min(1e-5)


def denoise(model, cond, noisy, alpha):
    import torch
    return model(torch.cat([cond, noisy, alpha.sqrt(), (1 - alpha).sqrt()], dim=1))


def train(x, y, out):
    """Predict clean action chunks under a cosine noise schedule."""
    import torch
    from safetensors.torch import save_file
    x = torch.from_numpy(x)
    y = torch.from_numpy(y).flatten(1)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00015)
    alphas = schedule()
    # Keep at least 36 gradient updates per epoch for smaller demonstration sets.
    batch = min(256, len(x) // 36)
    losses = []
    for _ in range(EPOCHS):
        error = 0.
        for ids in torch.randperm(len(x)).split(batch):
            a = alphas[torch.randint(1, DENOISE + 1, (len(ids), 1))]
            clean = y[ids]
            noisy = a.sqrt() * clean + (1 - a).sqrt() * torch.randn_like(clean)
            pred = denoise(model, x[ids], noisy, a)
            loss = (pred - clean).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            error += loss.item() * len(ids)
        losses.append(error / len(x))
        decay.step()
    save_file(model.state_dict(), out / "diffusion.safetensors")
    return model.eval(), losses


def sample(model, features, rng):
    import torch
    with torch.inference_mode():
        cond = torch.from_numpy(features)[None]
        x = torch.randn((1, HORIZON * 4), generator=rng)
        a = schedule().view(-1, 1, 1)
        for i in range(DENOISE, 0, -1):
            clean = denoise(model, cond, x, a[i]).clamp(-1, 1)
            noise = (x - a[i].sqrt() * clean) / (1 - a[i]).sqrt()
            x = a[i - 1].sqrt() * clean + (1 - a[i - 1]).sqrt() * noise
        return x.view(HORIZON, 4).numpy()


def score(trace, target):
    gap = math.dist(trace[-1][:3], target)
    lifted = max(f[2] for f in trace) > .48
    released = min(trace[-1][6:8]) > .025
    return gap, bool(gap < .05 and lifted and released)


def summarize(rows):
    metrics = {}
    for key in ("guided", "noRGB", "noText"):
        wins = pairs = wrong = 0
        gap = 0.
        for row in rows:
            hits = []
            for i in range(2):
                trace = row[key][i]["trace"]
                distance, win = score(trace, row["targets"][i])
                gap += distance
                hits.append(win)
                wrong += score(trace, row["targets"][1-i])[1]
            wins += sum(hits)
            pairs += all(hits)
        metrics[key] = dict(wins=wins, pairs=pairs, wrong=wrong, gap=gap / (2 * len(rows)))
    return metrics


def trial(table, model, seed, centers, words, record):
    import torch
    rng = torch.Generator().manual_seed(seed + 90000)
    obs = table.reset(seed)
    shots, trace, actions = [], [], []
    for t in range(STEPS + 1):
        prop = proprioception(obs)
        trace.append([*obs["achieved_goal"].tolist(), *prop.tolist()])
        if record and t % 5 == 0:
            shots.append([t, preview(table.rgb())])
        if t == STEPS:
            break
        if t % REPLAN == 0:
            chunk = sample(model, condition(t, prop, centers, words), rng)
        a = chunk[t % REPLAN]
        actions.append(a.tolist())
        obs = table.step(a)
    return dict(trace=trace, shots=shots, actions=actions)


def evaluate(table, model, c):
    import numpy as np
    rows = []
    for seed in range(c["seed"] + 3000, c["seed"] + 3000 + c["scenes"]):
        table.reset(seed)
        rgb = table.rgb(True)
        centers = locate(rgb)
        row = dict(seed=seed, overview=preview(rgb), centers=centers.tolist(), targets=table.targets.tolist())
        for key in ("guided", "noRGB", "noText"):
            positions = centers if key != "noRGB" else np.tile([1.34, .75], (3, 1))
            row[key] = [trial(table, model, seed, positions, language(text) if key != "noText" else [.5, .5],
                              key == "guided") for text in COMMANDS]
        rows.append(row)
    return rows


def run_diffusion(c, out, weights=None):
    table = Table()
    try:
        if weights:
            from safetensors.torch import load_file
            model = network()
            model.load_state_dict(load_file(weights))
            model.eval()
            losses = []
        else:
            x, y = demonstrations(table, c, out)
            model, losses = train(x, y, out)
            print("Final clean-chunk MSE", losses[-1], flush=True)
        rows = evaluate(table, model, c)
        metrics = summarize(rows)
        print("Paired simulation", metrics, flush=True)
        return dict(rows=rows, metrics=metrics, losses=losses, instructions=COMMANDS,
                    source="loaded" if weights else "trained")
    finally:
        table.close()


def runtime(policy):
    from importlib.metadata import version
    packages = ["torch", "mujoco", "numpy", "safetensors", "pillow"]
    packages += (["transformers", "timm", "bitsandbytes", "hf-libero", "robosuite"] if policy == OPEN
                 else ["gymnasium", "gymnasium-robotics"])
    return {k: version(k) for k in packages}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    if JOB is None:
        p.add_argument("job", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path, help="Local pinned OpenVLA model folder")
    p.add_argument("--assets", type=Path, help="Local LIBERO assets folder")
    p.add_argument("--weights", type=Path, help="Re-evaluate diffusion safetensors")
    p.add_argument("--verify", type=Path, help="Re-simulate an OpenVLA report without model inference")
    args = p.parse_args()
    c = validate(JOB if JOB is not None else json.loads(args.job.read_text(encoding="utf-8-sig")))
    if (c["policy"] == OPEN and args.weights) or (c["policy"] == DIFF and (args.checkpoint or args.assets)):
        p.error("Use --weights for Diffusion or --checkpoint and --assets for OpenVLA")
    import random
    import numpy as np
    import torch
    torch.set_num_threads(4)
    seed = c["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if args.verify:
        if c["policy"] != OPEN or args.checkpoint or args.output:
            p.error("--verify takes an OpenVLA job and its report, optionally --assets")
        return verify_open(c, args.verify, args.assets)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        out = args.output
    else:
        out = Path(tempfile.mkdtemp(prefix="replica28-", dir="."))
    (out / "vla-job.json").write_text(json.dumps(c, indent=2))
    data = (run_open(c, out, args.checkpoint, args.assets) if c["policy"] == OPEN
            else run_diffusion(c, out, args.weights))
    report = dict(schema=28, config=c, runtime=runtime(c["policy"]), **data)
    (out / "vla-result.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False))
    print(out.resolve())


if __name__ == "__main__":
    main()
