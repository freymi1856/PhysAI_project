"""Сравнение PPO-экспериментов PandaPickCube из практики Physical AI."""

import argparse
import gc
import json
import os
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from pickle import UnpicklingError
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio_ffmpeg
import jax
import mediapy
import mujoco
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from mujoco_playground._src import mjx_env
from mujoco_playground.config import manipulation_params
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

from report import elapsed_through, export_results, reward_curve, training_events, write_json

ENV_NAME = "PandaPickCube"
PLAN_PATH = Path(__file__).with_name("experiments.json")
TRAINING_PROTOCOL = 1
# These releases used the same PandaPickCube and PPO settings before they recorded a protocol.
LEGACY_REVISIONS = {
    "b5d0b1093c33e3aca518575160924c47753fd16f",
    "75bf08dbf1e785eb9862d890b26aaa8080f755de",
}

jax.config.update("jax_default_matmul_precision", "highest")


class TrainingRunner(OnPolicyRunner):
    def save(self, path, infos=None):
        destination = Path(path)
        pending = destination.with_suffix(".pt.tmp")
        super().save(str(pending), infos)
        self.logger.writer.flush()
        pending.replace(destination)


def load_experiments(plan, smoke=False):
    baseline = plan["baseline"]
    experiments = {}
    for name, changes in {"baseline": {}, **plan["variants"]}.items():
        spec = deepcopy(baseline)
        if name != "baseline":
            (parameter, value), = changes.items()
            settings = spec if parameter in spec else spec["reward_scales"]
            if settings[parameter] == value:
                raise ValueError(f"{name}: {parameter} уже равен {value}")
            settings[parameter] = value
        spec.update({key: value for key, value in plan.items() if key not in ("baseline", "variants")})
        experiments[name] = spec
    if smoke:
        experiments = {"smoke": {**experiments["baseline"], "num_envs": 2, "max_iterations": 4}}
    return experiments


def build_runner_cfg(obs_size, spec):
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    policy = cfg.pop("policy")
    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": policy["actor_hidden_dims"],
        "activation": policy["activation"],
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": policy["init_noise_std"],
        },
    }
    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": policy["critic_hidden_dims"],
        "activation": policy["activation"],
    }
    cfg["obs_groups"] = {
        "actor": ["state"],
        "critic": ["privileged_state" if isinstance(obs_size, dict) else "state"],
    }
    cfg.update(
        seed=spec["train_seed"],
        max_iterations=spec["max_iterations"],
        save_interval=spec["save_interval"],
        logger="tensorboard",
    )
    return cfg


def build_environment(scales=None):
    config = registry.get_default_config(ENV_NAME)
    if scales is not None:
        config.reward_config.scales.update(scales)
    return registry.load(ENV_NAME, config=config), config


def prepare_assets():
    assets = Path(mjx_env.MENAGERIE_PATH)
    if (assets / "franka_emika_panda" / "assets").is_dir():
        return
    assets.parent.mkdir(parents=True, exist_ok=True)
    print("Загрузка модели Franka Panda из MuJoCo Menagerie", flush=True)
    with TemporaryDirectory(dir=assets.parent) as temp_dir:
        checkout = Path(temp_dir) / "menagerie"
        subprocess.run(["git", "init", "-q", checkout], check=True)
        git = ["git", "-C", checkout]
        subprocess.run([*git, "remote", "add", "origin", "https://github.com/google-deepmind/mujoco_menagerie.git"], check=True)
        subprocess.run([*git, "sparse-checkout", "set", "franka_emika_panda"], check=True)
        subprocess.run([*git, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin",
                        mjx_env.MENAGERIE_COMMIT_SHA], check=True)
        subprocess.run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
        if not (checkout / "franka_emika_panda" / "assets").is_dir():
            raise FileNotFoundError("Не удалось загрузить модель Franka Panda")
        try:
            checkout.rename(assets)
        except OSError:
            if not (assets / "franka_emika_panda" / "assets").is_dir():
                raise


def build_runner(environment, env_config, runner_config, spec, device, log_dir=None):
    wrapper = wrapper_torch.RSLRLBraxWrapper(
        environment,
        num_actors=spec["num_envs"] if log_dir is not None else 1,
        seed=spec["train_seed"],
        episode_length=env_config.episode_length,
        action_repeat=env_config.action_repeat,
        device_rank=0 if device == "cuda:0" else None,
    )
    wrapper.device = device
    wrapper.cfg = env_config.to_dict()
    runner_class = TrainingRunner if log_dir is not None else OnPolicyRunner
    return runner_class(wrapper, deepcopy(runner_config), log_dir, device=device)


def saved_checkpoints(run_dir):
    candidates = []
    for path in run_dir.glob("model_*.pt"):
        suffix = path.stem.removeprefix("model_")
        if suffix.isdecimal():
            candidates.append((int(suffix), path))
    return sorted(candidates, reverse=True)


def restore_checkpoint(runner, run_dir, final_iteration):
    events = training_events(run_dir)
    has_final_reward = (
        "Train/mean_reward" in events.Tags()["scalars"]
        and any(event.step == final_iteration for event in events.Scalars("Train/mean_reward"))
    )
    for iteration, checkpoint in saved_checkpoints(run_dir):
        if iteration > final_iteration or (iteration == final_iteration and not has_final_reward):
            continue
        try:
            runner.load(str(checkpoint), map_location="cpu")
            if runner.current_learning_iteration != iteration:
                raise ValueError("номер итерации не совпадает с именем файла")
        except (OSError, EOFError, RuntimeError, ValueError, KeyError, UnpicklingError) as exc:
            print(f"Не удалось загрузить {checkpoint.name}: {exc}", flush=True)
            continue
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        print(f"Загружен {checkpoint.name} из {run_dir}", flush=True)
        return iteration, elapsed_through(events, iteration)
    raise RuntimeError(f"В {run_dir} нет читаемого чекпоинта для продолжения")


def train(run_dir, spec, device, hardware, revision):
    started = perf_counter()
    torch.manual_seed(spec["train_seed"])
    environment, env_config = build_environment(spec["reward_scales"])
    runner_config = build_runner_cfg(environment.observation_size, spec)
    config_path = run_dir / "config.json"
    if not config_path.is_file():
        write_json(config_path, {
            "spec": spec,
            "environment": ENV_NAME,
            "environment_config": env_config.to_dict(),
            "runner_config": runner_config,
            "device": hardware,
            "revision": revision,
            "training_protocol": TRAINING_PROTOCOL,
            "packages": {name: version(name) for name in (
                "playground", "rsl-rl-lib", "jax", "torch", "mujoco", "mujoco-mjx",
            )},
        })

    runner = build_runner(environment, env_config, runner_config, spec, device, str(run_dir))
    previous_iteration = None
    previous_elapsed = 0.0
    final_iteration = spec["max_iterations"] - 1
    if saved_checkpoints(run_dir):
        previous_iteration, previous_elapsed = restore_checkpoint(runner, run_dir, final_iteration)
        runner.current_learning_iteration = previous_iteration + 1
        runner.logger.tot_timesteps = runner.current_learning_iteration * spec["num_envs"] * runner_config["num_steps_per_env"]

    remaining = spec["max_iterations"] - runner.current_learning_iteration
    try:
        if remaining:
            if previous_iteration is not None:
                # TensorBoard drops logs from the discarded steps past the recovered model.
                SummaryWriter(log_dir=str(run_dir), purge_step=runner.current_learning_iteration).close()
                print(f"Продолжение с итерации {runner.current_learning_iteration}. Осталось {remaining} итераций.", flush=True)
            runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)
    finally:
        if getattr(runner.logger, "writer", None) is not None:
            runner.logger.writer.close()

    elapsed = previous_elapsed + (perf_counter() - started if remaining else 0.0)
    checkpoint = run_dir / f"model_{final_iteration}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    final_step, final_reward = reward_curve(run_dir, spec["num_envs"], runner_config["num_steps_per_env"])
    if final_step != final_iteration:
        raise ValueError(f"{run_dir}: в TensorBoard нет награды на последней итерации")
    write_json(run_dir / "training.json", {
        "checkpoint": checkpoint.name,
        "elapsed_seconds": elapsed,
        "final_iteration": final_step,
        "final_mean_reward": final_reward,
        "resumed_from_iteration": previous_iteration,
        "environment_steps": spec["num_envs"] * runner_config["num_steps_per_env"] * spec["max_iterations"],
    })


def record_video(environment, frames, mocap_pos, mocap_quat, path):
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    model = environment.mj_model
    data = mujoco.MjData(model)
    data.mocap_pos[:] = mocap_pos
    data.mocap_quat[:] = mocap_quat
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.4, 0.0, 0.22]
    camera.distance = 1.35
    camera.azimuth = 125
    camera.elevation = -22
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        with mediapy.VideoWriter(path, shape=(480, 640), fps=25) as writer:
            for qpos in frames:
                data.qpos[:] = qpos
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                writer.add_image(renderer.render())


def evaluate(run_dir, spec, device, *, videos):
    training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
    runner_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["runner_config"]
    environment, env_config = build_environment()
    runner = build_runner(environment, env_config, runner_config, spec, device)
    runner.load(str(run_dir / training["checkpoint"]), load_cfg={"actor": True}, map_location=device)
    policy = runner.get_inference_policy(device=device)

    cube_joint = int(environment.mj_model.body("box").jntadr[0])
    cube_xyz = int(environment.mj_model.jnt_qposadr[cube_joint])
    reset, step = jax.jit(environment.reset), jax.jit(environment.step)
    episodes = []
    examples = {}
    for seed in range(spec["eval_seed"], spec["eval_seed"] + spec["eval_episodes"]):
        state = reset(jax.random.PRNGKey(seed))
        qpos, mocap_pos, mocap_quat, target_pos = jax.device_get(
            (state.data.qpos, state.data.mocap_pos, state.data.mocap_quat, state.info["target_pos"])
        )
        frames = [qpos]
        max_height = float(qpos[cube_xyz + 2])
        total_reward = 0.0
        for step_number in range(1, env_config.episode_length + 1):
            obs = state.obs["state"] if isinstance(state.obs, dict) else state.obs
            obs = torch.utils.dlpack.from_dlpack(obs).unsqueeze(0)
            with torch.inference_mode():
                action = policy(TensorDict({"state": obs}, batch_size=[1])).flatten().clamp(-1.0, 1.0)
            state = step(state, jax.dlpack.from_dlpack(action))
            reward, done, qpos = jax.device_get((state.reward, state.done, state.data.qpos))
            total_reward += float(reward)
            max_height = max(max_height, float(qpos[cube_xyz + 2]))
            if step_number % 2 == 0 or done:
                frames.append(qpos)
            if done:
                break

        cube_pos = qpos[cube_xyz:cube_xyz + 3]
        distance = float(np.linalg.norm(cube_pos - target_pos))
        success = bool(np.isfinite(distance) and distance < spec["success_distance_m"])
        episodes.append({
            "seed": seed,
            "steps": step_number,
            "baseline_reward": total_reward,
            "final_distance_m": distance if np.isfinite(distance) else None,
            "reached_box": bool(state.info["reached_box"]),
            "lifted_box": max_height > 0.2,
            "success": success,
        })
        examples.setdefault(success, (seed, frames, mocap_pos, mocap_quat))
        print(f"Эпизод seed={seed}: шагов {step_number}, расстояние {distance:.3f} м, успех {int(success)}")

    successes = sum(episode["success"] for episode in episodes)
    distances = [episode["final_distance_m"] for episode in episodes if episode["final_distance_m"] is not None]
    write_json(run_dir / "result.json", {
        **training,
        "successes": successes,
        "episode_count": len(episodes),
        "success_rate": successes / len(episodes),
        "mean_eval_reward": float(np.mean([episode["baseline_reward"] for episode in episodes])),
        "mean_final_distance_m": float(np.mean(distances)) if distances else None,
        "episodes": episodes,
    })
    if videos:
        for success, (seed, frames, mocap_pos, mocap_quat) in examples.items():
            label = "success" if success else "failure"
            video = run_dir / f"{label}_{seed}.mp4"
            pending = video.with_suffix(".tmp.mp4")
            try:
                record_video(environment, frames, mocap_pos, mocap_quat, pending)
                pending.replace(video)
            except (RuntimeError, ValueError, OSError) as exc:
                pending.unlink(missing_ok=True)
                print(f"Видео seed={seed} не сохранено: {exc}. Численные результаты сохранены.")


def previous_attempt(root, name, spec, hardware):
    eligible = []
    for config_path in sorted((root / name).glob("*/config.json"), reverse=True):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        same_protocol = (
            config.get("training_protocol") == TRAINING_PROTOCOL
            or ("training_protocol" not in config and config.get("revision") in LEGACY_REVISIONS)
        )
        if same_protocol and (config["spec"], config["device"]) == (spec, hardware):
            eligible.append(config_path.parent)
    for filename in ("result.json", "training.json"):
        for run_dir in eligible:
            if (run_dir / filename).is_file():
                return run_dir
    return next((run_dir for run_dir in eligible if saved_checkpoints(run_dir)), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="all")
    parser.add_argument("--output", type=Path, default=Path("logs"))
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--smoke", action="store_true", help="Короткая техническая проверка с отдельным отчётом")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--num-envs", type=int, help="Переопределить число сред baseline и вариантов с тем же масштабом")
    args = parser.parse_args()

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if args.num_envs is not None:
        if args.num_envs < 1:
            parser.error("--num-envs должен быть положительным")
        plan["baseline"]["num_envs"] = args.num_envs
    experiments = load_experiments(plan, args.smoke)
    selected = list(experiments) if args.experiment == "all" else [args.experiment]
    if any(name not in experiments for name in selected):
        parser.error(f"Доступные эксперименты: {', '.join(experiments)}")

    if args.device == "cuda:0":
        if not torch.cuda.is_available() or jax.default_backend() != "gpu":
            parser.error("Для обучения нужны CUDA в PyTorch и GPU в JAX. Проверьте GPU T4 в Colab.")
        hardware = torch.cuda.get_device_name(0)
    else:
        jax.config.update("jax_platforms", "cpu")
        torch.set_num_threads(2)
        hardware = "CPU"

    root = args.output.resolve() / ("smoke" if args.smoke else "practice2")
    revision = subprocess.check_output(
        ["git", "-C", str(PLAN_PATH.parent), "log", "-1", "--format=%H", "--",
         "train.py", "requirements.txt", "requirements-colab.txt"], text=True
    ).strip() or "local"
    completed = {name: previous_attempt(root, name, spec, hardware) for name, spec in experiments.items()}
    if not args.export_only:
        prepare_assets()
        for name in selected:
            spec = experiments[name]
            run_dir = completed[name]
            if run_dir is None:
                attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
                run_dir = root / name / attempt
                run_dir.mkdir(parents=True)
            if not (run_dir / "training.json").is_file() and not (run_dir / "result.json").is_file():
                print(f"Обучение {name} на {hardware}. Логи и чекпоинты: {run_dir}", flush=True)
                train(run_dir, spec, args.device, hardware, revision)
                gc.collect()
                jax.clear_caches()
                if args.device == "cuda:0":
                    torch.cuda.empty_cache()
            if not (run_dir / "result.json").is_file() or (
                not args.no_video and not list(run_dir.glob("*.mp4"))
            ):
                print(f"Инференс {name} из финального чекпоинта", flush=True)
                evaluate(run_dir, spec, args.device, videos=not args.no_video)
                gc.collect()
                jax.clear_caches()
            completed[name] = run_dir
            export_results(root, experiments, completed, smoke=args.smoke)
    else:
        export_results(root, experiments, completed, smoke=args.smoke)


if __name__ == "__main__":
    main()
