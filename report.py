"""Строит графики по TensorBoard и собирает отчёт из записанных результатов."""

import csv
import json
import math
import tempfile
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def training_events(run_dir):
    return EventAccumulator(str(run_dir), size_guidance={"scalars": 0}).Reload()


def read_reward_curve(run_dir):
    return sorted(training_events(run_dir).Scalars("Train/mean_reward"), key=lambda event: event.step)


def elapsed_through(events, last_iteration):
    scalar_tags = events.Tags()["scalars"]
    return sum(
        event.value
        for tag in ("Perf/collection_time", "Perf/learning_time")
        if tag in scalar_tags
        for event in events.Scalars(tag)
        if event.step <= last_iteration
    )


def reward_curve(run_dir, num_envs, steps_per_env):
    samples = read_reward_curve(run_dir)
    if not samples or not all(math.isfinite(sample.value) for sample in samples):
        raise ValueError(f"{run_dir}: требуется конечная награда в TensorBoard")

    with (run_dir / "reward.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["iteration", "environment_steps", "mean_reward"])
        writer.writerows(
            (sample.step, (sample.step + 1) * num_envs * steps_per_env, sample.value) for sample in samples
        )

    fig, axis = plt.subplots(figsize=(8, 4))
    axis.plot([sample.step for sample in samples], [sample.value for sample in samples], color="#2463a6")
    axis.set(title=run_dir.parent.name, xlabel="Итерация PPO", ylabel="Средняя награда за эпизод")
    axis.grid(alpha=0.25)
    fig.savefig(run_dir / "reward.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return samples[-1].step, samples[-1].value


def comparison_plot(runs, destination):
    fig, axis = plt.subplots(figsize=(8, 4))
    for experiment in ("baseline", "max_iters_500"):
        samples = read_reward_curve(runs[experiment])
        axis.plot([sample.step for sample in samples], [sample.value for sample in samples], label=experiment)
    axis.set(xlabel="Итерация PPO", ylabel="Средняя награда за эпизод")
    axis.legend()
    axis.grid(alpha=0.25)
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


def describe_curve(run_dir):
    samples = read_reward_curve(run_dir)
    span = min(50, len(samples))
    if span < 2:
        return "Записана одна точка после завершённого эпизода."
    values = [sample.value for sample in samples]
    summary = (
        f"Средняя награда в первых {span} записанных итерациях {mean(values[:span]):.2f}, "
        f"в последних {span} − {mean(values[-span:]):.2f}. "
        f"Стандартное отклонение на последнем участке {stdev(values[-span:]):.2f}."
    )
    if len(values) >= 2 * span:
        recent_change = mean(values[-span:]) - mean(values[-2 * span:-span])
        summary += f" Изменение среднего между двумя последними окнами по {span} итераций {recent_change:+.2f}."
    return summary


def setting_text(name, spec, baseline):
    settings = [f"EXP_NAME = {name!r}"]
    if name in ("baseline", "smoke"):
        settings.extend([f"NUM_ENVS = {spec['num_envs']}", f"MAX_ITERS = {spec['max_iterations']}"])
    elif spec["max_iterations"] != baseline["max_iterations"]:
        settings.append(f"MAX_ITERS = {spec['max_iterations']}")
    elif spec["num_envs"] != baseline["num_envs"]:
        settings.append(f"NUM_ENVS = {spec['num_envs']}")
    else:
        settings.extend(
            f"env_cfg.reward_config.scales.{key} = {value}"
            for key, value in spec["reward_scales"].items()
            if value != baseline["reward_scales"][key]
        )
    return settings


def conclusions(results):
    baseline = results.get("baseline")
    if baseline is None or len(results) < 2:
        return []
    analysis = ["", "## Сравнение с baseline", ""]
    for name in ("max_iters_500", "box_target_strong", "qpos_strong", "gripper_box_half"):
        if name not in results:
            continue
        result = results[name]
        reward_change = result["final_mean_reward"] - baseline["final_mean_reward"]
        success_change = result["successes"] - baseline["successes"]
        rate_change = 100 * (result["success_rate"] - baseline["success_rate"])
        time_change = (result["elapsed_seconds"] / baseline["elapsed_seconds"] - 1) * 100
        analysis.append(
            f"- **{name}**. Δ mean_reward {reward_change:+.2f}, Δ SR {rate_change:+.0f} п.п., "
            f"изменение времени обучения {time_change:+.1f}%."
        )
        if name == "max_iters_500":
            analysis[-1] += " Функция награды совпадает с baseline, поэтому обе метрики можно сравнивать напрямую."
        elif name == "box_target_strong":
            analysis[-1] += " Более высокий вес повышает вклад приближения куба к цели после подхода гриппера."
        elif name == "qpos_strong":
            analysis[-1] += " Большая награда за сохранение исходной позы может сочетаться с низким SR."
        else:
            reward_match = "подтвердилось" if reward_change < 0 else "не подтвердилось"
            sr_match = "подтвердилось" if success_change < 0 else "не подтвердилось"
            contacts = sum(episode["reached_box"] for episode in result["episodes"])
            baseline_contacts = sum(episode["reached_box"] for episode in baseline["episodes"])
            analysis[-1] += (
                f" Предсказание о снижении mean_reward {reward_match}, о снижении SR {sr_match}. "
                f"Число эпизодов с подходом гриппера {baseline_contacts} → {contacts}."
            )
    if {"max_iters_500", "box_target_strong", "qpos_strong"} <= results.keys():
        variants = ("max_iters_500", "box_target_strong", "qpos_strong")
        changes = {name: abs(results[name]["successes"] - baseline["successes"]) for name in variants}
        largest = max(changes.values())
        names = ", ".join(f"`{name}`" for name in variants if changes[name] == largest)
        analysis.extend([
            "",
            f"Наибольшее отклонение от baseline по SR среди трёх заданных вариантов — {largest * 10} п.п. ({names}). "
            "SR измеряет выполнение одной и той же задачи. При изменении весов абсолютное отличие mean_reward "
            "включает изменение самой функции награды. Оценки получены на одном обучении и десяти эпизодах на вариант.",
        ])
    return analysis


def export_results(root, experiments, attempts, *, smoke=False):
    root.mkdir(parents=True, exist_ok=True)
    runs = {name: path for name, path in attempts.items() if path is not None and (path / "result.json").is_file()}
    results = {name: json.loads((path / "result.json").read_text(encoding="utf-8")) for name, path in runs.items()}
    baseline = results.get("baseline")
    baseline_spec = experiments.get("baseline")
    rows = []
    details = []
    for name, spec in experiments.items():
        settings = " · ".join(f"`{line}`" for line in setting_text(name, spec, baseline_spec))
        if name not in results:
            rows.append([name, settings, "", "—", "—", "—", "—", "—", "Ожидает прогона", "—"])
            continue
        result = results[name]
        reward = result["final_mean_reward"]
        success = f"{result['successes']}/{result['episode_count']}"
        reward_delta = rate_delta = "—"
        if baseline is not None and name != "baseline":
            reward_delta = f"{reward - baseline['final_mean_reward']:+.2f}"
            rate_delta = f"{100 * (result['success_rate'] - baseline['success_rate']):+.0f} п.п."
        contacts = sum(episode["reached_box"] for episode in result["episodes"])
        lifts = sum(episode["lifted_box"] for episode in result["episodes"])
        count = result["episode_count"]
        behavior = f"Гриппер приблизился к кубу в {contacts}/{count} эпизодах. Куб поднялся выше 0,20 м в {lifts}/{count}."
        rows.append([
            name, settings, "", f"{reward:.2f}", success, f"{result['elapsed_seconds'] / 60:.2f} мин",
            reward_delta, rate_delta, behavior, f"[PNG]({name}/reward.png) · [данные]({name}/result.json)",
        ])
        video_links = " · ".join(f"[{path.stem}]({name}/{path.name})" for path in sorted(runs[name].glob("*.mp4")))
        final_distance = result["mean_final_distance_m"]
        distance = "—" if final_distance is None else f"{final_distance:.3f} м"
        detail = (
            f"- **{name}**. {describe_curve(runs[name])} "
            f"Пройдено {result['environment_steps']:,} шагов среды, "
            f"среднее конечное расстояние до цели {distance}."
        )
        if result.get("resumed_from_iteration") is not None:
            detail += f" Обучение возобновлено после итерации {result['resumed_from_iteration']}."
        details.append(f"{detail} Видео · {video_links}" if video_links else detail)

    title = "Технический прогон PandaPickCube" if smoke else "PandaPickCube · результаты практики № 2"
    columns = [
        "Эксперимент", "Изменения в коде (Colab)", "Команда запуска", "mean_reward", "SR",
        "Время", "Δ mean_reward", "Δ SR", "Поведение", "График и данные",
    ]
    text = [
        f"# {title}", "",
        f"Завершено {len(results)} из {len(experiments)} запусков.", "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    text.extend("| " + " | ".join(row) + " |" for row in rows)
    if details:
        text.extend(["", "## Инференс и динамика награды", "", *details])
    text.extend(conclusions(results))

    destination = root / "physicalai-results.zip"
    with tempfile.TemporaryDirectory() as temp_dir:
        staging = Path(temp_dir)
        if all(name in runs for name in ("baseline", "max_iters_500")):
            comparison_plot(runs, staging / "scale-comparison.png")
            text.extend(["", "![Сравнение baseline и 500 итераций](scale-comparison.png)"])
        if not smoke:
            text.extend(["", "[Методика и предварительные гипотезы](../report.md)"])
        with (staging / "observations.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows)
        pending = destination.with_suffix(".tmp")
        with ZipFile(pending, "w", ZIP_DEFLATED) as archive:
            archive.writestr("results/README.md", "\n".join(text) + "\n")
            for file in staging.iterdir():
                archive.write(file, f"results/{file.name}")
            for name, path in runs.items():
                for filename in ("config.json", "result.json", "reward.csv", "reward.png"):
                    archive.write(path / filename, f"results/{name}/{filename}")
                for video in sorted(path.glob("*.mp4")):
                    archive.write(video, f"results/{name}/{video.name}")
        pending.replace(destination)
    print(f"Отчёт и графики ({len(results)}/{len(experiments)}): {destination}", flush=True)
