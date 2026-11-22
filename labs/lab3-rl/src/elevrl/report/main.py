"""Self-contained HTML report built from the experiment summary."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from ..agents import make_agent
from ..config import Config
from ..env import ElevatorEnv
from ..evaluate import read_json
from ..logging_utils import get_logger
from ..viz import plots
from ..viz.rollout import render_gif, run_frames
from .html import esc, figure, fmt_ci, fmt_mean, page, section, table

logger = get_logger()

METHOD_LABELS = {
    "random": "random",
    "round_robin": "round-robin",
    "nearest": "nearest car",
    "collective": "collective control",
    "oracle": "oracle (ETA)",
    "dqn": "Double DQN",
    "tabular": "tabular Q",
}
ABLATION_LABELS = {
    "with_wait_action": "действие «подождать»",
    "no_direction_state": "без направления движения",
    "no_abandon_penalty": "без штрафа за ушедших",
    "high_stop_penalty": "высокая плата за остановку",
    "no_pickup_shaping": "без shaping времени подачи",
}


def _stats(summary: dict[str, Any], name: str) -> dict[str, dict[str, float]] | None:
    for group in ("baselines", "agents", "ablation"):
        block = summary.get(group, {}).get(name)
        if block:
            return block["metrics"]  # type: ignore[no-any-return]
    return None


def _metric_rows(summary: dict[str, Any], names: list[tuple[str, str]]) -> list[list[object]]:
    rows: list[list[object]] = []
    for name, label in names:
        metrics = _stats(summary, name)
        if metrics is None:
            continue
        rows.append(
            [
                label,
                fmt_ci(metrics["return"]),
                fmt_ci(metrics["mean_wait"]),
                fmt_ci(metrics["p95_wait"]),
                fmt_mean({"mean": metrics["abandon_rate"]["mean"] * 100, "ci_low": 0, "ci_high": 0}, 1),
                fmt_mean(metrics["stops_per_pax"], 2),
                fmt_mean(metrics["fairness"], 2),
            ]
        )
    return rows


def _stress_rows(summary: dict[str, Any]) -> list[list[object]]:
    rows: list[list[object]] = []
    for scenario, policies in summary.get("stress_results", {}).items():
        for policy, evaluation in policies.items():
            metrics = evaluation["metrics"]
            rows.append(
                [
                    scenario,
                    METHOD_LABELS.get(policy, policy),
                    fmt_ci(metrics["return"]),
                    fmt_mean(metrics["mean_wait"], 1),
                    fmt_mean({"mean": metrics["abandon_rate"]["mean"] * 100, "ci_low": 0, "ci_high": 0}, 1),
                ]
            )
    return rows


def _versions(cfg: Config) -> str:
    kind = cfg.experiments.main_agents[0] if cfg.experiments.main_agents else "dqn"
    path = cfg.output.out_dir / "runs" / f"{kind}_s0" / "run_meta.json"
    if not path.exists():
        return ""
    meta = read_json(path)
    return table(
        ["поле", "значение"],
        [
            ("python", meta.get("python", "—")),
            ("numpy", meta.get("numpy", "—")),
            ("torch", meta.get("torch", "—")),
            ("gymnasium", meta.get("gymnasium", "—")),
            ("cuda", meta.get("cuda", "—")),
            ("git", meta.get("git", "—")),
        ],
    )


def _artifact_figures(cfg: Config, summary: dict[str, Any], figures: Path) -> list[str]:
    blocks: list[str] = []
    kind = cfg.experiments.main_agents[0] if cfg.experiments.main_agents else "dqn"
    checkpoint = cfg.output.out_dir / "runs" / f"{kind}_s0" / "agent.pt"
    if not checkpoint.exists():
        blocks.append(
            '<div class="note">Чекпоинт главного агента не найден: карта политики и rollout '
            "не построены. Запустите <code>uv run python -m elevrl.cli experiments</code>.</div>"
        )
        return blocks
    env = ElevatorEnv(cfg)
    agent = make_agent(cfg, env, kind, 0)
    agent.load(checkpoint)
    policy_map = plots.policy_map(cfg, agent, figures / "policy_map.png")
    waits = plots.wait_hist(cfg, agent, figures / "wait_hist.png")
    frames, _ = run_frames(
        cfg,
        lambda environment: int(agent.act(agent.encode(environment), explore=False)),
        seed=0,
    )
    gif = render_gif(cfg, frames, figures / "rollout.gif", max_frames=120)
    shutil.copyfile(gif, checkpoint.parent / "rollout.gif")
    blocks.extend(
        [
            figure(policy_map, "Карта политики: как часто агент выбирает ближайшую машину."),
            figure(waits, "Распределение ожидания: агент против collective control на одном seed."),
            figure(gif, "Rollout одного eval-эпизода: дом в разрезе, машины и очереди."),
        ]
    )
    return blocks


def build_report(cfg: Config) -> Path:
    report_dir = cfg.output.report_dir
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    summary_path = cfg.output.out_dir / "summary.json"
    if not summary_path.exists():
        path = report_dir / "index.html"
        path.write_text(
            page(
                "RL: диспетчер лифтов",
                "отчёт ещё не собран",
                [
                    '<div class="note bad">Нет <code>outputs/summary.json</code>. '
                    "Сначала запустите <code>python -m elevrl.cli experiments</code>.</div>"
                ],
            ),
            encoding="utf-8",
        )
        return path
    summary: dict[str, Any] = read_json(summary_path)
    curves = plots.learning_curves(summary, figures / "learning_curves.png")
    ablation = plots.ablation_bars(summary, figures / "ablation.png")
    stress = plots.stress_bars(summary, figures / "stress.png")
    names = [
        (name, METHOD_LABELS[name])
        for name in cfg.experiments.baselines
        if name in summary.get("baselines", {})
    ]
    names += [
        (name, METHOD_LABELS.get(name, name))
        for name in cfg.experiments.main_agents
        if name in summary.get("agents", {})
    ]
    names += [
        (name, "ablation: " + ABLATION_LABELS.get(name, name))
        for name in cfg.experiments.ablations
        if name in summary.get("ablation", {})
    ]
    metrics_table = table(
        [
            "метод",
            "return",
            "ожидание, с",
            "p95, с",
            "ушли, %",
            "остановок/пасс.",
            "справедливость",
        ],
        _metric_rows(summary, names),
    )
    ablation_table = table(
        ["вариант", "return", "ожидание, с", "p95, с", "ушли, %", "остановок/пасс."],
        [
            [
                ABLATION_LABELS.get(name, name),
                fmt_ci(block["metrics"]["return"]),
                fmt_ci(block["metrics"]["mean_wait"]),
                fmt_ci(block["metrics"]["p95_wait"]),
                fmt_mean(
                    {
                        "mean": block["metrics"]["abandon_rate"]["mean"] * 100,
                        "ci_low": 0,
                        "ci_high": 0,
                    },
                    1,
                ),
                fmt_mean(block["metrics"]["stops_per_pax"], 2),
            ]
            for name, block in summary.get("ablation", {}).items()
        ],
    )
    stress_table = table(
        ["сценарий", "метод", "return", "ожидание, с", "ушли, %"],
        _stress_rows(summary),
    )
    main_kind = cfg.experiments.main_agents[0] if cfg.experiments.main_agents else "dqn"
    main_metrics = summary.get("agents", {}).get(main_kind, {}).get("metrics", {})
    oracle = summary.get("baselines", {}).get("oracle", {}).get("metrics", {})
    collective = summary.get("baselines", {}).get("collective", {}).get("metrics", {})
    timings = summary.get("timings", {})
    artifact_blocks = _artifact_figures(cfg, summary, figures)
    total = timings.get("total_seconds", 0.0)
    subtitle = (
        f"прогон {esc(cfg.output.run_name)}, seed {', '.join(str(s) for s in summary.get('eval_seeds', []))}, "
        f"eval {summary.get('eval_episodes', '—')} эпизодов на seed"
    )
    blocks = [
        section(
            "1. Задача и MDP",
            "<p>Дом с несколькими этажами и группой лифтов. Пассажиры приходят по "
            "профилю нагрузки, у каждого есть этаж назначения и терпение. Диспетчер "
            "для каждого ожидающего решает, какая машина за ним поедет.</p>",
            table(
                ["элемент", "описание"],
                [
                    (
                        "состояние",
                        "по каждой машине: этаж, направление, загрузка, число заявленных "
                        "остановок, назначенные пассажиры, расстояние до цели; по каждому "
                        "этажу: очереди вверх/вниз и максимальное ожидание; агрегаты: "
                        "время дня, ожидание, ушедшие, фаза профиля",
                    ),
                    ("действие", "номер машины для самого давно ждущего пассажира без назначения"),
                    (
                        "переход",
                        "событийное время: приход заявки, движение машины, открытие/закрытие "
                        "дверей, посадка и высадка, уход по терпению",
                    ),
                    (
                        "награда",
                        "<code>r = −(∫ ждущих dt)/W0 − c_abandon·N_abandoned "
                        "− c_stop·N_stops − c_pickup·ETA_pickup/W0</code>",
                    ),
                    ("эпизод", "один модельный день плюс время на дренаж очереди"),
                    ("стохастичность", "приходы, этажи назначения и терпение; всё по seed"),
                ],
            ),
            '<div class="note">Reward — стоимость обслуживания, а не метка. '
            "Интеграл очереди — главная часть; штрафы за ушедших и остановки ограничивают "
            "обходные стратегии. <code>ETA_pickup</code> — shaping, который помогает "
            "кредитному присваиванию; его вклад проверяется ablation.</div>",
        ),
        section(
            "2. Среда и протокол",
            table(
                ["параметр", "значение"],
                [
                    ("этажей", cfg.building.floors),
                    ("машин", cfg.building.cars),
                    ("ёмкость", cfg.building.capacity),
                    ("секунд на этаж", cfg.building.seconds_per_floor),
                    ("двери, с", cfg.building.door_seconds),
                    ("длина дня, ч", round(cfg.demand.day_seconds / 3600, 2)),
                    ("seed обучения", ", ".join(str(s) for s in cfg.experiments.seeds)),
                    ("eval-эпизодов на seed", summary.get("eval_episodes", "—")),
                    ("eval-seed", ", ".join(str(s) for s in summary.get("eval_seeds", []))),
                ],
            ),
            "<p>Eval идёт на отдельных seed, без исследования: ε-жадный выбор заменён "
            "на <code>argmax</code>. Baselines считаются на тех же eval-эпизодах.</p>",
        ),
        section(
            "3. Агенты",
            "<p><b>Double DQN</b> — главный агент: MLP по плоскому наблюдению, replay "
            "buffer, target network, двойная оценка цели, Huber loss, Adam. Ядро "
            "написано в проекте, без stable-baselines3.</p>",
            "<p><b>Табличный Q-learning</b> — второй агент и ablation «tabular vs "
            "neural». Таблица ключуется признаками действия: ранг машины по расстоянию, "
            "совпадение направления, загрузка и контекст очереди. Переходы сворачиваются "
            "в n-шаговые возвраты и переигрываются из буфера.</p>",
        ),
        section(
            "4. Результаты",
            "<p>Среднее и 95% доверительный интервал. У эвристик интервал считается по "
            "eval-seed, у обучаемых агентов — по seed обучения (по пять запусков). "
            "Метрики — на eval-эпизодах без исследования.</p>",
            metrics_table,
            "<p>По среднему DQN лучше random, round-robin и nearest; с nearest интервалы "
            "пересекаются. С collective control разница в пределах интервала, ETA-oracle "
            "остаётся верхней границей. Табличный вариант не лучше random — это главный "
            "отрицательный результат сравнения алгоритмов.</p>",
            figure(curves, "Кривые обучения; полосы — 95% CI по seed, пунктир — эвристики."),
        ),
        section(
            "5. Ablation",
            "<p>Каждый вариант меняет одну компоненту относительно главного агента или "
            "табличного baseline.</p>",
            ablation_table,
            figure(ablation, "Return по вариантам; усы — 95% CI по seed."),
        ),
        section(
            "6. Stress test",
            "<p>Сценарии меняют распределение спроса; в <code>car_out</code> одна машина "
            "убрана и агент переобучен на флоте из двух машин, потому что вход сети "
            "зависит от размера флота.</p>",
            stress_table,
            figure(stress, "Return по сценариям и политикам."),
            "<p>На утреннем пике и после потери машины DQN лучше collective control; "
            "на невиденных вечернем и обеденном потоках он деградирует. Oracle выигрывает "
            "во всех сценариях. Это ожидаемый перенос: политика обучена на утреннем "
            "профиле и не переносится на обратный поток без дообучения.</p>",
        ),
        section(
            "7. Политика и rollout",
            "<p>Карта политики показывает, как часто агент выбирает ближайшую машину "
            "при разной длине очереди и расстоянии. GIF — один eval-эпизод целиком.</p>",
            *artifact_blocks,
        ),
        section(
            "8. Reward hacking и неудачи",
            "<ul>"
            "<li>Действие «подождать» — главный найденный обход: агент откладывает "
            "назначение, очередь растёт, доля ушедших резко увеличивается. В основном "
            "MDP действие отключено, вариант с ним вынесен в ablation.</li>"
            "<li>Снятие штрафа за ушедших не увеличило долю ушедших на этом горизонте: "
            "агент не нашёл такого обхода. Но reward перестаёт различать «дождался» и "
            "«ушёл», поэтому замена опасна как дизайн, даже если эффект не проявился.</li>"
            "<li>Высокая плата за остановку не ухудшила ожидание и p95: разница с "
            "табличным baseline в пределах разброса. Экономия остановок не превратилась "
            "в обход метрики.</li>"
            "<li>Shaping времени подачи не даёт измеренного выигрыша: DQN без него не "
            "хуже, поэтому основной результат на shaping не опирается. Направление "
            "движения в наблюдении тоже оказалось избыточным — абляция не отличается от "
            "полного наблюдения.</li>"
            "<li>Табличный агент упирается в дискретизацию: он различает ранг машины, "
            "но теряет абсолютное расстояние и взаимодействие загрузки с маршрутом. "
            "На длинном дне он не обгоняет random.</li>"
            "<li>Нейросетевая политика привязана к размеру флота: потеря машины требует "
            "переобучения, zero-shot переноса на другое число машин нет.</li>"
            "</ul>",
        ),
        section(
            "9. Ограничения",
            "<ul>"
            "<li>спрос синтетический: профиль и терпение заданы, реальных трасс здания нет;</li>"
            "<li>время движения линейно по этажам, без ускорения, энергии и износа;</li>"
            "<li>пассажиры не пересаживаются и не выбирают лестницу;</li>"
            "<li>ёмкость и посадка упрощены: назначенный пассажир садится в свою машину;</li>"
            "<li>один прогон сетки занимает десятки минут CPU; smoke-конфиг — секунды.</li>"
            "</ul>",
        ),
        section(
            "10. Воспроизведение",
            "<pre>docker compose build\n"
            "docker compose up smoke      # короткий прогон и отчёты\n"
            "docker compose up app        # полная сетка\n"
            "docker compose up demo       # играбельная страница на :8000</pre>",
            "<p>Локально: <code>uv sync --all-groups</code>, затем "
            "<code>uv run python -m elevrl.cli smoke --config configs/smoke.yaml</code>.</p>",
            _versions(cfg),
            f'<p class="small">Полный прогон: {total / 60:.1f} мин. '
            f"Артефакты: <code>{esc(cfg.output.out_dir)}</code>, "
            f"<code>{esc(cfg.output.report_dir)}</code>.</p>",
        ),
    ]
    path = report_dir / "index.html"
    path.write_text(
        page("RL: диспетчер лифтов", subtitle, blocks),
        encoding="utf-8",
    )
    logger.info("wrote %s", path)
    return path
