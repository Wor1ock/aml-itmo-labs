"""EDA page: environment parameters, demand, queues and wait distributions."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..logging_utils import get_logger
from ..viz import plots
from .html import figure, page, section, table

logger = get_logger()


def build_eda(cfg: Config) -> Path:
    report_dir = cfg.output.report_dir
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rate = plots.eda_rate(cfg, figures / "eda_rate.png")
    patience = plots.eda_patience(cfg, figures / "eda_patience.png")
    waits = plots.eda_waits(cfg, figures / "eda_waits.png")
    queues = plots.eda_queues(cfg, figures / "eda_queues.png")
    total = sum(
        segment.rate * (segment.end - segment.start) for segment in cfg.demand.schedule
    )
    params = table(
        ["параметр", "значение"],
        [
            ("этажей", cfg.building.floors),
            ("лифтов", cfg.building.cars),
            ("ёмкость машины", cfg.building.capacity),
            ("секунд на этаж", cfg.building.seconds_per_floor),
            ("стоянка с открытыми дверями, с", cfg.building.door_seconds),
            ("длина дня, ч", round(cfg.demand.day_seconds / 3600, 2)),
            ("среднее терпение, с", cfg.demand.patience_mean),
            ("границы терпения, с", f"{cfg.demand.patience_min:.0f}–{cfg.demand.patience_max:.0f}"),
            ("ожидаемое число заявок", round(total, 1)),
            ("seed", cfg.train.seed),
        ],
    )
    blocks = [
        '<p class="lead">Синтетическая среда: дом с лифтами и очередями. '
        "Все распределения задаются конфигом и seed, данные не скачиваются.</p>",
        section("Параметры среды", params),
        section(
            "Профиль нагрузки",
            "<p>Кусочно-постоянная интенсивность и рисунок потока: утро — из холла вверх, "
            "обед — двусторонний поток, остальное время — межэтажные поездки.</p>",
            figure(rate, "Заданная интенсивность и фактически сгенерированные заявки, seed 0."),
        ),
        section(
            "Терпение пассажиров",
            "<p>Терпение — усечённое экспоненциальное распределение. Пассажир уходит, "
            "если не дождался машину.</p>",
            figure(patience, "Распределение терпения на одном дне, seed 0."),
        ),
        section(
            "Очереди и ожидание при эвристиках",
            "<p>Ниже — поведение среды без обученного агента: длина очереди во времени "
            "и распределение ожидания для случайной, ближайшей и коллективной политик.</p>",
            figure(queues, "Число ждущих пассажиров по ходу дня при collective control."),
            figure(waits, "Ожидание пассажиров на одном и том же seed для трёх эвристик."),
        ),
        section(
            "Детерминизм",
            "<p>Приходы, этажи назначения и терпение генерируются одним "
            "<code>numpy.random.Generator</code> из seed. Одинаковый seed и одинаковые "
            "действия дают одинаковую траекторию; это проверяет "
            "<code>tests/test_env.py</code>.</p>",
        ),
    ]
    path = report_dir / "eda.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        page(
            "EDA: диспетчер лифтов",
            f"конфиг {cfg.output.run_name}, seed {cfg.train.seed}",
            blocks,
        ),
        encoding="utf-8",
    )
    logger.info("wrote %s", path)
    return path
