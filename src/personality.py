"""Character personality lines and context-aware Russian phrases."""

from __future__ import annotations

import datetime as _dt
import random


HEADPAT_LINES = [
    "Хе-хе, приятно! Только корону не сбей~",
    "Ура, поглаживания! Заряд уюта +100%.",
    "Осторожнее с хвостиками, я их только завила!",
    "Если будешь так гладить, я начну мурлыкать вместо тостера.",
    "Спасибо! С такой поддержкой любая задача по плечу.",
]

TOAST_BAG_LINES = [
    "Тостик передает привет! Он сегодня особенно румяный.",
    "Это моя счастливая сумочка-тост! Внутри — только важные мелочи.",
    "Видишь пиксельную улыбку на тосте? Он тоже за тебя болеет!",
]

BAGUETTE_LINES = [
    "Эй! Багет в кобуре — это стратегический запас Neo Patisserie!",
    "Хрустящий багет всегда наготове. Вдруг срочно понадобится перекус?",
    "Тактический багет заряжен на 100%!",
]

HEADPHONES_LINES = [
    "В наушниках играет идеальный лоу-фай бит для работы за ПК.",
    "Мониторю атмосферу на твоём рабочем столе!",
    "Если включишь музыку — считай, я уже подтанцовываю.",
]

BODY_TAP_LINES = [
    "Я здесь! Если нужен таймер или заметка — жми правой кнопкой.",
    "Neo Patisserie на связи! Как продвигаются дела?",
    "Не забывай выпрямлять спину и давать глазам минутку отдыха.",
    "Готова помочь с фокусом! Запустить тебе Pomodoro-таймер?",
]

DRAG_START_LINES = [
    "Ой! Куда это мы переезжаем?",
    "Уиии, только багет не вырони!",
    "Меняем позицию на рабочем столе?",
]

DRAG_LAND_LINES = [
    "Вот тут отличное местечко!",
    "Приземление прошло успешно~",
    "Теперь я буду присматривать отсюда!",
]

SLEEPY_LINES = [
    "М-м... всё так тихо... можно я чуть-чуть подремлю?",
    "З-з-з... тёплые булочки... свежий круассан...",
    "Если что — я на низком энергопотреблении~",
]

WAKE_LINES = [
    "Ой, я не спала! Просто проверяла веки изнутри!",
    "Я снова в строю! Что будем делать?",
]

MUSIC_START_LINES = [
    "О, музыка! Ловлю ритм~",
    "Отличный трек! Буду подтанцовывать в такт♪",
    "В наушниках пошёл бит — включаю грув Neo Patisserie!",
    "Слышу музыку! Настрой сразу +100% к уюту♪",
]

GREETINGS_MORNING = [
    "Доброе утро! Свежий виртуальный круассан и продуктивный настрой готовы.",
    "С добрым утром! Начнём день спокойно и без суеты.",
]

GREETINGS_DAY = [
    "Привет! Neo Patisserie на дежурстве на твоём экране.",
    "Хорошего дня! Я буду тихонько составлять тебе компанию.",
]

GREETINGS_EVENING = [
    "Добрый вечер! Как прошёл день? Не забудь немного отдохнуть.",
    "Вечерний режим Neo Patisserie включён — работаем в уюте.",
]

GREETINGS_NIGHT = [
    "Ого, уже ночь! Пожалуйста, береги глаза и не забывай про сон~",
    "Ночная смена? Держи виртуальный тёплый чай и не перегружайся!",
]


def pick_greeting(now: _dt.datetime | None = None) -> str:
    """Return a time-of-day appropriate Russian greeting."""
    hour = (now or _dt.datetime.now()).hour
    if 5 <= hour < 12:
        return random.choice(GREETINGS_MORNING)
    if 12 <= hour < 18:
        return random.choice(GREETINGS_DAY)
    if 18 <= hour < 23:
        return random.choice(GREETINGS_EVENING)
    return random.choice(GREETINGS_NIGHT)


def pick_zone_line(zone: str) -> str:
    """Pick a line corresponding to the clicked character body zone."""
    mapping = {
        "head": HEADPAT_LINES,
        "headphones": HEADPHONES_LINES,
        "toast": TOAST_BAG_LINES,
        "baguette": BAGUETTE_LINES,
    }
    pool = mapping.get(zone, BODY_TAP_LINES)
    return random.choice(pool)
