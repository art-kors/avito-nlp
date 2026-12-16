"""Правила извлечения цены покупателя из диалогов Авито.

Модуль не зависит от pandas/numpy и работает на стандартной библиотеке.
Основная точка входа:

    from utils.price_filter import predict_row, predict_payload

    answer = predict_row({"payload": payload, "vertical": "Goods"})

Возвращает либо точную подстроку из сообщения покупателя, либо "NONE".
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

NONE = "NONE"

# Пороги уверенности подобраны на val: в Services цена встречается редко,
# поэтому туда нужен более высокий порог.
VERTICAL_THRESHOLDS = {
    "Goods": 0.75,
    "Transport": 0.5,
    "Realty": 1.5,
    "Services": 1.75,
}

# ---------------------------------------------------------------------------
# Регулярные выражения для цен
# ---------------------------------------------------------------------------

_SP = " \u00a0"  # обычный и неразрывный пробел

# Число: 12 500, 1.500.000, 45.000, 12,5, 6.2, 500:000
_NUMBER = (
    rf"\d{{1,3}}(?:[{_SP}]*[.,:'’]?[{_SP}]*\d{{3}})+(?:[.,]\d+)?"
    r"|\d+(?:[.,'’]\d+)?"
)

_SCALE = (
    r"(?:(?:тыс[а-яё]*|тыщ[а-яё]*|тыч[а-яё]*|тиш[а-яё]*|тис[а-яё]*|"
    r"тр|т\.?р\.?|т|к|млн[а-яё]*|"
    r"мил(?:л)?[а-яё]*|миллион[а-яё]*|мильон[а-яё]*|млрд[а-яё]*|"
    r"лям[а-яё]*|ляр[а-яё]*|кк|мл)(?![а-яё]))"
)
_CURRENCY = r"(?:(?:₽|руб[а-яё]*|рэ|р\.?|\$|€|у\.?е\.?|дирхам[а-яё]*)(?![а-яё]))"
# Цена + необязательная разрядность + необязательная валюта.
_SUFFIX = (
    rf"(?:(?:[{_SP}]*\.?[{_SP}]*{_SCALE})"
    rf"(?:[{_SP}]*\.?[{_SP}]*{_CURRENCY})?\.?"
    rf"|(?:[{_SP}]*\.?[{_SP}]*{_CURRENCY})\.?)?"
)

_PRICE_RE = re.compile(rf"^(?:{_NUMBER}){_SUFFIX}$", re.IGNORECASE)

# Составные цены: "1 млн 50", "2м 400", "4млн 900 т" — вторая часть обычно
# означает тысячи. Для обычной цены "м" не считаем разрядностью (это метры),
# но внутри составной записи "2м 400" — считаем.
_COMPOSITE_SCALE = rf"(?:{_SCALE}|м(?![а-яё]))"
_COMPOSITE_PRICE_RE = re.compile(
    rf"(?P<first>{_NUMBER})[{_SP}]*(?P<scale>{_COMPOSITE_SCALE})"
    rf"[{_SP}]*\.?[{_SP}]+"
    rf"(?P<rest>{_NUMBER})"
    rf"(?:[{_SP}]*\.?[{_SP}]*(?P<rest_scale>{_SCALE}))?"
    rf"(?:[{_SP}]*\.?[{_SP}]*(?P<currency>{_CURRENCY}))?",
    re.IGNORECASE,
)

# Плейсхолдеры вида <PERSON_NAME-#0>, <ADDRESS_HOUSE-#1>, <URL-#0>.
_PLACEHOLDER_RE = re.compile(r"<[A-Z][A-Z0-9_]*(?:-#\d+)?>")

# Слова-числа и сленг. Пока поддерживаем самые частые формы.
_WORD_NUMBER = (
    r"(?:ноль|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь|"
    r"девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|"
    r"пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|"
    r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|"
    r"девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|"
    r"восемьсот|девятьсот|полтора|полторы|полмиллиона|полмиллиарда|"
    r"пару|несколько)"
)
_WORD_SCALE = r"(?:тысяч[а-яё]*|тыщ[а-яё]*|тыч[а-яё]*|тиш[а-яё]*|тис[а-яё]*|миллион[а-яё]*|мильон[а-яё]*|млрд[а-яё]*|миллиард[а-яё]*|лям[а-яё]*|ляр[а-яё]*|сотк[а-яё]*|десятк[а-яё]*|полтинник|штук[а-яё]*|кус(?:ок|ка|ов)?)"
_WORD_PRICE_CORE = (
    rf"(?:{_WORD_NUMBER}(?:[{_SP}]+{_WORD_NUMBER})*|{_WORD_SCALE})"
    rf"(?:[{_SP}]+{_WORD_SCALE})?"
    rf"(?:[{_SP}]+(?:руб[а-яё]*|рэ|р))?"
)
# Словесная цена как отдельное сообщение: "пятьсот тысяч", "миллион".
_WORD_PRICE_RE = re.compile(rf"^(?:{_WORD_PRICE_CORE})$", re.IGNORECASE)
# Словесная цена после явного бюджета: "за сто", "до миллиона".
_WORD_PRICE_AFTER_RE = re.compile(
    rf"(?i)(?<![а-яё])(?:за|рассчитыва[а-яё]*\s+на|бюджет|максимум)\s+"
    rf"({_WORD_PRICE_CORE})(?![а-яё])"
)

# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate:
    """Кандидат-цена: точная подстрока сообщения покупателя."""

    text: str
    start: int
    end: int
    message_index: int
    value: float | None = None
    score: float = 0.0
    reasons: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Извлечение кандидатов
# ---------------------------------------------------------------------------


def mask_placeholders(text: str) -> str:
    """Заменяет плейсхолдеры пробелами, сохраняя длину строки и смещения."""
    return _PLACEHOLDER_RE.sub(lambda m: " " * len(m.group(0)), text)


def _is_start(text: str, pos: int) -> bool:
    if pos == 0:
        return True
    prev = text[pos - 1]
    # Не начинаем внутри числа/числа с разделителем.
    if prev.isdigit():
        return False
    if prev in ".,:'’" and pos > 1 and text[pos - 2].isdigit():
        return False
    # Не начинаем внутри числа с пробелом-разделителем: "100 000".
    if prev in " \u00a0" and pos > 1 and text[pos - 2].isdigit():
        end = pos
        while end < len(text) and text[end].isdigit():
            end += 1
        if end - pos == 3:
            return False
    # Латиница перед цифрой — почти всегда артикул/модель, а не цена.
    if prev.isascii() and prev.isalpha():
        return False
    # "м2", "м3" — площадь/объём, а не цена; "№ 5" — номер.
    if prev.lower() == "м" or prev == "№":
        return False
    return True


def _is_end(text: str, pos: int) -> bool:
    """Граница после pos: не разрываем число/артикул/слово-суффикс."""
    if pos >= len(text):
        return True
    nxt = text[pos]
    prev = text[pos - 1]
    if prev.isdigit() and nxt.isdigit():
        return False
    if prev.isalpha() and nxt.isalpha():
        return False
    if prev.isascii() and prev.isalpha() and nxt.isascii() and nxt.isalpha():
        return False
    # "2000заберу" — частая опечатка: цифра + кириллица допустима.
    return True


def extract_candidates(text: str) -> list[Candidate]:
    """Возвращает все варианты цен в одном сообщении.

    Для одной и той же позиции может быть несколько вариантов записи
    (например, "800", "800 р", "800 р."). Это нужно, чтобы затем выбрать
    точную форму, совпадающую с разметкой.
    """
    masked = mask_placeholders(text)
    found: dict[tuple[int, int], Candidate] = {}

    for m in re.finditer(r"\d", masked):
        start = m.start()
        if not _is_start(masked, start):
            continue

        for end in range(start + 1, min(len(masked), start + 45) + 1):
            if not _is_end(masked, end):
                continue
            raw = masked[start:end].strip()
            if not raw:
                continue
            if not _PRICE_RE.fullmatch(raw):
                continue
            variants = {raw, raw.rstrip(".").strip()}
            for variant in variants:
                if not variant:
                    continue
                vstart = masked.find(variant, start)
                if vstart < 0:
                    continue
                key = (vstart, vstart + len(variant))
                found.setdefault(
                    key,
                    Candidate(
                        text=variant,
                        start=vstart,
                        end=vstart + len(variant),
                        message_index=-1,
                    ),
                )

    # Составные цены: "1 млн 50", "2м 400", "4млн 900 т".
    for m in _COMPOSITE_PRICE_RE.finditer(masked):
        start, end = m.start(), m.end()
        if not _is_start(masked, start) or not _is_end(masked, end):
            continue
        raw = masked[start:end].strip()
        if not raw or not _COMPOSITE_VALUE_RE.fullmatch(raw):
            continue
        found.setdefault(
            (start, start + len(raw)),
            Candidate(text=raw, start=start, end=start + len(raw), message_index=-1),
        )

    # Слова-числа: "миллион", "пятьсот тысяч", "лям", "сотку".
    for m in _WORD_PRICE_RE.finditer(masked):
        raw = m.group(0).strip()
        if not raw:
            continue
        found.setdefault(
            (m.start(), m.start() + len(raw)),
            Candidate(text=raw, start=m.start(), end=m.start() + len(raw), message_index=-1),
        )

    # "за сто", "до миллиона" — словесная цена внутри фразы.
    for m in _WORD_PRICE_AFTER_RE.finditer(masked):
        raw = m.group(1).strip()
        if not raw:
            continue
        start = m.start(1)
        found.setdefault(
            (start, start + len(raw)),
            Candidate(text=raw, start=start, end=start + len(raw), message_index=-1),
        )

    return sorted(found.values(), key=lambda c: (c.start, c.end))


# ---------------------------------------------------------------------------
# Нормализация цены в число
# ---------------------------------------------------------------------------


def _parse_number(raw: str) -> float | None:
    """Пытается превратить числовой фрагмент в float."""
    raw = raw.replace("\u00a0", " ").strip()
    m = re.search(r"\d[\d\s.,:'’]*\d|\d", raw)
    if not m:
        return None
    x = m.group(0).replace(" ", "").replace(":", ".")
    if not x:
        return None

    if "'" in x or "’" in x:
        x = x.replace("’", "'")
        parts = x.split("'")
        if len(parts) > 2 or (
            len(parts) == 2 and len(parts[1]) >= 3 and len(parts[1]) % 3 == 0
        ):
            x = "".join(parts)
        else:
            x = ".".join(parts)

    if "." in x and "," in x:
        # 1.500.000,50 -> 1500000.50
        x = x.replace(".", "").replace(",", ".")
    elif "." in x:
        parts = x.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            x = "".join(parts)
    elif "," in x:
        parts = x.split(",")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3):
            x = "".join(parts)
        else:
            x = x.replace(",", ".")

    try:
        return float(x)
    except ValueError:
        return None


_WORD_VALUES = {
    "ноль": 0,
    "один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2, "три": 3,
    "четыре": 4, "пять": 5, "шесть": 6, "семь": 7, "восемь": 8,
    "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
    "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19, "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200,
    "триста": 300, "четыреста": 400, "пятьсот": 500, "шестьсот": 600,
    "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
    "тысяча": 1_000, "тысячу": 1_000, "тысячи": 1_000, "тысяч": 1_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
    "мильон": 1_000_000, "лям": 1_000_000, "ляма": 1_000_000,
    "ляр": 1_000_000_000, "полтора": 1.5, "полторы": 1.5,
    "полмиллиона": 500_000, "полмиллиарда": 500_000_000,
    "полмиллиона": 500_000, "полтинник": 50, "сотка": 100, "сотку": 100,
    "десятка": 10, "десятку": 10, "штука": 1_000, "кусок": 1_000,
    "пару": 2, "несколько": 3,
}
_WORD_SCALES = {"тысяча", "тысячу", "тысячи", "тысяч", "тыща", "тыщу",
                "тыщи", "миллион", "миллиона", "миллионов", "мильон",
                "миллиард", "миллиарда", "миллиардов", "лям", "ляма",
                "лямов", "ляр", "ляра", "ляров"}


def _parse_word_price(text: str) -> float | None:
    words = re.findall(r"[а-яё]+", text.lower())
    if not words:
        return None
    total = 0.0
    current = 0.0
    found = False
    for word in words:
        if word in _WORD_VALUES:
            value = float(_WORD_VALUES[word])
            found = True
            if word in _WORD_SCALES:
                total += max(current, 1.0) * value
                current = 0.0
            else:
                current += value
        elif word in {"руб", "рублей", "рэ", "р", "наличка", "налом"}:
            continue
    if not found:
        return None
    return total + current


def _scale_multiplier(token: str) -> float:
    token = token.lower()
    if re.search(r"(?:млрд|миллиард|ляр)", token):
        return 1_000_000_000
    if re.search(r"(?:млн|мил|миллион|мильон|лям|кк|^м$)", token):
        return 1_000_000
    if re.search(r"(?:тыс|тыщ|тыч|тиш|тис|тр|т|к|сот)", token):
        return 1_000
    return 1.0


_COMPOSITE_VALUE_RE = re.compile(
    rf"^(?P<first>{_NUMBER})[{_SP}]*(?P<scale>{_COMPOSITE_SCALE})"
    rf"[{_SP}]*\.?[{_SP}]+"
    rf"(?P<rest>{_NUMBER})"
    rf"(?:[{_SP}]*\.?[{_SP}]*(?P<rest_scale>{_SCALE}))?"
    rf"(?:[{_SP}]*\.?[{_SP}]*(?P<currency>{_CURRENCY}))?\.?$",
    re.IGNORECASE,
)


def _composite_value(raw: str) -> float | None:
    m = _COMPOSITE_VALUE_RE.fullmatch(raw)
    if not m:
        return None
    first = _parse_number(m.group("first"))
    rest = _parse_number(m.group("rest"))
    if first is None or rest is None:
        return None
    total = first * _scale_multiplier(m.group("scale"))
    if m.group("rest_scale"):
        total += rest * _scale_multiplier(m.group("rest_scale"))
    elif rest < 1_000:
        total += rest * 1_000
    else:
        total += rest
    return total


def candidate_value(text: str) -> float | None:
    """Числовое значение цены с учётом разрядности (к, тыс, млн)."""
    low = text.lower().replace("\u00a0", " ")
    if not re.search(r"\d", low):
        return _parse_word_price(low)
    composite = _composite_value(low)
    if composite is not None:
        return composite
    base = _parse_number(low)
    if base is None:
        return None

    # Диапазон "60-80 к": берём верхнюю границу.
    range_match = re.search(r"(\d[\d\s.,]*)\s*[-–—]\s*(\d[\d\s.,]*)", low)
    if range_match:
        right = _parse_number(range_match.group(2))
        if right is not None:
            base = right

    if re.search(r"(?:млрд|миллиард|ляр)", low):
        return base * 1_000_000_000
    if re.search(r"(?:млн|мил(?:л)?|миллион|мильон|лям|кк)", low):
        return base * 1_000_000
    if re.search(r"(?:тыс|тыщ|тыч|тиш|тис|тр|т\.?р|сот)", low):
        return base * 1_000
    # "450т", "15к", "20 к" — разрядность вплотную к числу.
    if re.search(r"\d[\s\u00a0]*[тк](?![а-яё])", low):
        return base * 1_000
    return base


# ---------------------------------------------------------------------------
# Контекстные признаки
# ---------------------------------------------------------------------------

# Явные признаки предложения/бюджета покупателя.
_OFFER_WORDS = re.compile(
    r"(?i)(?:"
    r"готов[а-яё]*|готова|готов|"
    r"могу|можем|предлаг[а-яё]*|предлож[а-яё]*|дам|дадим|"
    r"давай[а-яё]*|по\s+рукам|"
    r"заплач[а-яё]*|оплач[а-яё]*|перевед[а-яё]*|"
    r"надума[а-яё]*|сможет|забрать|взять|"
    r"возьм[а-яё]*|взял[а-яё]*|бер[уё][а-яё]*|забер[а-яё]*|"
    r"купл[а-яё]*|купить|"
    r"отдам|отдаю|сможем|сможете|приобрел[а-яё]*|приобрету|"
    r"бюджет[а-яё]*|в\s+пределах|рассчитыва[а-яё]*|располага[а-яё]*|"
    r"потратить|потрачу|максимум|потолок|ориентир[а-яё]*|"
    r"у\s+меня\s+есть|у\s+нас\s+есть|на\s+руках|"
    r"наличк[а-яё]*|налом|наличн[а-яё]*|"
    r"устроит|рассмотр[а-яё]*|интересует|интересно|"
    r"договорим[а-яё]*|столько|столько\s+же|"
    r"по\s+цене|цена\s+для\s+меня|"
    r"хочу|хотел[а-яё]*|хотелось\s+бы|"
    r"район[а-яё]*|порядок\s+цен|"
    r"не\s+дороже"
    r")"
)

# Просьба/вопрос, после которого короткий ответ с числом — это цена.
# Важно не считать вопросом "сколько лет/человек/комнат/метров".
_PRICE_QUESTION = re.compile(
    r"(?i)(?:какая\s+цена|какую\s+цену|за\s+сколько|"
    r"сколько\s+(?:стоит|стоить|хотите|предложите|дадите|отдадите|"
    r"возьмете|возьмёте|планируете|рассчитываете|денег)|"
    r"ваша\s+цена|предложите\s+(?:цену|свою)|торг|уступите|скидк[а-яё]*)"
)

# Слова, указывающие, что рядом не цена покупки, а характеристика.
_UNIT_AFTER = re.compile(
    r"(?i)^[\s,.;:()\-]*(?:"
    r"кв(?:\.|адрат[а-яё]*)?|м2|м²|метр[а-яё]*|сот(?:ок|к[а-яё]*)?|"
    r"час[а-яё]*|мес(?:яц[а-яё]*)?|сут(?:ки|ок)?|дн[а-яё]*|"
    r"год[а-яё]*|лет|мин(?:ут[а-яё]*)?|"
    r"шт(?:ук[а-яё]*)?|кг|гр(?:амм[а-яё]*)?|тонн[а-яё]*|"
    r"см|мм|км|мл|литр[а-яё]*|процент[а-яё]*|%|"
    r"человек|гост[а-яё]*|этаж[а-яё]*|комнат[а-яё]*|"
    r"ряд[а-яё]*|окн[а-яё]*|двер[а-яё]*|труб[а-яё]*|"
    r"рулон[а-яё]*|мешк[а-яё]*|пачк[а-яё]*|коробк[а-яё]*|"
    r"бутыл[а-яё]*|канистр[а-яё]*|плитк[а-яё]*|доск[а-яё]*|"
    r"брус[а-яё]*|погон[а-яё]*|секци[а-яё]*|модел[а-яё]*|"
    r"номер[а-яё]*|раз[а-яё]*|пробег[а-яё]*|"
    r"январ[а-яё]*|феврал[а-яё]*|март[а-яё]*|апрел[а-яё]*|"
    r"ма[йя][а-яё]*|июн[а-яё]*|июл[а-яё]*|август[а-яё]*|"
    r"сентябр[а-яё]*|октябр[а-яё]*|ноябр[а-яё]*|декабр[а-яё]*"
    r")"
)

# Окружение, где цена, скорее всего, не предложение покупателя.
# Сильные признаки: доставка, скидка, обмен.
_BAD_CONTEXT = re.compile(
    r"(?i)(?:"
    r"доставк[а-яё]*|отправк[а-яё]*|отправлени[а-яё]*|пересыл[а-яё]*|"
    r"сдэк|почт[а-яё]*|"
    r"скидк[а-яё]*|скин[а-яё]*|"
    r"обмен[а-яё]*|доплат[а-яё]*|бартер|махн[а-яё]*|"
    r"комисси[а-яё]*|"
    # Чужая (продавца/рынка) цена, а не предложение покупателя.
    r"у\s+вас\s+(?:цена|стоимость)|у\s+них\s+(?:цена|стоимость)|"
    r"цена\s+у\s+(?:вас|них)|"
    r"просят|просит|продают|продаёт|продает|стоят"
    r")"
)

# Сравнение с чужими/рыночными ценами.
_COMPARISON = re.compile(
    r"(?i)(?:"
    r"стоимост[а-яё]*|стоит|стоят|"
    r"цены|прайс|"
    r"в\s+магазине|на\s+рынке|на\s+авито|рыночн[а-яё]*|"
    r"нов(?:ый|ая|ые|ого|ой)|"
    r"наш[её]л|нашл[а-яё]*|видел[а-яё]*|смотрел[а-яё]*|"
    r"продают|продаётся|продается|"
    r"в\s+объявлении|указан[а-яё]*|написан[а-яё]*"
    r")"
)

# Негативная оценка цены рядом с числом.
_REJECTION = re.compile(
    r"(?i)(?:дорого|дороговато|дешево|дешевле|много|мало|"
    r"не\s+потяну|не\s+готов|не\s+устроит|перебор|"
    r"не\s+интересно|не\s+подходит|не\s+серьёзно|не\s+серьезно)"
)

# Сильное отрицание рядом с ценой: "за 4000 не готов купить".
_STRONG_REJECTION = re.compile(
    r"(?i)(?:не\s+готов[а-яё]*|не\s+буду|не\s+могу|не\s+потяну|"
    r"не\s+устроит|дорого|дороговато|перебор)"
)
_POSITIVE_AFTER_REJECTION = re.compile(
    r"(?i)(?:давай[а-яё]*|предлаг[а-яё]*|предлож[а-яё]*|"
    r"(?<!не\s)готов[а-яё]*\s+(?:дать|заплатить|купить)|"
    r"(?<!не\s)могу\s+(?:дать|заплатить)|согласен|согласна|"
    r"не\s+устроит\s*\?)"
)

# Дата/время рядом с числом.
_DATE_CONTEXT = re.compile(
    r"(?i)(?:\b\d{1,2}[./-]\d{1,2}\b|\b\d{1,2}:\d{2}\b|"
    r"\b\d{1,2}\s*(?:январ|феврал|март|апрел|ма[йя]|июн|июл|август|"
    r"сентябр|октябр|ноябр|декабр)[а-яё]*|"
    r"\b(?:понедельник|вторник|сред[аы]|четверг|пятниц[аы]|суббот[аы]|"
    r"воскресень[а-яё]*|выходн[а-яё]*)|"
    r"\b(?:с|по|до|после)\s+\d{1,2}[./-]\d{1,2}|"
    r"\b(?:с|по|до|после)\s+\d{1,2}\s*(?:[-–—]|по|до)\s*\d{1,2}|"
    r"\b\d{1,2}\s*[-–—]\s*\d{1,2}\b)"
)

# Слова, явно указывающие на календарную дату.
_DATE_HINT = re.compile(
    r"(?i)(?:числ[а-яё]*|дат[аы]|бронир[а-яё]*|заезд[а-яё]*|выезд[а-яё]*|"
    r"сутк[а-яё]*|праздник[а-яё]*|каникул[а-яё]*|"
    r"январ[а-яё]*|феврал[а-яё]*|март[а-яё]*|апрел[а-яё]*|ма[йя][а-яё]*|"
    r"июн[а-яё]*|июл[а-яё]*|август[а-яё]*|сентябр[а-яё]*|октябр[а-яё]*|"
    r"ноябр[а-яё]*|декабр[а-яё]*|"
    r"утр[а-яё]*|вечер[а-яё]*|ноч[а-яё]*|дн[её]м)"
)

# Единицы измерения/количество перед числом.
_UNIT_BEFORE = re.compile(
    r"(?i)(?:лет|года|год|мес(?:яц[а-яё]*)?|недел[а-яё]*|дн[а-яё]*|"
    r"час[а-яё]*|мин(?:ут[а-яё]*)?|сек(?:унд[а-яё]*)?|"
    r"раз[а-яё]*|человек|гост[а-яё]*|дет[а-яё]*|взросл[а-яё]*|"
    r"спал[а-яё]*|комнат[а-яё]*|этаж[а-яё]*|ряд[а-яё]*|"
    r"шт(?:ук[а-яё]*)?|кг|гр(?:амм[а-яё]*)?|тонн[а-яё]*|"
    r"см|мм|км|мл|литр[а-яё]*|процент[а-яё]*|%|класс[а-яё]*|курс[а-яё]*|"
    r"возраст[а-яё]*|стаж[а-яё]*|через|спустя|пробег[а-яё]*)\s*$"
)

# Арифметика/размеры: "50*70", "2.8*2+3.9*2".
_ARITHMETIC = re.compile(r"(?:\d\s*[*×х]\s*\d|\d\s*[+]\s*\d|\d\s*=\s*\d)")

# Вопрос не про цену: возраст, рост, размер, пробег и т.п.
_NON_PRICE_QUESTION = re.compile(
    r"(?i)(?:сколько\s+(?:лет|год[а-яё]*|месяц[а-яё]*|недел[а-яё]*|"
    r"дн[а-яё]*|час[а-яё]*|минут[а-яё]*|раз[а-яё]*|человек[а-яё]*|"
    r"дет[а-яё]*|взросл[а-яё]*|комнат[а-яё]*|этаж[а-яё]*|"
    r"кв[а-яё.]*|метр[а-яё]*|сот[а-яё]*|кг|грамм[а-яё]*|"
    r"литр[а-яё]*|процент[а-яё]*|вам|тебе|у\s+вас)|"
    r"какой\s+(?:рост|размер|вес|объ[её]м|пробег|возраст|стаж|"
    r"курс|класс|номер|цвет|год)|"
    r"какого\s+(?:рост|размера|года)|"
    r"какая\s+(?:площад[а-яё]*|квадратур[а-яё]*|высот[а-яё]*|"
    r"ширин[а-яё]*|длин[а-яё]*)|"
    r"\b(?:рост|размер|возраст|пробег)\b)"
)

# Время рядом с числом: "часов до 3-4", "после 17", "к 4.00 утра".
_TIME_CONTEXT = re.compile(
    r"(?i)(?:\b\d{1,2}\s*[.:]\s*\d{2}\b|[:.]\d{2}\b|"
    r"час[а-яё]*|утр[а-яё]*|вечер[а-яё]*|ноч[а-яё]*|дн[её]м|"
    r"полдень|полночь|минут[а-яё]*|"
    r"\b(?:после|до|к|около|в)\s+\d{1,2}\s*(?:час|ч\b))"
)

# Покупка/продажа в прошлом или чужая цена.
_PAST_OR_OTHER = re.compile(
    r"(?i)(?:покупал[а-яё]*|купил[а-яё]*|брал[а-яё]*|взял[а-яё]*|"
    r"продал[а-яё]*|продана|продано|стоил[а-яё]*|обошл[а-яё]*|вышл[а-яё]*|"
    r"раньше|назад|прошл[а-яё]*|"
    r"предложили|предлагают|сказали|"
    r"наш[её]л|нашл[а-яё]*|видел[а-яё]*|смотрел[а-яё]*|"
    r"в\s+магазине|на\s+рынке|на\s+авито|озон|"
    r"рыночн[а-яё]*|б/у|бу\s)"
)

# Слова, после которых число — это ответ-цена.
_AFTER_OFFER = re.compile(
    r"(?i)^[\s,.;:()?!\-]*(?:"
    r"отдадите|отдашь|отдаёте|отдаете|продадите|продашь|продаёте|продаете|"
    r"уступите|уступишь|рассмотрите|рассмотришь|обговор[а-яё]*|"
    r"договоримся|договориться|договоритесь|сможем|сможете|"
    r"устроит|возьмете|возьмёте|заберете|заберёте|"
    r"готовы|готов|возможно|можно|интересно|интересует|"
    r"норм|пойдёт|пойдет|подойдёт|подойдет|"
    r"заберу|возьму|куплю|оплачу|заплачу|дам|предложу|"
    r"всего|улож[а-яё]*"
    r")"
)

# "за 3000", "до 15000", "максимум 13".
_BEFORE_PRICE = re.compile(
    r"(?i)(?:за|до|по|от|максимум|бюджет|в\s+пределах|районе|порядка|"
    r"ближе\s+к|около|у\s+нас|у\s+меня|за\s+вс[её]|бюджет[а-яё]*|"
    r"рассчитыва[а-яё]*\s+на|располага[а-яё]*|есть|на\s+руках|предлага[а-яё]*|"
    r"предлож[а-яё]*|готов[а-яё]*|могу|можем|дам|оплачу|заплачу|"
    r"потратить|потрачу)[\s,.;:!?]*$"
)


def _sentence_around(text: str, start: int, end: int) -> tuple[str, str, str]:
    left = text[max(0, start - 60):start]
    right = text[end:min(len(text), end + 60)]
    # Обрезаем по границам предложений, чтобы не тянуть соседние мысли.
    for sep in (".", "!", "?", "\n"):
        if sep in left:
            left = left.rsplit(sep, 1)[-1]
        if sep in right:
            right = right.split(sep, 1)[0]
    return left, right, (left + " " + right).strip()


def score_candidate(
    message_text: str,
    candidate: Candidate,
    message_index: int,
    messages: Sequence[dict[str, Any]],
) -> Candidate:
    """Оценивает, похожа ли цена на предложение/бюджет покупателя."""
    start, end = candidate.start, candidate.end
    left, right, near = _sentence_around(message_text, start, end)
    msg = message_text.lower()
    near_low = near.lower()
    words = re.findall(r"[A-Za-zА-Яа-яЁё]+", message_text)
    short = len(words) <= 6
    # Сообщение почти целиком состоит из цены: "5000", "700 р?", "за 2 т".
    price_clean = re.sub(
        r"(?i)^(?:здравствуйте|здравствуй|приветствую|привет|"
        r"добрый\s+(?:день|вечер)|доброе\s+утро|доброго\s+дня|"
        r"даров[а]?|здорово|здрасьте|салам|ассаламу|аллайкум)[\s!,.]*",
        "",
        message_text.strip(),
    )
    price_only = bool(
        re.fullmatch(
            r"(?i)[\s\d\u00a0.,:₽$€\-–—]*(?:р|руб|рублей|тыс|тр|т|к|кв|млн|млн\.|мл|нал)?[\s)»\"']*[?!.]*",
            price_clean,
        )
    )
    score = 0.0
    reasons: list[str] = []

    # 1. Явные слова бюджета/предложения.
    if _OFFER_WORDS.search(msg):
        score += 2.0
        reasons.append("offer_word")

    # 2. "за X" и вопрос "X отдадите?"
    if re.search(r"(?i)(?:за|до|по|от)[\s,.;:!?]*$", left):
        score += 1.0
        reasons.append("preposition")
    if _AFTER_OFFER.search(right):
        score += 1.5
        reasons.append("offer_after")
    if _BEFORE_PRICE.search(left):
        score += 1.0
        reasons.append("budget_before")

    # 3. Короткий ответ с числом после вопроса продавца о цене.
    if short:
        score += 0.5
        reasons.append("short")
    if price_only:
        score += 1.0
        reasons.append("price_only")
    prev = messages[message_index - 1] if message_index > 0 else None
    if prev and prev.get("side") is not False and _PRICE_QUESTION.search(prev.get("text", "")):
        score += 1.5
        reasons.append("prev_asks_price")
    if prev and prev.get("side") is not False and re.search(r"\d", prev.get("text", "")):
        score += 0.5
        reasons.append("prev_has_number")
    if (
        prev
        and prev.get("side") is not False
        and _NON_PRICE_QUESTION.search(prev.get("text", ""))
    ):
        score -= 3.0
        reasons.append("non_price_question")

    # 4. Деньги/наличка/торг в сообщении.
    if re.search(r"(?i)(?:наличк|налом|наличн|торг|сойд[её]мся|договор)", msg):
        score += 0.5
        reasons.append("cash_bargain")

    # 5. Негативные признаки.
    unit = _UNIT_AFTER.match(right)
    if unit:
        score -= 3.0
        reasons.append("unit")
    if _UNIT_BEFORE.search(left):
        score -= 3.0
        reasons.append("unit_before")
    if _TIME_CONTEXT.search(price_clean.lower()) and (candidate.value or 0) <= 24:
        score -= 3.0
        reasons.append("time")
    if _DATE_CONTEXT.search(near_low):
        score -= 3.0
        reasons.append("date")
    # "2.5" — это чаще цена в миллионах, а не дата. Датой считаем только
    # однозначные даты (03.01, 28.12) или числа рядом с календарным контекстом.
    date_match = re.fullmatch(r"(\d{1,2})[./-](\d{1,2})", candidate.text)
    if date_match:
        day, month = int(date_match.group(1)), int(date_match.group(2))
        if month <= 12 and (
            candidate.text[0] == "0"
            or day > 12
            or _DATE_HINT.search(price_clean)
            or _DATE_CONTEXT.search(near_low)
        ):
            score -= 4.0
            reasons.append("date_like")
    if _ARITHMETIC.search(near):
        score -= 3.0
        reasons.append("arithmetic")
    if _BAD_CONTEXT.search(near_low):
        score -= 1.5
        reasons.append("bad_context")
    if _COMPARISON.search(near_low) and not short:
        score -= 1.5
        reasons.append("comparison")
    if (
        _PAST_OR_OTHER.search(near_low)
        and not short
        and not re.search(r"(?i)\bбы\b", near_low)
    ):
        score -= 2.5
        reasons.append("past_or_other")
    if _REJECTION.search(near_low):
        score -= 1.0
        reasons.append("rejection")
    if _STRONG_REJECTION.search(near_low) and not _POSITIVE_AFTER_REJECTION.search(near_low):
        score -= 3.0
        reasons.append("strong_rejection")

    # Подтверждение чужой цены: "43 тысячи, верно?" после сообщения продавца.
    if prev is not None and prev.get("side") is not False:
        prev_has_price = bool(re.search(r"\d", prev.get("text", "")))
        confirmation = bool(
            re.search(r"(?i)(?:верно|правильно|точно|так\s+и\s+есть|понял|поняла)", msg)
        )
        if prev_has_price and confirmation:
            score -= 2.0
            reasons.append("confirmation")

    # Цена, в которой нет ни валюты, ни разрядности, ни явного "за".
    has_money_suffix = bool(
        re.search(
            r"(?i)(?:₽|руб|рэ|\bр\b|\$|€|тыс|тыщ|тыч|тиш|тис|тр|т\.?р|"
            r"млн|мил|миллион|мильон|млрд|лям|ляр|сот|\d\s*[тк]\b)",
            candidate.text,
        )
    )
    if not has_money_suffix and not re.search(r"(?i)(?:за|до|по|от)\s*$", left):
        if not (price_only or short):
            score -= 0.75
            reasons.append("bare")

    value = candidate.value
    if value is not None and 1990 <= value <= 2030 and not has_money_suffix:
        score -= 2.0
        reasons.append("year_like")

    # 6. Если есть явное "за X" и рядом нет негатива, это сильный сигнал.
    if "preposition" in reasons and "unit" not in reasons and "bad_context" not in reasons:
        score += 0.5
        reasons.append("preposition_bonus")

    candidate = Candidate(
        text=candidate.text,
        start=start,
        end=end,
        message_index=message_index,
        value=candidate.value,
        score=score,
        reasons=tuple(reasons),
    )
    return candidate


# ---------------------------------------------------------------------------
# Предсказание
# ---------------------------------------------------------------------------


def parse_payload(payload: str | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(payload, str):
        return json.loads(payload)
    return list(payload)


def _pick_surface(variants: Iterable[Candidate]) -> Candidate:
    """Выбирает самую полную форму цены без завершающей точки."""
    variants = list(variants)
    # Сначала варианты без хвостовой точки, затем самые длинные.
    clean = [c for c in variants if not c.text.endswith(".")]
    pool = clean or variants
    return max(pool, key=lambda c: (len(c.text), c.end))


def predict_payload(
    payload: str | list[dict[str, Any]],
    vertical: str | None = None,
    threshold: float = 1.0,
) -> str:
    """Возвращает цену покупателя или NONE для одного диалога."""
    messages = parse_payload(payload)

    scored: list[Candidate] = []
    for idx, msg in enumerate(messages):
        if msg.get("side") is not False:
            continue
        text = msg.get("text") or ""
        if not text:
            continue
        variants = extract_candidates(text)
        if not variants:
            continue

        # Группируем варианты одной и той же цены по позиции начала.
        by_start: dict[int, list[Candidate]] = {}
        for cand in variants:
            by_start.setdefault(cand.start, []).append(cand)

        for start, group in by_start.items():
            surface = _pick_surface(group)
            surface = Candidate(
                text=surface.text,
                start=surface.start,
                end=surface.end,
                message_index=idx,
                value=candidate_value(surface.text),
            )
            scored.append(score_candidate(text, surface, idx, messages))

    if vertical in VERTICAL_THRESHOLDS:
        threshold = VERTICAL_THRESHOLDS[vertical]

    accepted = [c for c in scored if c.score >= threshold and c.value is not None]
    if not accepted:
        return NONE

    # По условию задачи берём максимальную подходящую цену.
    # При равных значениях выбираем самое раннее упоминание: разметка чаще
    # относится к первому предложению покупателя, а не к повторам.
    best = max(accepted, key=lambda c: (c.value, -c.message_index, -c.start))
    return best.text


def predict_row(row: dict[str, Any], threshold: float = 1.0) -> str:
    return predict_payload(
        row.get("payload", "[]"),
        vertical=row.get("vertical"),
        threshold=threshold,
    )


def iter_rows(path: str) -> Iterable[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def predict_csv(
    input_path: str,
    output_path: str,
    id_column: str = "chat_id",
) -> None:
    """Читает CSV с payload и пишет answer.csv (chat_id,target_price)."""
    rows = list(iter_rows(input_path))
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([id_column, "target_price"])
        for row in rows:
            writer.writerow([row[id_column], predict_row(row)])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rule-based extraction of buyer price")
    parser.add_argument("input", help="CSV с колонками chat_id, vertical, payload")
    parser.add_argument("-o", "--output", default="answer.csv", help="Куда писать answer.csv")
    args = parser.parse_args()
    predict_csv(args.input, args.output)
    print(f"written: {args.output}")
