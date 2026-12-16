# BERT-эксперименты

Точка входа — `experiments_bert.ipynb`. Код модели и обработки данных:
`experiments/bert_pipeline.py`. Исходный rule-based пайплайн не изменяется.

## Запуск

```bash
uv sync --python 3.12
uv run python -m unittest discover -s tests -v
uv run jupyter lab experiments_bert.ipynb
```

Выберите kernel из окружения `.venv`. Если Jupyter использует другой Python,
проверьте `sys.executable` в ноутбуке.

В ноутбуке сначала выполните аудит, разбиение, покрытие кандидатов и baseline.
Затем:

1. `RUN_TOKENIZER_CHECK = True` — проверить токенизацию RuBERT.
2. `RUN_OVERFIT = True` — попробовать запомнить 8 реальных диалогов. Это
   отладочная проверка, не метрика качества.
3. `RUN_TRAINING = True` — обучить BERT и BERT + признаки на одинаковом split.
4. Сравнить internal dev, разобрать ошибки.
5. `RUN_CONTROL_VAL = True` — проверить выбранную по dev модель на val.
6. `RUN_TEST_EXPORT = True` — получить отдельный `answer_bert.csv`.

После изменения флагов повторно выполните ячейки начиная с конфигурации.
Run-directory с существующим `best.pt` не перезаписывается: для повторного
обучения укажите новый `output_dir`.

## Окружение

Зависимости фиксируются `uv.lock`. В `pyproject.toml` выбран CPU PyTorch.
Для GPU замените URL explicit index `pytorch-cpu` на подходящий CUDA index
PyTorch, затем `uv lock` и `uv sync`. Убедитесь, что CUDA доступна из torch.
Полное обучение base-BERT на CPU может быть очень долгим.

Первая загрузка `DeepPavlov/rubert-base-cased` требует доступа к Hugging Face.
После обучения сохранены tokenizer, конфигурация encoder, веса, scaler,
параметры run, версии библиотек и manifest данных. `load_run()` использует
локальные артефакты и не требует повторной загрузки исходного checkpoint.

## Что именно проверяют тесты

Точные границы, варианты с точками, роли, повторные правильные позиции,
группировку дубликатов, метрику, CSV, crop вокруг суммы и обучение/save/load.
Нейронные тесты используют **маленький случайный BERT**, созданный локально:
они проверяют код без сети и не являются экспериментом с качеством RuBERT.

Все отчёты и веса — в `artifacts/` (не в git). Измеренный выигрыш BERT можно
обсуждать только после полноценного обучения и контрольной оценки.
