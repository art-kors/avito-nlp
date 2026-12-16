# Эксперименты с BERT

Основное решение — [`main.ipynb`](main.ipynb), запуск и результаты сравнения `bert_text` с `bert_features` описаны в [README](README.md). Общий код находится в `utils/`.

Отдельный [эксперимент на Services](experiments/frozen_services.ipynb) обучает только головы цены и `NONE`, оставляя энкодер замороженным. Для запуска локально выполните `uv sync`, `./download_dataset.sh` и `uv run jupyter lab experiments/frozen_services.ipynb`. Нужен доступ к Hugging Face. Отчёт сохраняется в `artifacts/frozen_services/`; этот ноутбук не создаёт `answer.csv`.
