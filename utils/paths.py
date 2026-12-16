from pathlib import Path

DATASET_OWNER = 'thisisn0mad'
DATASET_SLUG = 'avito-nlp-bert'


def run_paths(project: Path, kaggle: Path = Path('/kaggle')) -> tuple[Path, Path]:
    """Find the CSVs and the writable output directory."""
    input_root = kaggle / 'input'
    if input_root.is_dir():
        mounts = (input_root / 'datasets' / DATASET_OWNER / DATASET_SLUG,
                  input_root / DATASET_SLUG)
        candidates = [p for mount in mounts for p in (mount, mount / DATASET_SLUG, mount / 'dataset')]
        work = kaggle / 'working'
        hint = f'Подключите {DATASET_OWNER}/{DATASET_SLUG} через Add Input'
    else:
        candidates = [project / 'dataset']
        work = project
        hint = 'Запустите ./download_dataset.sh из корня проекта'

    for data in candidates:
        if all((data / name).is_file() for name in ('train.csv', 'val.csv', 'test.csv')):
            return data, work
    raise FileNotFoundError(f'{hint}: не найдены train.csv, val.csv и test.csv')
