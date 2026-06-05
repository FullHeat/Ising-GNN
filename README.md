# Графовая нейронная сеть для фазовых кривых модели Изинга

## Состав

| Путь | Назначение |
| --- | --- |
| `generate_2d_dataset.py` | Генерация данных для квадратной, треугольной, гексагональной решёток и решётки Апамея. |
| `generate_3d_dataset.py` | Генерация данных для простой кубической, ОЦК и ГЦК решёток. |
| `train_gnn.py` | Обучение графовой нейронной сети в LOFO-схеме. |
| `evaluate_gnn.py` | Проверка сохранённых весов графовой нейронной сети. |
| `scaling/` | Скрипты для термодинамического и нейросетевого конечноразмерного скейлинга. |
| `ising_gnn/` | Библиотечные модули: решётки, Монте-Карло, загрузка данных, модель, температурные сетки. |
| `weights/phase_curve_bag16_original/` | Обученные веса нейронной сети. |
| `DATASET.md` | Формат данных и температурные сетки. |
| `SCALING.md` | Формулы, подход и команды для анализа конечноразмерного скейлинга. |
| `WEIGHTS.md` | Состав папки с весами. |
| `requirements.txt` | Зависимости для CPU-окружения. |
| `requirements-gpu.txt` | Зависимости для GPU-окружения. |

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Для GPU-окружения:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gpu.txt
```

## Расположение данных

```text
<dataset_root>/
  2d/
    *.npz
    *.json
  3d/
    *.npz
    *.json
```

## Генерация 2D-данных

```bash
python generate_2d_dataset.py \
  --family <family> \
  --sizes <size_list> \
  --grid_profile <temperature_profile> \
  --n_samples <samples_per_temperature> \
  --n_chains <number_of_chains> \
  --samples_per_chain <samples_per_chain> \
  --warmup_once <thermalization_steps> \
  --thin_low <decorrelation_steps_far_from_tc> \
  --thin_high <decorrelation_steps_near_tc> \
  --tc_guess <expected_tc> \
  --tc_window <critical_window_width> \
  --n_jobs <workers> \
  --seed <seed> \
  --out_dir <dataset_root>/2d \
  --out_tag <run_tag>
```

## Генерация 3D-данных

```bash
python generate_3d_dataset.py \
  --lattice <lattice> \
  --sizes <size_list> \
  --grid_profile <temperature_profile> \
  --n_samples <samples_per_temperature> \
  --n_chains <number_of_chains> \
  --samples_per_chain <samples_per_chain> \
  --warmup_once <thermalization_steps> \
  --thin_low <decorrelation_steps_far_from_tc> \
  --thin_high <decorrelation_steps_near_tc> \
  --tc_guess <expected_tc> \
  --tc_window <critical_window_width> \
  --n_jobs <workers> \
  --seed <seed> \
  --out_dir <dataset_root>/3d \
  --out_tag <run_tag>
```

## Аргументы Генераторов

| Аргумент | Назначение |
| --- | --- |
| `--family` | Тип 2D-решётки: `square`, `triangular`, `honeycomb`, `apamea`. |
| `--lattice` | Тип 3D-решётки: `simple_cubic`, `bcc`, `fcc`. |
| `--sizes` | Список размеров через запятую. |
| `--grid_profile` | Имя температурного профиля из `ising_gnn/temperature_grid.py`. |
| `--T_min`, `--T_max`, `--T_step` | Явное задание равномерной температурной сетки. |
| `--n_T` | Число точек равномерной температурной сетки. |
| `--n_samples` | Число сохраняемых конфигураций на одну температуру. |
| `--n_chains` | Число независимых цепочек Монте-Карло. |
| `--samples_per_chain` | Число сохраняемых конфигураций из одной цепочки. |
| `--warmup_once` | Число шагов термализации перед сохранением конфигураций. |
| `--thin_low` | Интервал декорреляции вне критической области. |
| `--thin_high` | Интервал декорреляции в критической области. |
| `--tc_guess` | Оценка критической температуры для выбора режима декорреляции. |
| `--tc_window` | Полуширина температурного окна около `--tc_guess`. |
| `--n_jobs` | Число параллельных процессов. |
| `--seed` | Начальное значение генератора случайных чисел. |
| `--out_dir` | Каталог для сохранения файлов. |
| `--out_tag` | Суффикс имени выходных файлов. |

Список температурных профилей:

```bash
python - <<'PY'
from ising_gnn.temperature_grid import available_profiles
print("\n".join(available_profiles()))
PY
```

## Обучение

```bash
python train_gnn.py \
  --data_root <dataset_root> \
  --output_dir <run_output_dir> \
  --holdout_family <excluded_family> \
  --target_mode <chi|cv|guess> \
  --seed <seed> \
  --bag_size <configurations_per_input> \
  --batch_size <batch_size> \
  --epochs <epochs> \
  --steps_per_epoch <train_steps> \
  --validation_steps <validation_steps> \
  --learning_rate <learning_rate>
```

## Аргументы Обучения

| Аргумент | Назначение |
| --- | --- |
| `--data_root` | Корневой каталог датасета. |
| `--output_dir` | Каталог для результатов обучения. |
| `--holdout_family` | Семейство решёток, исключаемое из обучения. |
| `--target_mode` | Способ задания референсной температуры: `chi`, `cv`, `guess`. |
| `--seed` | Начальное значение генератора случайных чисел. |
| `--bag_size` | Число конфигураций на входной объект при фиксированной температуре. |
| `--batch_size` | Размер батча. |
| `--epochs` | Число эпох обучения. |
| `--steps_per_epoch` | Число шагов на эпоху. |
| `--validation_steps` | Число шагов валидации. |
| `--learning_rate` | Скорость обучения Adam. |

## Проверка

```bash
python evaluate_gnn.py \
  --data_root <dataset_root> \
  --weights <path_to_weights_h5> \
  --output_dir <eval_output_dir> \
  --holdout_family <family_to_check> \
  --target_mode <chi|cv|guess> \
  --bag_size <configurations_per_input> \
  --eval_draws <draws_per_temperature>
```

## Аргументы Проверки

| Аргумент | Назначение |
| --- | --- |
| `--data_root` | Корневой каталог датасета. |
| `--weights` | Файл весов `.weights.h5`. |
| `--output_dir` | Каталог для результатов проверки. |
| `--holdout_family` | Проверяемое семейство решёток. |
| `--target_mode` | Способ задания референсной температуры: `chi`, `cv`, `guess`. |
| `--bag_size` | Число конфигураций на входной объект при фиксированной температуре. |
| `--eval_draws` | Число независимых прогонов усреднения для каждой температуры. |

## Конечноразмерный Скейлинг

Термодинамический скейлинг по датасетам, созданным генераторами:

```bash
python scaling/thermal_scaling.py \
  --data_root <dataset_root> \
  --output_dir scaling_runs/thermal \
  --target_mode chi \
  --nu <fixed_nu>
```

Нейросетевой скейлинг по таблице `curve_rows.csv`, созданной `evaluate_gnn.py`:

```bash
python scaling/neural_scaling.py \
  --curve_rows <eval_run_dir>/curve_rows.csv \
  --output_dir scaling_runs/neural \
  --level 0.5 \
  --width_levels 0.75 0.25 \
  --nu <fixed_nu>
```

Формулы, выходные файлы и ограничения интерпретации описаны в `SCALING.md`.

## Температурные Сетки используемые при обучении сохранённых весов нейронной сети

Температура указана в единицах `T/J`.

| Решётка | Полный диапазон | Грубая сетка | Сгущённая область | Критическая область |
| --- | ---: | ---: | ---: | ---: |
| Квадратная | 1.00–5.02 | 1.00–5.02, (`\Delta T=0.06`) | 2.00–2.53, (`\Delta T=0.01`) | 2.25–2.29, (`\Delta T=0.0025`) |
| Треугольная | 1.00–5.02 | 1.00–5.02, (`\Delta T=0.06`) | 3.32–3.96, (`\Delta T=0.01`) | 3.62–3.66, (`\Delta T=0.0025`) |
| Гексагональная | 1.00–2.20 | 1.00–2.20, (`\Delta T=0.06`) | 1.13–1.91, (`\Delta T=0.005`) | 1.50–1.54, (`\Delta T=0.0025`) |
| Апамея | 0.25–3.49 | 0.25–3.49, (`\Delta T=0.06`) | 0.765–1.165, (`\Delta T=0.005`) | 0.9475–0.9875, (`\Delta T=0.0025`) |
| ОЦК | 5.20–7.40 | 5.20–7.40, (`\Delta T=0.055`) | 5.99–6.72, (`\Delta T=0.01`) | 6.335–6.375, (`\Delta T=0.0025`) |
| ГЦК | 8.20–10.80 | 8.20–10.80, (`\Delta T=0.065`) | 8.45–9.63, (`\Delta T=0.01`) | 9.0225–9.0625, (`\Delta T=0.0025`) |
| Простая кубическая | 3.50–5.40 | 3.50–5.40, (`\Delta T=0.05`) | 4.315–4.705, (`\Delta T=0.005`) | 4.49–4.53, (`\Delta T=0.0025`) |
