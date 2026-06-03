# Обученные Веса

## Расположение

```text
weights/phase_curve_bag16_original/
```

## Формат Имен

```text
<family>_seed<seed>.weights.h5
```

## Состав

| Семейство | seed=42 | seed=43 |
| --- | --- | --- |
| `apamea` | `apamea_seed42.weights.h5` | `apamea_seed43.weights.h5` |
| `honeycomb` | `honeycomb_seed42.weights.h5` | `honeycomb_seed43.weights.h5` |
| `square` | `square_seed42.weights.h5` | `square_seed43.weights.h5` |
| `triangular` | `triangular_seed42.weights.h5` | `triangular_seed43.weights.h5` |
| `bcc` | `bcc_seed42.weights.h5` | `bcc_seed43.weights.h5` |
| `fcc` | `fcc_seed42.weights.h5` | `fcc_seed43.weights.h5` |
| `simple_cubic` | `simple_cubic_seed42.weights.h5` | `simple_cubic_seed43.weights.h5` |

## Температурные Сетки

Веса соответствуют температурным сеткам, приведённым в `DATASET.md`.

## Проверка Весов

```bash
python evaluate_gnn.py \
  --data_root <dataset_root> \
  --weights <path_to_weights_h5> \
  --output_dir <eval_output_dir> \
  --holdout_family <family_to_check> \
  --bag_size <configurations_per_input> \
  --eval_draws <draws_per_temperature>
```
