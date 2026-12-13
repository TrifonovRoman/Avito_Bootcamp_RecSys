# Скрипты проекта

## Финальный воспроизводимый пайплайн (итоговая посылка №4 — `NDCG@10 = 0.19031`)

- `run_final_pipeline.py` — единая точка входа (`--mode train | infer | all [--dry-run]`), последовательно запускающая все этапы в раздельных процессах.
- `r4_prep_sources.py` — строго хронологические кандидаты Two-Tower и Session-based для `train_m13` и `train_m12`.
- `r4_build_pool.py` — сборка расширенного пула (~338 кандидатов/запрос, 130 единых признаков без утечек) для `train_m13..m10`, `val_m9`, `dev1`, `dev2`.
- `r4_train_gbdt.py` — обучение `LightGBM ExtraTrees Funnel`, `View-Graded Multi-Task ExtraTrees` и `LambdaRank`.
- `r4_train_funnels_multi.py` — обучение `XGBoost Hist Funnel` и `CatBoost Oblivious Funnel`.
- `r4_train_setrank.py` — обучение `Expanded Cross-Candidate SetRank Transformer` (PyTorch).
- `r4_compare.py` — сравнение всех моделей и ансамблей на `val_m9`, `dev1`, `dev2` с парными bootstrap-интервалами.
- `r4_official_sources.py` — генерация Two-Tower и Session-based кандидатов для `official (T = 0)`.
- `r4_official_pool.py` — сборка 130-признакового расширенного пула для всех 31 038 запросов `official`.
- `r4_official_submit.py` — скоринг 3-семейной воронки (`r4_funnel_trio_log`) с реплей-проверкой на `dev2` и валидацией CSV (посылка №3: `0.18869`).
- `r4_score_mt_official.py` — скоринг `r4_multitask_et` на `official` (отдельный процесс LightGBM).
- `r4_score_sr_and_submit.py` — скоринг `r4_setrank` (отдельный процесс PyTorch), бленд `grand_70_30` и валидация итогового CSV `submissions/04_r4_grand_70_30/answer.csv` (посылка №4: `0.19031`).

## Базовая инфраструктура и исследовательские раунды

- `prepare.py`, `prepare_official.py` — построение временных снимков и активного каталога.
- `experiment.py` — запуск бейзлайнов/внешних моделей и строгая оценка.
- `build_ltr_slice.py`, `enrich_ltr_v2.py`, `run_retrieval.py`, `run_gbdt_ranker.py`, `submit_setrank.py`, `submit_blend.py` — базовый Stage-1/LTR-пайплайн и посылки №1–2 (`0.18465`, `0.18635`).
- `growth_*.py`, `r2_*.py`, `r3_*.py`, `r5_*.py` — исследовательские эксперименты раундов 1–3 и проверка свежего 7-дневного переобучения (подробно описаны в `research/`).
