# BoostingRoutingPolicy: обученный роутер SLM/LLM

Третья политика маршрутизации рядом с `WeightedRuleBasedRoutingPolicy` и `SLMRoutingPolicy`. Один обученный CatBoost для всех трёх задач (reranking, context compression, question answering). Код существующих политик и роутера не меняется.

## Как работает

```
запрос (query + documents)
   ├── X1: статические признаки текста (длины, пересечение слов, BM25; токены o200k_base)
   ├── X2: локальный энкодер BAAI/bge-small-en-v1.5 (косинусы query–документ и документ–документ)
   └── task: имя задачи
        ↓
CatBoost → ожидаемый прирост качества LLM над SLM на 1 доллар доп. стоимости
        ↓
score ≥ τ  →  LLM,   иначе  →  SLM
```

- Таргет при обучении: прирост сохранённой метрики (reranking: exact_match; compression и QA: rouge_l), делённый на среднее качество LLM по задаче.
- На инференсе прогноз делится на среднюю доп. стоимость LLM по задаче.
- Порог τ выбирается под цель (см. ниже).
- Время решения: около 22 мс на GPU, около 165 мс на CPU. Внешних вызовов API нет.

## Использование

```python
from core.router import LMRouter, RAGFeatureExtractor
from core.router.boosting import BoostingRoutingPolicy

policy = BoostingRoutingPolicy.from_dir("generated/routing", goal="quality_95")

router = LMRouter(
    mode="dynamic",
    routing_policies={name: policy for name in ("reranking", "context_compression", "question_answering")},
    feature_extractor=RAGFeatureExtractor.from_model_names(nlp="en_core_web_lg", tokenizer="o200k_base"),
)
```

Цели (`goal`), пороги лежат в `generated/routing/boosting_router.json`:

| goal | смысл |
|---|---|
| `quality_90`, `quality_95`, `quality_99` | самый дешёвый порог, при котором сохраняется 90 / 95 / 99% качества «всегда LLM» |
| `match_rules_cost` | та же стоимость, что у `WeightedRuleBasedRoutingPolicy` |
| `match_slm_router_cost` | та же стоимость, что у `SLMRoutingPolicy` (вместе с её собственным вызовом) |

Можно передать порог напрямую: `BoostingRoutingPolicy.from_dir(..., threshold=50.0)`.

## Обучение и проверка

```bash
python scripts/train_boosting_router.py              # обучить на всех данных, выбрать пороги, сохранить модель
python scripts/train_boosting_router.py --evaluate   # плюс отложенная оценка против существующих политик
```

Протокол `--evaluate`:
- 3 сида × групповой стратифицированный 5-fold;
- группы: почти-дубликаты вопросов (TF-IDF cos ≥ 0.8) и вопросы с общим документом;
- порог τ выбирается только на внутреннем групповом 4-fold;
- тестовый фолд оценивается один раз;
- P = доля групповых бутстрэп-выборок (B = 4000), где наш роутер лучше.

## Результаты (691 вопрос, отложенная оценка, среднее по 3 сидам)

Качество = сохранённые метрики, в % от «всегда LLM». Стоимость = $ на 1000 запросов.

| Политика | Качество | $ / 1000 | P(наш лучше) |
|---|---|---|---|
| всегда SLM | 57.6% | 0.36 | |
| всегда LLM | 100% | 4.96 | |
| WeightedRuleBasedRoutingPolicy | 75.5% | 1.21 | |
| **Boosting, та же стоимость, что у правил** | **84.1%** | 1.20 | 1.00 |
| SLMRoutingPolicy | 97.1% | 4.67 | |
| **Boosting, та же стоимость, что у SLM-роутера** | **100.3%** | 4.62 | 1.00 |
| **Boosting, 95% качества** | **95.3%** | **3.13** | |

## Данные: `generated/routing/oracle_routing.parquet`

Одна строка на вопрос:
- синтетика: 534 вопроса = 300 исходных + 234 новых, сделанных генератором из `data_generation.ipynb` с теми же настройками;
- RAGBench TechQA: 157 вопросов.

Обе модели запущены на каждом вопросе через `RAGPipelineRunner`:

| Данные | SLM | LLM | Судья |
|---|---|---|---|
| Синтетика | ministral-8b | qwen3.5-122b | gpt-5-mini |
| RAGBench | ministral-8b | qwen3.5-35b | qwen3.5-122b |

В RAGBench каждый вопрос хранится дважды, с одинаковыми документами и двумя эталонными ответами. Такие пары объединены, метрика усреднена по двум эталонам.

| Колонка | Что это |
|---|---|
| `source`, `task`, `domain`, `difficulty`, `query`, `golden_answer`, `documents` | вопрос и контекст |
| `group` | группа для разбиений (почти-дубликаты и общие документы) |
| `metric_name`, `metric_slm`, `metric_llm` | сохранённая метрика задачи для ответа SLM и LLM |
| `jscore_slm`, `jscore_llm` | оценка судьи (1–5) |
| `cost_slm`, `cost_llm` | стоимость одного запроса, $ |
| `rules_route_llm` | решение `WeightedRuleBasedRoutingPolicy` на этом вопросе |
| `slm_router_confidence`, `slm_router_cost` | оценка и стоимость вызова `SLMRoutingPolicy` (ministral-3b, порог 4) |
| `n_docs` … `bm25_gap12` | признаки X1 |
| `cosL_*`, `docdocL_cos_mean` | признаки X2 |

## Ограничение

Роутер обучен на этих данных. Если обучать только на синтетике и проверять на RAGBench (и наоборот), выигрыш не переносится. Для новых типов данных роутер нужно переобучить: `scripts/train_boosting_router.py` на новом `oracle_routing.parquet`.
