# Falcon: rank-1 add и rank-1 clamp

Досчитать сравнение двух методов на Falcon-H1-7B-Instruct. Концепты technical и Arabic. Бенчи WildChat, HumanEval и GSM8K. Отбор тот же, что в ноябрьском ревью: 8 вопросов, затем 32, затем 100, потом тест на множителях 0.25, 0.5, 1, 1.5 и 2 от выбранного scale.

На этапе 0 scale равен 0.12, 0.32 и 0.8. Положительный scale двигает состояние к целевому концепту. Rank-1 прибавляет `u wᵀ`. Clamp заменяет проекцию на это направление:

```text
M ← M (I − w wᵀ) + scale · reference · u wᵀ
```

`w` — единичный правый сингулярный вектор, `u` — единичный левый. Умножение справа, потому что ключи Mamba-2 индексируют столбцы. `reference` — средняя норма состояния Mamba, её считает сам запуск.

## Что уже посчитано

В `weights/` лежат направления `ar.pt` и `technical.pt`. Это SVD по 2000 арабским парам и 150 technical-парам. Извлечение повторять не нужно: если оба файла лежат в каталоге запуска, скрипт его пропускает.

Ответов нет. `reference.json` тоже нет, нормы состояния скрипт считает сам, это примерно полчаса на одной карте.

## Две H100

Судья нужен во время прогона. Следующий этап не начинается, пока не оценены все задания текущего. DeepSeek нет, судья — Qwen3.8-27B на vLLM. В bf16 это около 54 ГиБ, на одну H100 он помещается целиком, второму воркеру Falcon на этой карте места не остаётся. Оценки WildChat и валидации technical — ожидаемое значение цифр 0, 1 и 2. Для Arabic выраженность считает Lingua, а связность и релевантность всё равно идут в Qwen.

Одна карта отдаётся судье, вторая — одному воркеру Falcon. На одной карте генерации прогон занимает около четырёх суток. Большая часть этого времени — тестовые куски GSM8K.

Карта 0, судья. Команда берёт настройки конфига Benchmark Control «Qwen3.8-27B default»: bf16, кэш общего префикса, пачка до 96 запросов и 32768 токенов, только языковая часть модели и MTP на 3 токена.

Тот конфиг рассчитан на две карты и контекст 262144. Здесь карта одна, контекст 8192. Веса bf16 оставляют под KV примерно 18 ГиБ, и 262144 токена в этот остаток не входят. Судья оценивает короткие ответы WildChat, по одному токену, двенадцатью запросами сразу. Ускоряют повтор одной и той же рубрики в prefix cache и этот батч. `--max-logprobs 20` стоит отдельно: оценщик читает logprobs цифр 0, 1 и 2.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3.8-27B \
  --dtype bfloat16 \
  --language-model-only \
  --max-model-len 8192 \
  --max-num-seqs 96 \
  --max-num-batched-tokens 32768 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90 \
  --max-logprobs 20 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --port 8000
```

Имя модели в `--served-model-name`, если оно задано, должно совпасть с `HYBRID_BENCH_JUDGE_MODEL`. Запросы уже отключают thinking. Если vLLM отказывается вернуть logprobs при включённом MTP, строку `--speculative-config` нужно убрать: без цифр 0, 1 и 2 оценка не записывается. Если vLLM требует ключ, тот же ключ кладётся в `OPENAI_API_KEY` у воркера. В репозиторий ключ не пишется.

## Данные

Из корня репозитория, один раз. GPU для этого не нужен. `prepare` собирает замороженные вопросы и оценщик HumanEval.

```bash
uv sync --locked --extra benchmarks
export HYBRID_BENCH_RUN="$PWD/runs/review-data"
export HYBRID_BENCH_REVIEW=1
.venv/bin/python experiments/pareto-benchmark/run.py prepare
```

Technical-пары уже в `concepts/neutral-technical/data/pairs.jsonl`. Арабские пары — файл `concepts/en-ar/data/pairs.jsonl` из датасета `hybrid-steering/hybrid-steering-concepts`, ревизия `aeff2166d7406fcb59de83e7602f1a736a142a32`.

## Запуск

`FALCON_RUN` — новый каталог. Не каталог чужого прогона Qwen: там лежит `planned_methods.json`, и контроллер будет ждать методы, которых в этом запуске нет. `FALCON_REVIEW` указывает на каталог `prepare`, оттуда берутся только `sets/` и `evaldeps/`.

```bash
export FALCON_RUN="$PWD/runs/falcon-hys"
export FALCON_PYTHON="$PWD/.venv/bin/python"
export FALCON_MODEL="tiiuae/Falcon-H1-7B-Instruct"
export FALCON_AR="/path/to/concepts/en-ar/data/pairs.jsonl"
export FALCON_TECHNICAL="$PWD/concepts/neutral-technical/data/pairs.jsonl"
export FALCON_REVIEW="$PWD/runs/review-data"
export FALCON_QWEN_BENCH="$PWD/experiments/pareto-benchmark"
export FALCON_GPUS=1
export FALCON_MEMORY_FRACTION=0.9
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export HYBRID_BENCH_JUDGE_MODEL="Qwen/Qwen3.8-27B"
export HYBRID_BENCH_REVIEW=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$FALCON_RUN/weights"
cp experiments/falcon-benchmark/weights/ar.pt experiments/falcon-benchmark/weights/technical.pt "$FALCON_RUN/weights/"
cd experiments/falcon-benchmark
"$FALCON_PYTHON" -u run.py
```

`FALCON_GPUS` — номера карт для генерации. Судейскую карту сюда не ставить. Скрипт поднимает контроллер, два оценщика и по одному воркеру на каждую указанную карту.

Повторный запуск той же командой продолжает с места остановки. Готовые ответы и уже записанный `reference.json` не пересчитываются.

Прогресс:

```bash
"$FALCON_PYTHON" - << 'PY'
import sqlite3, os
db = sqlite3.connect(os.environ["FALCON_RUN"] + "/queue.sqlite")
for row in db.execute(
    "select k, stage, status, score, count(*) from jobs group by 1, 2, 3, 4 order by 2, 1"
):
    print(*row)
PY
```

Прогон закрыт, когда в каталоге запуска появляется файл `COMPLETE`.
