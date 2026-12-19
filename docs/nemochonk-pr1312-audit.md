# NemoChonk Nano — сравнение feat/nemochonk и PR #1312

19 декабря 2026 г. • общая база `dc47951c` • локальная ветка `40ef387c` • [PR incoai/splash#1312](https://github.com/incoai/splash/pull/1312) на [41b9563a](https://github.com/incoai/splash/tree/41b9563a5c89cd96fe94bd7ed802f7b179dc386c). Выводы относятся к этим срезам.

**Рекомендация.** Сохранить локальный путь как воспроизводимый эталон вычислений Nano с MXFP8 и как стенд M5. Для будущего сервера взять за основу архитектуру PR после исправления выборки и проверки численной совместимости. Прямое объединение двух реализаций создаст два владельца состояния. Менять текущий target на PR по опубликованной скорости преждевременно. В этом аудите исходники движков не менялись.

## Результаты, влияющие на решение

### 1. Одинаковый чекпойнт задаёт разные вычисления

В исходном params.json указаны fp8_e4m3 для весов и активаций, блок 1 × 32, UE8M0 и динамические активации. Чекпойнт хранит матрицы в BF16 с отдельными qscale_weight. [Наш загрузчик](../runtime/model/NemoChonk.mm#L252) проверяет степень двойки, восстанавливает E4M3 и для resident хранит коды и шкалы. В [PR, режим original](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/NemoChonk.mm#L253-L310) trunkMatrix читает BF16. [Склеенные проекции внимания](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/NemoChonk.mm#L464-L481) также остаются BF16. Ветка PR не использует qscale_weight для этих весов. FP8 кеша и округление запросов индексатора решают отдельную задачу.

Проверил на CPU все 104 тензора target со шкалами, без MTP. SHA-256 первого шарда и конфигурации совпали с [манифестом](../dev/m5-prefill/resident/direct/checkpoint.sha256). Для каждого значения проверены диапазон и кратность шагу E4M3 при его собственной шкале, включая субнормальные значения. Никаких новых весов не создавалось. [Код](../dev/m5-prefill/decode/pr1312/weights.py) и [результат по тензорам](../dev/m5-prefill/decode/pr1312/weights.csv).

| Проекции | Матриц | Значений BF16 | Вне сетки E4M3 |
|---|---:|---:|---:|
| Плотные FFN | 8 | 301 989 888 | 284 103 468 |
| Общие FFN экспертов | 56 | 704 643 072 | 662 863 770 |
| Q, K, V, O | 32 | 213 909 504 | 201 284 497 |
| Q индексатора | 8 | 12 582 912 | 11 994 481 |
| Итого | 104 | 1 233 125 376 | 1 160 246 216 |

**94,09%** требуют округления, за пределами диапазона нет ни одного. Это доля изменяемых значений, не относительная ошибка и не оценка качества. Объём этих весов без выравнивания составляет 2 466 250 752 байта в BF16 и 1 271 660 544 с MXFP8. Разница 1 194 590 208 байт на однократное чтение. Физический трафик не измерялся. Наш [предыдущий анализ](../dev/m5-prefill/resident/direct/README.md) показывает чувствительность маршрутов к округлению. Доказательств превосходства одной версии по качеству здесь нет.

### 2. В PR штраф за повтор пропускает промпт

[Контракт SamplingParameters](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/Model.hpp#L83-L97) включает промпт и ответ в repetitionPenalty, только ответ в presence/frequency. [Sequence](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/ResidentDecoder.cpp#L81-L105) начинает с пустыми counts. [accept и adjustedScore](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/ResidentDecoder.cpp#L174-L207) считают только выданные ID. При resume промпт добавляется в lookup, счётчик штрафов не заполняется.

Воспроизведено на CPU с настоящим Sequence из PR. Промпт [1, 1000], logits[1000] = 4, logits[1001] = 3, остальные −100. При greedy и repetitionPenalty = 2 ожидается 1001, поскольку 4 / 2 < 3. Получен **1000**. Для исправления нужно отдельно учитывать принадлежность промпту и частоты ответа. Проверить первый шаг, повторы после выдачи и восстановление prefix. Дополнительно при таких параметрах predicts() возвращает true, хотя [описание PR](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/docs/models.md#L159-L166) относит штрафы к прямому декодированию. Это расхождение маршрута само по себе не доказывает ошибку верификации.

### 3. Нулевой min_p в PR всё равно отсекает хвост

[CPU](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/ResidentDecoder.cpp#L209-L232) и [параметры GPU](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/ResidentDecoder.cpp#L819-L826) устанавливают нижний порог 1e−8. При T=1, top_k=0, top_p=1, min_p=0, отключённом EOS и одном текстовом логите 0 против остальных −19 CPU оставляет одну запись. У 261 143 отброшенных ID совокупная вероятность **0,1461%**. Это синтетический контрпример к контракту «0 drops none». Реальная частота эффекта неизвестна. Он затрагивает целевое распределение до проверки спекулятивных токенов. Проверить исправление нужно и при переполнении GPU-буфера кандидатов. У локального greedy CLI этих опций нет.

## Сопоставление движков

| Область | feat/nemochonk | PR #1312 |
|---|---|---|
| Точка входа | [generate-native](../runtime/main.mm#L525), одна последовательность, текст, greedy, полные FP32-трассы | [serveResident](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/main.mm#L314-L399), NativeRuntime, ResidentDecoder, до восьми запросов, streaming, sampling, маски |
| Загрузка | Локальные safetensors, по запросу либо весь target, 28 слоёв экспертов | Safetensors с обязательным predictor и GGUF с опциональным predictor, исходный BF16 или Q8_0, ARC для экспертов с SSD, 28 + 1 слоёв с predictor |
| Чат | Один user, опциональный system, CLI по умолчанию low. Сам метод кодека по умолчанию high | Tekken v15, история, tools, structured output, reasoning и бюджет, Pixtral. По умолчанию прямой ответ. В сравнении нужны одинаковые сырые ID |
| Prefill | [Fast](../runtime/model/NemoChonk.mm#L846-L979) с TensorOps, MPP, WY, окно до 2048, 512 на 1M | [HybridText](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/ops/HybridText.cpp#L29-L115) переиспользует память, блоки 4096/8192 resident/streamed, отдельная плоскость оценок до 64 строк |
| Эксперты | [W1/W2](../runtime/metal/kernels/decode/nano_gemv.metal#L152) используют парное раскрытие, FP32 MMA и упорядоченные суммы | [latent_project](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/metal/kernels/shared/latent_experts.metal#L1658-L1730) считает два столбца через dot и simd_sum. W1 читает по 8, W2 по 32 кода и выносит масштаб за сумму. Для 2–127 строк dedup по 4, от 128 группировка до 64 |
| GDP | История float4, одно рабочее состояние, Fast исполняет начало следующего шага заранее | [DeltaProduct](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/ops/DeltaProduct.cpp#L12-L56) хранит три отсчёта BF16, FP32 состояние в слотах, commit по принятому префиксу |
| DSA | [nano_select](../runtime/metal/kernels/decode/nano_select.metal), отдельный decode от ёмкости 32K, кеш кандидатов длинного prefill | [SparseSelect](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/ops/SparseSelect.cpp#L11-L58) делит длинные строки свыше 8192 на части, уточняет порог, собирает и сортирует позиции. Обе версии предпочитают старшие по возрасту ключи при равенстве и возвращают хронологический порядок |
| Генерация | Один шаг на следующий ID, без MTP | [ResidentDecoder](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/ResidentDecoder.cpp#L772-L835) выбирает до 3 MTP или до 7 lookup. При 4+ активных запросах предложение MTP отключается, predictor KV может обновляться и без предложений |

### Состояние и память

Наша версия хранит уже округлённые KV и индексные ключи в BF16. Для длинного контекста это 8 × (2 × 256 + 128) × 2 = 10 240 байт/токен. [PR](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/NemoChonk.mm#L2367-L2426) хранит target как коды со шкалой на 128 значений, 8 × (2 × 258 + 129) = 5160 байт. Predictor добавляет 1153 байта с BF16 KV, всего 6313. На 1 048 576 позиций полезный объём составляет 10,00 против 5,04 ГиБ для target или 6,17 ГиБ с predictor. Размер пула учитывает страницы и число запросов. Это не пик процесса. Плоскость FP32-оценок на 1M ограничена 2 ГиБ у нас и 256 МиБ в PR.

Снимок PR занимает 28 416 000 байт на границу без страниц. В него входят 32 состояния GDP, три отсчёта свёрток и последняя строка readout. [Смещение predictor на один слот](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/ops/HybridText.cpp#L508-L514) сохраняет общий префикс при ветвлении. У нас [опережающая отправка](../runtime/model/NemoChonk.mm#L1079-L1090) уже может изменить часть GDP к моменту выдачи. Ожидание settleTail не восстанавливает прежнее состояние. При заимствовании кеша потребуется сохранять границу до опережения или исключать его на точках захвата. Нельзя копировать слоты побайтно между реализациями.

### Что доказывают замеры

* Локально на M5 Max 128 ГиБ [приёмка 256K](../dev/m5-prefill/decode/unpack/README.md) дала 125,802 с prefill, 45,36 ток/с на следующих 64 шагах. Перекрёстное сравнение 2K подтвердило только локальное изменение распаковки. [Старый 1M](../dev/m5-prefill/long/README.md) использовал другую ревизию.
* [Автор PR](https://github.com/incoai/splash/pull/1312) сообщает 70,2 ток/с greedy для resident original на M4 Max, 200 токенов прозы через сервер. Время одного target-шага и показатели принятия для этого прогона не указаны. 201,5 ток/с при B=8 — суммарная выдача. Успешный retrieval на 1 048 560 + 16 относится к 2951d502. После смены кеша указан частичный повтор до 434 176. Полного сравнения логитов с CUDA и полного скачивания GGUF автор не заявляет.
* Ранжировать реализации по этим числам нельзя. Различаются поколение GPU, входы, формат вычислений, количество подтверждённых ID за проход, кеш и границы измерения. В аудите не запускались сервер, MTP, дополнительное квантование и новые GPU-бенчмарки.

## Проверка и решение о переносе

С общей базы локально изменено 20 файлов runtime, в PR 39. Совпадают пять путей изменений по всему дереву, включая обе независимые реализации NemoChonk.mm, Makefile, runtime/main.mm, dev/tools/package.py и docs/models.md. Обе чистые ревизии прошли check_architecture.py, 36 499 и 36 487 строк engine из 36 500 соответственно. В живом дереве отдельно есть две старые ошибки путей в неотслеживаемом аппаратном аудите. Их не включал в изменения.

**Порядок дальнейшего сопоставления при возобновлении работы**

1. До выбора ядра записать логиты на одинаковом teacher-forced наборе, сравнить с контрольной реализацией Mistral. Найти первую разницу по слоям, маршрутам и top-k DSA, измерить KL, TV, PPL и top-1. Развести BF16 original и MXFP8. Трасса локального Ordered8 проверяет порядок, она не служит доказательством истинности относительно CUDA.
2. Сравнить target на одной машине и тех же ID, с пустым кешем, одной полосой и отдельным учётом загрузки. У PR [append](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/runtime/model/NemoChonk.mm#L2255-L2272) использует Phase::Prefill. Для decode нужен submitBatch с Phase::Decode, без предложений, обновлений predictor и lookup. Отдельно фиксировать время полного шага, число фактически выданных ID, память Metal и footprint. Начинать с коротких входов, 256K оставить приёмке.
3. Для сервера сохранить из PR жизненный цикл запросов, страницы, захват GDP и верификацию. Проверить возобновление на границе страницы, при 2048/2049, после отклонения предложения, отмены и вытеснения. Для M5 переносить операторы только после согласования форматов X, W, кеша и порядка сумм. В первую очередь сохранить локальные тесты трасс и точности. Готовых оснований менять MXFP4 или MXFP8 по результатам PR нет.

## Воспроизведение аудита

PR собран в отдельном каталоге из Git-объектов. Из шести наборов, перечисленных автором, локально прошёл **171 тест**. Проверка загрузки использует тестовые файлы, без генерации с большой моделью. В нашей ветке прошли **8 тестов** test_nemochonk_tokenizer с настоящим Tekken. Использован mistral-common 2.0.0rc1. Числа тестов отражают разный охват. Собственные GPU-тесты PR в этом аудите не запускались. В [наборе PR](https://github.com/incoai/splash/blob/41b9563a5c89cd96fe94bd7ed802f7b179dc386c/dev/tests/engine/hybrid_text_metal_test.mm#L1718-L1759) verifyMixedBatch и verifyThinkingBudget требуют аргумента с весами. У нас тесты nemochonk_quant и nemochonk_scores запускаются отдельно по [инструкции](../dev/m5-prefill/decode/ordered/README.md).

[Проверка выборки на CPU](../dev/m5-prefill/decode/pr1312/sampling.cpp) использует приватный Sequence из указанной ревизии. Компилировать отдельно от поставляемого приложения. В командах LOCAL указывает на корень feat/nemochonk, PR на каталог исходников 41b9563a, MODEL на каталог локальной модели. Нужен Python с зависимостями соответствующей версии.

```sh
D="$LOCAL/dev/m5-prefill/decode/pr1312"
OUT=$(mktemp -d)
python3 "$D/weights.py" "$MODEL" > "$OUT/weights.csv"
cmp "$D/weights.csv" "$OUT/weights.csv"
cd "$PR"
make -j8 build/splash
python3 -m unittest dev.tests.server.test_tekken dev.tests.install.test_gguf_nemochonk \
  dev.tests.install.test_families dev.tests.server.test_serve_options \
  dev.tests.install.test_local dev.tests.install.test_upstream
xcrun clang++ -std=c++20 -O2 -Iruntime -fno-access-control -mmacosx-version-min=26.4 \
  "$D/sampling.cpp" build/engine/libsplash.a -framework Foundation -framework Metal \
  -framework IOKit -framework IOSurface -o "$OUT/sampling"
"$OUT/sampling"
```
