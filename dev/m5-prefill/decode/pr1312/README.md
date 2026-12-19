# Повтор аудита PR 1312

Точные версии и интерпретация в [отчёте](../../../../docs/nemochonk-pr1312-audit.md). Нужны собранные build/splash и build/splash.metallib обоих деревьев (make -j8 build/splash), пустой временный каталог, Git-копия Mistral на указанном коммите и отдельный Python с NumPy, CPU PyTorch и safetensors. Нужен именно проверенный исходник Mistral, из которого пробы исполняют функции через AST. Локальный .venv с NumPy, uv, модель в ~/Documents/Strata/Models/NemoChonk-Nano и тексты oMLX используются так же, как в [исходном стенде](../../resident/direct/native.py). SHA-256 текстовых потоков ID проверяется до загрузки модели. Большие дампы остаются во временном каталоге.

Из корня feat/nemochonk задать PR, REF, PY и OUT абсолютными путями. PR можно распаковать из объекта без изменения веток. Проверить, что каталоги пустые. Команды для полного повтора выполняются последовательно под одной блокировкой GPU.

```sh
D=$PWD/dev/m5-prefill/decode/pr1312
REV=41b9563a5c89cd96fe94bd7ed802f7b179dc386c
git archive "$REV" | tar -xf - -C "$PR"
make -j8 build/splash
make -C "$PR" -j8 build/splash
python3 -c 'import fcntl,sys,subprocess
with open("/tmp/splash-m5-gpu.lock","a") as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    subprocess.run(sys.argv[1:],check=True)' sh "$D/reproduce.sh" "$OUT" "$PR" "$REF" "$PY"
```

[Стенд](target.mm) подключает приватную реализацию Nano только в тестовый бинарник. Сначала измеряется обычная работа, затем записываются логиты, в конце включается инструментирование. Обратный проход с REVERSE выполняет только короткие проверки. В нём захваченные команды на одних временных буферах проверяют повторное использование весов. Они портят рабочие данные, поэтому следующий тест начинает с reset. При CHECK_PACKED проверяются SHA-256 байтов весов и экспонент непосредственно после загрузки. [Сравнение](metrics.py) использует логарифмы натуральные, FP64 и нормализацию по полному словарю. [Время](timing.py) даёт одинаковый вес каждому повтору. Отдельно приведены [профили](results/dispatch.csv) и [оборот весов](results/timing.txt).

Для короткого воспроизведения дефектов без полного измерения использовать отдельный OUT. Первая команда не требует GPU. Для последующих Metal-тестов сохранить ту же эксклюзивную блокировку. Для теста чата SERVER_PY должен содержать зависимости сервера PR, включая llguidance и mistral-common 2.0.0rc1.

```sh
sh "$D/test-cpu.sh" "$OUT" "$PR"
.venv/bin/python -B "$D/inputs.py" "$OUT"
sh "$D/test-metal.sh" "$OUT" "$PR" "$HOME/Documents/Strata/Models/NemoChonk-Nano"
LOCAL=$PWD
(cd "$PR" && PYTHONPATH="$PR" "$SERVER_PY" -B "$D/chat.py" "$HOME/Documents/Strata/Models/NemoChonk-Nano" "$LOCAL")
```

[Проверки состояния](results/state.txt) фиксируют наблюдаемое поведение ревизии, поэтому успешное завершение программы совместимо с проявлением дефекта. В [выводе проверки MTP](results/mixed.txt) первая строка для каждого accepted сравнивает со строго последовательной подачей. Три следующие меняют источник предложений, ширину батча и содержимое соседней полосы. Строка missing page намеренно очищает страницу для проверки чувствительности к утрате KV. Полный цикл освобождения весов на GPU не выполняется.

В том же окружении сервера для воспроизведения Python-наборов использованы следующие команды. В обоих каталогах должен быть доступен собственный пакет server.

```sh
(cd "$PR" && "$SERVER_PY" -B -m unittest dev.tests.server.test_tekken dev.tests.install.test_gguf_nemochonk \
  dev.tests.install.test_families dev.tests.server.test_serve_options dev.tests.install.test_local dev.tests.install.test_upstream)
(cd "$PR" && "$SERVER_PY" -B -m unittest dev.tests.server.test_chat_completions dev.tests.server.test_http_boundaries \
  dev.tests.server.test_reasoning dev.tests.server.test_structured_tools dev.tests.server.test_tool_calls)
"$SERVER_PY" -B -m unittest dev.tests.server.test_nemochonk_tokenizer
```

Две дополнительные проверки локальных Metal-ядер описаны в [инструкции Ordered8](../ordered/README.md). При аудите их запускали без MTL_SHADER_VALIDATION.
