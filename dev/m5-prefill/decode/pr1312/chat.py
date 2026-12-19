"""Use both real tokenizers with the PR frontend fixture, without serving HTTP."""

import runpy
import sys
from pathlib import Path

from dev.tests import server_fixtures as fixtures
from server.chat_format import TEKKEN
from server.tekken import Tekken

model = Path(sys.argv[1])
local = runpy.run_path(str(Path(sys.argv[2]) / "server/nemochonk_tokenizer.py"))[
    "NemoChonkTokenizer"
](model)
codec = Tekken(model / "tekken.json")
app = fixtures.make_frontend(
    codec,
    None,
    "test-model",
    8192,
    fixtures.FOREVER,
    1,
    vision=False,
    chat_format=TEKKEN,
    chat_templates=codec,
)
for effort in ("none", "low", "high", "max"):
    question = "Сколько будет 2 + 2?"
    msg = [dict(role="user", content=question)]
    req = dict(model="test-model", messages=msg)
    if effort != "none":
        req["reasoning_effort"] = effort
    ids = app.prepare(req, deadline=fixtures.FOREVER).prompt_tokens
    ours = local.encode_chat(
        question, reasoning_effort="low" if effort == "none" else effort
    )
    print(effort, "local", ours, "PR", list(ids))
