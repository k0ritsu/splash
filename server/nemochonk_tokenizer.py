# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["mistral-common==2.0.0rc1"]
# ///
"""NemoChonk-Nano text codec. Only the model's tekken.json is needed.

    uv run server/nemochonk_tokenizer.py --model DIR chat "Hello"
    uv run server/nemochonk_tokenizer.py --model DIR encode --bos "Hello"
    uv run server/nemochonk_tokenizer.py --model DIR decode '[1,21424]'

Omit the last input argument to read stdin verbatim. Token IDs use JSON arrays.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from mistral_common.exceptions import MistralCommonException
from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


class NemoChonkTokenizer:
    def __init__(self, model_dir):
        path = Path(model_dir).expanduser() / "tekken.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing tokenizer file {path}")
        self._chat = MistralTokenizer.from_file(path)
        self._tekken = self._chat.instruct_tokenizer.tokenizer
        self.bos_id = self._tekken.bos_id
        self.eos_id = self._tekken.eos_id

    def encode(self, text: str, *, bos=False, eos=False) -> list[int]:
        return self._tekken.encode(text, bos=bos, eos=eos)

    def encode_chat(
        self, prompt: str, *, system=None, reasoning_effort="high"
    ) -> list[int]:
        """One user turn, ready to generate an assistant response."""
        messages = []
        if system is not None:
            messages.append(SystemMessage(content=system))
        messages.append(UserMessage(content=prompt))
        request = ChatCompletionRequest(
            messages=messages, reasoning_effort=reasoning_effort
        )
        return self._chat.encode_chat_completion(request).tokens

    def response(self, tokens: list[int]) -> str:
        start = self._tekken.get_special_token("[THINK]")
        end = self._tekken.get_special_token("[/THINK]")
        if tokens[:1] == [start]:
            if end not in tokens:
                raise ValueError(
                    "generation stopped during reasoning, increase --max-tokens"
                )
            tokens = tokens[tokens.index(end) + 1 :]
        if not tokens:
            raise ValueError("no answer tokens, increase --max-tokens")
        return self.decode(tokens)

    def decode(self, tokens: list[int], *, keep_special=False) -> str:
        policy = SpecialTokenPolicy.KEEP if keep_special else SpecialTokenPolicy.IGNORE
        return self._tekken.decode(tokens, special_token_policy=policy)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, help="directory containing tekken.json"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    encode = commands.add_parser("encode", help="encode literal text")
    encode.add_argument("text", nargs="?")
    encode.add_argument("--bos", action="store_true")
    encode.add_argument("--eos", action="store_true")
    chat = commands.add_parser("chat", help="encode a single chat turn")
    chat.add_argument("text", nargs="?")
    chat.add_argument("--system")
    chat.add_argument(
        "--reasoning-effort", choices=("low", "high", "max"), default="high"
    )
    decode = commands.add_parser("decode", help="decode a JSON array of token IDs")
    decode.add_argument("text", nargs="?", metavar="ids")
    decode.add_argument("--keep-special", action="store_true")
    generate = commands.add_parser(
        "generate", help="run a single native text sequence from stdin"
    )
    generate.add_argument("--engine", type=Path, required=True)
    generate.add_argument("--max-tokens", type=int, required=True)
    generate.add_argument("--raw", action="store_true")
    generate.add_argument(
        "--reasoning-effort", choices=("low", "high", "max"), default="low"
    )
    args = parser.parse_args()

    try:
        tokenizer = NemoChonkTokenizer(args.model)
        if args.command == "generate":
            prompt = sys.stdin.read()
            ids = (
                tokenizer.encode(prompt, bos=True)
                if args.raw
                else tokenizer.encode_chat(
                    prompt, reasoning_effort=args.reasoning_effort
                )
            )
            if args.max_tokens < 1 or len(ids) + args.max_tokens > 1048576:
                parser.error(
                    f"{len(ids)} prompt tokens plus requested generation must fit in 1048576 tokens"
                )
            result = subprocess.run(
                [
                    args.engine,
                    "generate-native",
                    args.model,
                    str(args.max_tokens),
                    str(tokenizer.eos_id),
                ],
                check=False,
                input=" ".join(map(str, ids)),
                text=True,
                stdout=subprocess.PIPE,
            )
            if result.returncode:
                raise SystemExit(result.returncode)
            tokens = [int(value) for value in result.stdout.split()]
            print(tokenizer.decode(tokens) if args.raw else tokenizer.response(tokens))
            return
        text = sys.stdin.read() if args.text is None else args.text
        if args.command == "decode":
            ids = json.loads(text)
            if not isinstance(ids, list) or any(type(i) is not int for i in ids):
                parser.error("expected a JSON array of integer token IDs")
            sys.stdout.write(tokenizer.decode(ids, keep_special=args.keep_special))
            return
        if args.command == "chat":
            ids = tokenizer.encode_chat(
                text, system=args.system, reasoning_effort=args.reasoning_effort
            )
        else:
            ids = tokenizer.encode(text, bos=args.bos, eos=args.eos)
        print(json.dumps(ids))
    except (OSError, ValueError, MistralCommonException) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
