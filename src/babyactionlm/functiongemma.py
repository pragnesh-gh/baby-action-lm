"""FunctionGemma zero-shot rerun (ticket 15).

Ollama 0.40.21 cannot serve FunctionGemma correctly, for three reasons:

- When it turns tokens into text it drops the ``<escape>`` control token around string
  values, so its parser reads ``+359 888 …`` as the number 359.
- It ignores ``<start_function_response>``, one of the GGUF's ``eos_token_ids``, so
  generation runs past the calls until ``num_predict``.
- The GGUF has no ``tokenizer.ggml.add_space_prefix=false``, so llama.cpp puts a space
  before every text fragment that follows a special token. The model then sees, for
  example, `` user`` and `` Lena`` where Gemma's own tokenizer gives ``user`` and ``Lena``.

So this module runs the same GGUF blob on the ``llama-server`` that ships with Ollama, with
the space prefix turned off. It renders the prompt itself, as a port of Ollama's FunctionGemma
renderer checked against Ollama's prompt lengths, and streams token ids. It stops at the GGUF's
stop tokens, decodes with special tokens kept, and parses the calls with an escape-aware parser.

The prompt renderer follows ollama/ollama ``model/renderers/functiongemma.go`` (MIT).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from babyactionlm.data import MobileActionRecord, load_mobile_actions
from babyactionlm.evaluate_v2 import Generation, OutputReader, prediction_record, score_predictions, write_eval_outputs
from babyactionlm.files import sha256_file, write_csv
from babyactionlm.ollama_baseline import normalize_tools_for_ollama
from babyactionlm.schema import ToolCall

ESCAPE = "<escape>"
OLLAMA_DEFAULT_LINE = "You can do function calling with the following functions:"


def _declaration(tool: dict[str, Any]) -> str:
    """Render one tool as a FunctionGemma declaration, properties sorted by name."""
    function = tool["function"]
    parameters = function.get("parameters") or {}
    text = f"<start_function_declaration>declaration:{function['name']}{{description:{ESCAPE}{function.get('description', '')}{ESCAPE}"
    properties = parameters.get("properties") or {}
    required = parameters.get("required") or []
    kind = parameters.get("type", "")
    if "properties" in parameters or kind:
        fields = []
        if properties:
            rendered = []
            for name in sorted(properties):
                spec = properties[name]
                prop = f"{name}:{{description:{ESCAPE}{spec.get('description', '')}{ESCAPE}"
                if spec.get("type"):
                    prop += f",type:{ESCAPE}{str(spec['type']).upper()}{ESCAPE}"
                rendered.append(prop + "}")
            fields.append("properties:{" + ",".join(rendered) + "}")
        if required:
            fields.append("required:[" + ",".join(f"{ESCAPE}{name}{ESCAPE}" for name in required) + "]")
        if kind:
            fields.append(f"type:{ESCAPE}{kind.upper()}{ESCAPE}")
        text += ",parameters:{" + ",".join(fields) + "}"
    return text + "}<end_function_declaration>"


def render_prompt(record: MobileActionRecord, ollama_default_line: bool = False) -> str:
    """Render a record as a FunctionGemma prompt.

    The developer turn holds the row's own developer text (date line and instruction, as in
    the dataset), then the native tool declarations. The user turn holds the command.
    Ollama adds ``OLLAMA_DEFAULT_LINE`` when the system text is not exactly that line. The
    dataset's developer text already says the same, so the rerun leaves the line out.
    ``ollama_default_line=True`` gives Ollama's prompt exactly; use it only to check this
    renderer against Ollama.
    """
    system = str(record.messages[0]["content"]).strip()
    tools = normalize_tools_for_ollama(list(record.tools))
    developer = system
    if ollama_default_line and tools and system != OLLAMA_DEFAULT_LINE:
        developer += "\n" + OLLAMA_DEFAULT_LINE
    developer += "".join(_declaration(tool) for tool in tools)
    command = str(record.messages[1]["content"]).strip()
    return (
        f"<bos><start_of_turn>developer\n{developer}<end_of_turn>\n"
        f"<start_of_turn>user\n{command}<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def cut_at_stop(token_ids: list[int], stop_ids: set[int]) -> tuple[list[int], bool]:
    """Cut generated ids at the first stop token; return (kept ids, whether a stop came).

    The stop set is the GGUF's own ``eos_token_ids`` (``<eos>``, ``<start_function_response>``,
    ``<end_of_turn>``), which the bundled llama-server does not honour. No stop within
    ``num_predict`` is the ``no_eos`` case.
    """
    for index, token in enumerate(token_ids):
        if token in stop_ids:
            return list(token_ids[:index]), True
    return list(token_ids), False


CALL_OPEN = "<start_function_call>"
CALL_CLOSE = "<end_function_call>"
_CALL_RE = re.compile(r"\s*call:([^{]+)\{(.*)\}\s*$", re.DOTALL)
_NAME_RE = re.compile(r"\s*call:([A-Za-z_]\w*)")


def _split_arguments(text: str) -> list[str]:
    """Split ``k:v,k:v`` on top-level commas; commas and brackets inside ``<escape>`` strings are text."""
    parts, current, depth, escaped, i = [], [], 0, False, 0
    while i < len(text):
        if text.startswith(ESCAPE, i):
            escaped = not escaped
            current.append(ESCAPE)
            i += len(ESCAPE)
            continue
        ch = text[i]
        if not escaped and ch in "{[":
            depth += 1
        elif not escaped and ch in "}]":
            depth -= 1
        if not escaped and ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
        i += 1
    if current:
        parts.append("".join(current))
    return [part for part in parts if part.strip()]


def _value(text: str) -> str:
    """Return an argument value: the text inside ``<escape>…<escape>``, else the stripped text.

    Every gold argument is a string, so unescaped values stay strings rather than becoming
    numbers or booleans the way Ollama's parser would turn them.
    """
    text = text.strip()
    if len(text) >= 2 * len(ESCAPE) and text.startswith(ESCAPE) and text.endswith(ESCAPE):
        return text[len(ESCAPE) : -len(ESCAPE)]
    return text


def _parse_call(body: str, closed: bool) -> ToolCall:
    """Parse one call body (the text after ``<start_function_call>``)."""
    match = _CALL_RE.match(body) if closed else None
    if match is None:
        name = _NAME_RE.match(body)
        reason = "call not closed" if not closed else "malformed call"
        return ToolCall(name=name.group(1) if name else None, arguments={}, raw=body, parse_error=reason)
    arguments = {}
    for part in _split_arguments(match.group(2)):
        key, sep, value = part.partition(":")
        if not sep:
            return ToolCall(name=match.group(1).strip(), arguments={}, raw=body, parse_error=f"argument without ':' in {part!r}")
        arguments[key.strip()] = _value(value)
    return ToolCall(name=match.group(1).strip(), arguments=arguments, raw=body)


def parse_calls(text: str) -> list[ToolCall]:
    """Return every call in FunctionGemma output decoded with special tokens kept.

    Each ``<start_function_call>call:name{k:<escape>v<escape>,…}<end_function_call>`` gives
    one call. A call cut off before ``<end_function_call>`` keeps its name, so it can earn
    tool credit, but it has a ``parse_error``. Text with no call at all (a refusal) gives
    an empty list.
    """
    calls = []
    for chunk in text.split(CALL_OPEN)[1:]:
        body, closed, _ = chunk.partition(CALL_CLOSE)
        calls.append(_parse_call(body, bool(closed)))
    return calls


def _tool_names(text: str, calls: list[ToolCall]) -> str:
    """The names of the parsed calls (cut-off calls too) as JSON, or "" when there is no call.

    metrics_v2 reads tool names from raw text with a regex for each format. FunctionGemma's
    format has no regex, so this function gives the names as JSON.
    ``calls`` is ``parse_calls(text)``, so the output is parsed only once.
    """
    return json.dumps([{"name": call.name} for call in calls if call.name], ensure_ascii=False) if calls else ""


NATIVE_OUTPUT = OutputReader(parse_calls, "json", _tool_names)


MODEL_TAG = "functiongemma:270m"
OLLAMA_URL = "http://127.0.0.1:11434"
OLLAMA_LIB = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "lib" / "ollama"
CUDA_DIR = "cuda_v13"
PORT = 18081
NUM_CTX = 4096
NUM_PREDICT = 512
SEED = 0
STOP_TOKENS = ("<eos>", "<start_function_response>", "<end_of_turn>")
SERVER_FLAGS = (
    "--no-webui", "--offline", "-c", str(NUM_CTX), "-np", "1", "--flash-attn", "auto", "-b", "512", "-ub", "512",
    "--override-kv", "tokenizer.ggml.add_space_prefix=bool:false",
)
RUN_NAME = "functiongemma-270m"
DEFAULT_OUT_ROOT = Path("outputs/eval")
CURATED_DIR = Path("results/functiongemma_v2")


def _http_json(url: str, body: dict[str, Any] | None = None, timeout: float = 120) -> Any:
    """GET (no body) or POST JSON and return the decoded reply."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def ollama_model_info(tag: str = MODEL_TAG) -> dict[str, Any]:
    """Return the model's Ollama metadata: tag, digest, quantization, blob path, Ollama version."""
    tags = _http_json(f"{OLLAMA_URL}/api/tags")["models"]
    entry = next(model for model in tags if model["name"] == tag)
    show = _http_json(f"{OLLAMA_URL}/api/show", {"model": tag})
    blob = next(line[5:].strip() for line in show["modelfile"].splitlines() if line.startswith("FROM "))
    return {
        "model_tag": tag,
        "digest": entry["digest"],
        "quantization": entry["details"]["quantization_level"],
        "parameter_size": entry["details"]["parameter_size"],
        "family": entry["details"]["family"],
        "size_bytes": entry["size"],
        "modified_at": entry["modified_at"],
        "ollama_version": _http_json(f"{OLLAMA_URL}/api/version")["version"],
        "gguf_blob": blob,
        "ollama_renderer": show.get("renderer"),
        "ollama_parser": show.get("parser"),
    }


@dataclass
class LlamaServer:
    """Ollama's bundled llama-server on one GGUF file, started and stopped by this process."""

    gguf: str
    port: int = PORT
    process: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        """Base URL of the server."""
        return f"http://127.0.0.1:{self.port}"

    @property
    def command(self) -> list[str]:
        """The llama-server command line (Ollama's flags, plus the space-prefix override)."""
        return [str(OLLAMA_LIB / "llama-server.exe"), "--model", self.gguf, "--port", str(self.port), "--host", "127.0.0.1", *SERVER_FLAGS]

    def __enter__(self) -> LlamaServer:
        """Start the server and wait until it reports healthy.

        The server uses the CUDA backend ``CUDA_DIR``, the same backend that Ollama picks on this machine.
        """
        env = dict(os.environ)
        env["GGML_BACKEND_PATH"] = str(OLLAMA_LIB / CUDA_DIR / "ggml-cuda.dll")
        env["PATH"] = os.pathsep.join([str(OLLAMA_LIB), str(OLLAMA_LIB / CUDA_DIR), env.get("PATH", "")])
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        self.process = subprocess.Popen(self.command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.process.returncode}")
            try:
                if _http_json(f"{self.url}/health", timeout=2).get("status") == "ok":
                    return self
            except OSError:
                pass
            time.sleep(0.5)
        self.__exit__(None, None, None)
        raise TimeoutError("llama-server did not become healthy within 120 s")

    def __exit__(self, *exc: object) -> None:
        """Stop the server."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)

    def props(self) -> dict[str, Any]:
        """Server properties (``build_info`` goes into the metadata)."""
        return _http_json(f"{self.url}/props")

    def token_id(self, special: str) -> int:
        """Return the id of a special token; fails if it is not a single token."""
        tokens = _http_json(f"{self.url}/tokenize", {"content": special, "parse_special": True})["tokens"]
        if len(tokens) != 1:
            raise ValueError(f"{special!r} is not one token: {tokens}")
        return int(tokens[0])

    def n_tokens(self, prompt: str) -> int:
        """Number of tokens in a prompt, special tokens parsed as single tokens."""
        return len(_http_json(f"{self.url}/tokenize", {"content": prompt, "parse_special": True})["tokens"])

    def detokenize(self, token_ids: list[int]) -> str:
        """Decode ids with special tokens kept (``<escape>``, ``<start_function_call>``…)."""
        return str(_http_json(f"{self.url}/detokenize", {"tokens": token_ids})["content"]) if token_ids else ""

    def _stream(self, prompt: str) -> Iterator[dict[str, Any]]:
        """Stream greedy ``/completion`` chunks with their token ids.

        The prompt cache is off: a cached prefix changes the numerics, so every row starts fresh.
        """
        body = {
            "prompt": prompt,
            "n_predict": NUM_PREDICT,
            "temperature": 0.0,
            "seed": SEED,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": True,
        }
        request = urllib.request.Request(
            f"{self.url}/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as reply:
            for line in reply:
                if line.startswith(b"data: "):
                    yield json.loads(line[6:])

    def generate(self, prompt: str, stop_ids: set[int]) -> Generation:
        """Greedy generation up to the first stop token (the ids keep no stop token).

        The stream closes at the first stop token, which cancels the rest of the generation.
        ``n_generated`` counts the stop token, as the ``evaluate_v2`` rows count EOS.
        """
        received: list[int] = []
        for chunk in self._stream(prompt):
            received.extend(chunk.get("tokens", []))
            if any(token in stop_ids for token in received) or chunk.get("stop"):
                break
        ids, stopped = cut_at_stop(received, stop_ids)
        return Generation(ids, n_generated=len(ids) + int(stopped), no_eos=not stopped)


def output_dir(out_root: str | Path = DEFAULT_OUT_ROOT, limit: int | None = None) -> Path:
    """``<out_root>/functiongemma-270m/zero_shot/eval``; a limit run gets its own ``eval_limitN`` folder."""
    return Path(out_root) / RUN_NAME / "zero_shot" / ("eval" if limit is None else f"eval_limit{limit}")


def run(out_root: str | Path = DEFAULT_OUT_ROOT, limit: int | None = None, curate: bool = False) -> Path:
    """Run FunctionGemma zero-shot on the 961 eval rows and write predictions, metrics and metadata.

    The files go to ``output_dir(out_root, limit)``. With ``curate``, the function also writes
    ``summary.csv`` and ``metadata.json`` to ``results/functiongemma_v2/`` (relative to the working
    folder). ``summary.csv`` has one row per subset: all rows, then each tag.
    The metadata keeps only the basenames of local paths, because it is committed and local
    paths contain the user's name.
    """
    info = ollama_model_info()
    records = [record for record in load_mobile_actions() if record.split == "eval"]
    if limit is not None:
        records = records[:limit]
    rows = []
    with LlamaServer(info["gguf_blob"]) as server:
        stop_ids = {server.token_id(token) for token in STOP_TOKENS}
        props = server.props()
        started = time.perf_counter()
        for record in records:
            prompt = render_prompt(record)
            generation = server.generate(prompt, stop_ids)
            raw_output = server.detokenize(generation.token_ids)
            rows.append(prediction_record(record, prompt, raw_output, generation, NATIVE_OUTPUT))
        seconds = time.perf_counter() - started
        prompt_tokens = [server.n_tokens(row["prompt"]) for row in rows]

    command = LlamaServer(info["gguf_blob"]).command
    metadata = {
        **info,
        "gguf_blob": Path(info["gguf_blob"]).name,
        "gguf_sha256": sha256_file(info["gguf_blob"]),
        "runtime": "Ollama's bundled llama-server (not ollama.chat; see functiongemma.py docstring)",
        "llama_server_build": props.get("build_info"),
        "llama_server_command": [Path(part).name for part in command[:3]] + command[3:],
        "cuda_backend": CUDA_DIR,
        "decoding": {"temperature": 0.0, "greedy": True, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT,
                     "cache_prompt": False, "stop_tokens": list(STOP_TOKENS)},
        "prompt": "developer turn = row's own developer text (date line, dataset wording) + native declarations; "
                  "user turn = command; no Ollama default instruction line (G15-1)",
        "max_prompt_tokens": max(prompt_tokens),
        "generation_seconds": round(seconds, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    scores = score_predictions(rows, NATIVE_OUTPUT)
    metrics = {"run": RUN_NAME, "split": "eval", "n_rows": len(rows), "n_excluded": 0, "limit": limit, **scores}

    out_dir = output_dir(out_root, limit)
    write_eval_outputs(out_dir, rows, metrics)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    if curate:
        subsets = [("all", metrics["summary"]), *sorted(metrics["by_tag"].items())]
        summary_rows = [{"subset": name, **summary} for name, summary in subsets]
        columns = ["subset", *metrics["summary"]]
        write_csv(CURATED_DIR / "summary.csv", summary_rows, columns, extrasaction="ignore")
        (CURATED_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_dir


def main() -> None:
    """Command line: ``python -m babyactionlm.functiongemma [--limit N] [--curate]``."""
    parser = argparse.ArgumentParser(description="FunctionGemma zero-shot rerun on the eval split (ticket 15).")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--limit", type=int, default=None, help="first N eval rows only (smoke tests)")
    parser.add_argument("--curate", action="store_true", help=f"also write summary.csv + metadata.json to {CURATED_DIR}/")
    args = parser.parse_args()
    out_dir = run(args.out_root, args.limit, curate=args.curate)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    summary = metrics["summary"]
    print(f"{metrics['n_rows']} rows: tool_accuracy {summary['tool_accuracy']:.3f}, exact_call {summary['exact_call']:.3f}, "
          f"no_eos_rate {summary['no_eos_rate']:.3f}")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
