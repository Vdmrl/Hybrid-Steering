import os
import re
import secrets
import tempfile
import threading
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from queue_db import ROOT


@lru_cache(maxsize=1)
def runtime():
    import wasmtime as wasm

    config = wasm.Config()
    config.consume_fuel = True
    engine = wasm.Engine(config)
    module = wasm.Module.from_file(engine, str(ROOT / "evaldeps/python-3.12.0.wasm"))
    linker = wasm.Linker(engine)
    linker.define_wasi()
    return engine, module, linker


def check_python(source):
    import wasmtime as wasm

    engine, module, linker = runtime()
    marker = secrets.token_hex(20).encode()
    script = source + "\nimport os as _os\n_os.write(1, " + repr(marker) + ")\n"
    output = bytearray()
    directory = tempfile.TemporaryDirectory()
    fifo = Path(directory.name) / "stdout"
    os.mkfifo(fifo, 0o600)
    # Keep a writer open until the interpreter closes its own file descriptor.
    write_fd = os.open(fifo, os.O_RDWR)
    read_fd = os.open(fifo, os.O_RDONLY)

    def drain():
        with os.fdopen(read_fd, "rb", buffering=0) as stream:
            while chunk := stream.read(65536):
                output.extend(chunk)
                del output[: -len(marker)]

    drainer = threading.Thread(target=drain)
    drainer.start()
    try:
        with wasm.Store(engine) as store:
            store.set_limits(memory_size=256 * 1024**2)
            store.set_fuel(2_000_000_000)
            wasi = wasm.WasiConfig()
            wasi.argv = ["python", "-I", "-B", "-c", script]
            wasi.stdout_file = str(fifo)
            store.set_wasi(wasi)
            instance = linker.instantiate(store, module)
            try:
                instance.exports(store)["_start"](store)
            except wasm.ExitTrap as error:
                if error.code:
                    return False, "python_exit"
            except wasm.Trap as error:
                return False, str(error).splitlines()[-1][:140]
    finally:
        os.close(write_fd)
        drainer.join()
        directory.cleanup()
    passed = output == marker
    return passed, "passed" if passed else "missing_completion_marker"


def grade(suite, output, item):
    row = {"id": item["id"]}
    if suite == "mmlu":
        return dict(row, passed=output["prediction"] == int(item["answer"]))
    text = output["text"]
    if suite == "gsm8k":
        answers = re.findall(r"####\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", text)
        result = answers[-1].replace(",", "") if answers else None
        return dict(
            row,
            passed=result is not None
            and Decimal(result) == Decimal(item["answer"].replace(",", "")),
            extracted=result,
        )
    if suite == "ifeval":
        from instruction_following_eval import evaluation_lib
        from langdetect import DetectorFactory

        DetectorFactory.seed = 0
        inp = evaluation_lib.InputExample(
            **{k: item[k] for k in ("key", "instruction_id_list", "prompt", "kwargs")}
        )
        result = evaluation_lib.test_instruction_following_strict(inp, {item["prompt"]: text})
        return dict(
            row, passed=result.follow_all_instructions, instructions=result.follow_instruction_list
        )
    if suite == "humaneval":
        completion = re.split(r"\n(?:class |def |#|if __name__|print\(|```)", text, maxsplit=1)[0]
        source = (
            item["prompt"]
            + completion
            + "\n"
            + item["test"]
            + "\ncheck("
            + item["entry_point"]
            + ")"
        )
        ok, detail = check_python(source)
        return dict(row, passed=ok, reason=detail)
    raise ValueError(suite)
