"""Run the dimensions batch template and exercise recovery in isolated ComfyUI.

Run with the ComfyUI checkout's Python and `PYTHONPATH=src`.
Using the same Python environment preserves the Pillow settings in the batch ID.
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, __version__ as pillow_version

from vqx.engine import batch_status, detect_dimensions


ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT.parent / "ComfyUI-VQX"
TEMPLATE = "vqx-run-dimensions-batch"
FIXTURE = ROOT / "examples" / "dimensions"

# This launcher exits only the disposable host, after the first success in
# the special two-image fixture has reached the real engine's checkpoint.
INTERRUPT_LAUNCHER = """
import os
import runpy
import sys
from vqx import engine

measure = engine._dimensions
seen = 0

def interrupted(asset, root, sources):
    global seen
    if root.name == 'vqx-interrupted':
        seen += 1
        if seen == 2:
            os._exit(88)
    return measure(asset, root, sources)

engine._dimensions = interrupted
entry = sys.argv.pop(1)
sys.argv[0] = entry
runpy.run_path(entry, run_name='__main__')
"""


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextmanager
def isolated_host(host: Path, run: Path, *, interrupt: bool = False):
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    command = [str(host / ".venv" / "bin" / "python3"), "-B"]
    if interrupt:
        command.extend(("-c", INTERRUPT_LAUNCHER))
    command.extend((str(run / "launch" / "main.py"), "--base-directory", str(run), "--cpu", "--offline",
                    "--disable-assets", "--database-url", "sqlite:///:memory:", "--disable-auto-launch", "--listen",
                    "127.0.0.1", "--port", str(port), "--disable-all-custom-nodes", "--whitelist-custom-nodes", NODES.name))
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join((str(host), str(ROOT / "src"))), "CUDA_VISIBLE_DEVICES": "",
        "XDG_CACHE_HOME": str(run / "cache"), "XDG_CONFIG_HOME": str(run / "config"),
        "XDG_DATA_HOME": str(run / "data"), "XDG_STATE_HOME": str(run / "state"), "TMPDIR": str(run / "tmp"),
    }

    def request(route: str, payload: dict | None = None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        with opener.open(Request(url + route, data=data, headers={"Content-Type": "application/json"}), timeout=3) as reply:
            return json.load(reply)

    log_path = run / f"host-{port}.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(command, cwd=run / "launch", env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 28
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    stats = request("/system_stats")["system"]
                except OSError:
                    time.sleep(.1)
                    continue
                if str(run) in stats["argv"] and str(port) in stats["argv"]:
                    yield proc, request, stats["comfyui_version"]
                    return
                raise RuntimeError("unexpected host on the temporary validation port")
            raise RuntimeError("isolated ComfyUI did not start")
        except Exception:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-18:])
            print(tail)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def template_prompt(template: dict) -> dict:
    links = {link: [str(node), slot] for link, node, slot, *_ in template["links"]}
    prompt = {}
    for node in template["nodes"]:
        node_type = node["type"]
        fields = ("directory", "resume_batch") if node_type == "VQXSubmitBatch" else ()
        inputs = dict(zip(fields, node["widgets_values"][:len(fields)], strict=True))
        inputs.update({port["name"]: links[port["link"]] for port in node["inputs"]})
        prompt[str(node["id"])] = {"class_type": node_type, "inputs": inputs}
    # Preview the third output to compare the round-tripped JSONL byte for byte.
    prompt["5"] = {"class_type": "PreviewAny", "inputs": {"source": ["2", 2]}}
    return prompt


def read_prompt(*, batch: str = "", directory: str | None = None, resume: bool = False) -> dict:
    prompt = {str(i): {"class_type": "PreviewAny", "inputs": {"source": ["2", i - 3]}} for i in (3, 4, 5)}
    if directory is not None or resume:
        prompt["1"] = {"class_type": "VQXSubmitBatch", "inputs": {"directory": directory or "", "resume_batch": batch if resume else ""}}
        batch = ["1", 0]
    prompt["2"] = {"class_type": "VQXBatchResults", "inputs": {"batch": batch}}
    return prompt


def queue(request, prompt: dict) -> tuple[dict, str, str]:
    identity = request("/prompt", {"prompt": prompt})["prompt_id"]
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        entry = request(f"/history/{identity}").get(identity)
        if entry is not None:
            assert entry["status"]["status_str"] == "success", entry["status"]
            status, report, raw = (entry["outputs"][str(i)]["text"][0] for i in (3, 4, 5))
            return json.loads(status), report, raw
        time.sleep(.075)
    raise RuntimeError("ComfyUI did not finish the batch graph")


def verify(host: Path, run: Path) -> dict:
    for folder in ("launch", "cache", "config", "data", "state", "tmp", "custom_nodes"):
        (run / folder).mkdir()
    shutil.copyfile(host / "main.py", run / "launch" / "main.py")
    (run / "custom_nodes" / NODES.name).symlink_to(NODES, target_is_directory=True)
    shutil.copytree(FIXTURE / "images", run / "input" / "vqx-example")
    interrupted = run / "input" / "vqx-interrupted"
    interrupted.mkdir()
    for index, size in enumerate(((7, 5), (11, 3))):
        Image.new("RGB", size).save(interrupted / f"tile-{index}.png")
    storage = run / "output" / "vqx-batches"
    fixture_bytes = (FIXTURE / "observations.jsonl").read_bytes()

    with isolated_host(host, run, interrupt=True) as (process, request, version):
        templates = request("/workflow_templates")[NODES.name]
        assert {TEMPLATE, "vqx-read-image-dimensions"}.issubset(templates)
        template = request(f"/api/workflow_templates/{NODES.name}/{TEMPLATE}.json")
        assert template == json.loads((NODES / "example_workflows" / f"{TEMPLATE}.json").read_bytes())
        submit = request("/object_info/VQXSubmitBatch")["VQXSubmitBatch"]
        results = request("/object_info/VQXBatchResults")["VQXBatchResults"]
        assert submit["output_name"] == ["batch"]
        assert results["output_name"] == ["job_status", "report", "observations_jsonl"]
        first = queue(request, template_prompt(template))
        assert first[2].encode() == fixture_bytes
        assert (first[0]["total"], first[0]["ok"], first[0]["pending"], first[0]["report_available"]) == (2, 1, 1, True)
        assert queue(request, read_prompt(directory="vqx-example")) == first
        existing = set(storage.iterdir())
        assert len(existing) == 1
        try:
            request("/prompt", {"prompt": read_prompt(directory="vqx-interrupted")})
        except URLError:
            pass  # The test launcher can exit before the HTTP response is read.
        assert process.wait(timeout=15) == 88
        [partial] = set(storage.iterdir()) - existing
        manifest, database = partial / "manifest.jsonl", partial / "state.sqlite"
        assert not (partial / "observations.jsonl").exists()
        durable = batch_status(manifest, database)
        assert (durable["ok"], durable["pending"]) == (1, 1)

    with isolated_host(host, run) as (_, request, restarted_version):
        assert restarted_version == version
        assert queue(request, read_prompt(batch=first[0]["batch"])) == first
        status, report, raw = queue(request, read_prompt(batch=durable["batch"]))
        assert status == {**durable, "report_available": False} and raw == "" and "Resume" in report
        finished = queue(request, read_prompt(batch=durable["batch"], resume=True))
        assert (finished[0]["batch"], finished[0]["ok"], finished[0]["pending"], finished[0]["report_available"]) == (
            durable["batch"], 2, 0, True,
        )
        assert queue(request, read_prompt(batch=durable["batch"])) == finished
        reference = run / "reference.jsonl"
        assert detect_dimensions(manifest, reference) == (2, 0)
        assert finished[2].encode() == reference.read_bytes()
    sources = [ROOT / "src/vqx" / name for name in ("engine.py", "state.py")]
    sources += [NODES / name for name in ("batches.py", "__init__.py", "observations.py",
                                          f"example_workflows/{TEMPLATE}.json")]
    return {
        "comfyui_version": version, "python": sys.version.split()[0], "pillow": pillow_version,
        "workflow_template": TEMPLATE, "cpu_only": True,
        "source_sha256": {os.path.relpath(path, ROOT): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "initial": first[0], "initial_report_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
        "interrupted": status, "completed": finished[0], "resumed_report_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "same_batch_on_resubmit": True, "same_result_after_restart": True, "resumed_report_equals_stateless": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    args = parser.parse_args()
    host = args.host.resolve(strict=True)
    if Path(sys.prefix).resolve() != (host / ".venv").resolve():
        parser.error("Run this check with the ComfyUI checkout's .venv/bin/python3.")
    with tempfile.TemporaryDirectory(prefix="vqx-batch-host-") as temporary:
        result = verify(host, Path(temporary))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
