"""Run-local I/O, accounted API calls, and resumable independent jobs."""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = threading.Lock()


class ConnectionFailure(RuntimeError):
    """The API cannot be reached; pause the batch instead of exhausting all jobs."""


def is_content_filter(error):
    if getattr(error, "status_code", None) != 400:
        return False
    if getattr(error, "code", None) == "content_filter":
        return True
    body = error.body
    while isinstance(body, dict):
        if body.get("code") == "content_filter":
            return True
        body = body.get("error")
    return False


def is_response_format_rejection(error):
    if getattr(error, "status_code", None) not in (400, 422):
        return False
    param = getattr(error, "param", None) or ""
    text = str(error).lower()
    return param.startswith("response_format") or any(
        marker in text for marker in ("response_format", "json_object", "json mode")
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def append(path, row):
    path = Path(path)
    with LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def api_settings(kind="chat"):
    """Bind this GPT experiment to RelayRouter's dedicated credentials."""
    from dotenv import dotenv_values
    values = dotenv_values(ROOT / ".env")
    key_name = "TSM_EMBEDDING_API_KEY" if kind == "embedding" else "TSM_JUDGE_API_KEY"
    key = os.environ.get(key_name) or values.get(key_name)
    if not key:
        raise ValueError(f"Set {key_name} for the RelayRouter experiment")
    return {"api_key": key, "base_url": "https://api.relayrouter.ai/v1"}


def client(kind="chat"):
    import httpx
    from openai import OpenAI
    # Match the other working RelayRouter runners: use the shell's HTTPS_PROXY
    # and CA settings. Do not hard-code a proxy from another experiment.
    timeout = httpx.Timeout(300, connect=15, pool=30)
    transport = httpx.Client(trust_env=True, timeout=timeout)
    return OpenAI(**api_settings(kind), http_client=transport, max_retries=0, timeout=timeout)


class API:
    def __init__(self, output):
        self.output = Path(output)
        self.local = threading.local()

    def connection(self, kind):
        if not hasattr(self.local, "clients"):
            self.local.clients = {}
        if kind not in self.local.clients:
            self.local.clients[kind] = client(kind)
        return self.local.clients[kind]

    def reset_connection(self, kind):
        """Discard a broken TLS/proxy connection before reconnecting."""
        previous = getattr(self.local, "clients", {}).pop(kind, None)
        if previous is not None:
            previous.close()

    def call(self, kind, phase, job_id, **kwargs):
        from openai import APIConnectionError
        last_error = None
        for attempt in range(1, 7):
            started = time.perf_counter()
            row = {"phase": phase, "job_id": job_id, "attempt": attempt,
                   "kind": kind, "model_requested": kwargs["model"],
                   "base_url": "https://api.relayrouter.ai/v1"}
            conn = None
            try:
                conn = self.connection(kind)
                method = conn.embeddings.create if kind == "embedding" else conn.chat.completions.create
                response = method(**kwargs)
                usage = response.usage
                row.update(ok=True, model_returned=getattr(response, "model", None),
                           input_tokens=usage.prompt_tokens if usage else None,
                           output_tokens=getattr(usage, "completion_tokens", 0) if usage else None)
                if kind == "chat":
                    # Save complete requests and model output, including native tool follow-ups.
                    row.update(request=json.loads(json.dumps(kwargs, default=lambda x: x.model_dump())),
                               response=response.model_dump(mode="json"))
            except Exception as exc:
                last_error = exc
                row.update(ok=False, error_type=type(exc).__name__, http_status=getattr(exc, "status_code", None))
                chain = []
                cause = exc
                while cause is not None:
                    chain.append(f"{type(cause).__name__}: {cause}")
                    cause = cause.__cause__
                detail = " <- ".join(chain)
                if conn is not None:
                    detail = detail.replace(conn.api_key, "[redacted]")
                row["error_message"] = detail[:1000]
                response = None
            row["seconds"] = time.perf_counter() - started
            append(self.output / "api_calls.jsonl", row)
            if response is not None:
                return response
            if is_content_filter(last_error) or (
                "response_format" in kwargs and is_response_format_rejection(last_error)
            ):
                break
            if isinstance(last_error, APIConnectionError):
                self.reset_connection(kind)
                if attempt < 6:
                    delay = min(5 * 2 ** (attempt - 1), 60)
                    print(f"RelayRouter connection interrupted; reconnecting in {delay}s "
                          f"({attempt}/6, {phase}/{job_id})", flush=True)
                    time.sleep(delay)
            elif attempt < 3:
                time.sleep(2 ** (attempt - 1))
            else:
                break
        if isinstance(last_error, APIConnectionError):
            raise ConnectionFailure(f"RelayRouter connection failed after 6 attempts for {phase}/{job_id}; "
                                    "batch paused, see error_message in api_calls.jsonl") from last_error
        raise RuntimeError(f"API failed for {phase}/{job_id}; see api_calls.jsonl") from last_error

    def chat(self, phase, job_id, prompt, max_tokens=4096, json_mode=False):
        kwargs = dict(model="gpt-4o-mini", temperature=0, messages=[{"role": "user", "content": prompt}],
                      max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.call("chat", phase, job_id, **kwargs)
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise ValueError("Truncated response; request saved for inspection")
        return choice.message.content or ""


def parse_json(text):
    value = text.strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(value)


def run_jobs(path, jobs, operation, workers, *, stop_on=()):
    """Retry incomplete records, preserving every attempted record in JSONL."""
    records = {r["job_id"]: r for r in read_jsonl(path)}
    pending = [j for j in jobs if not records.get(j["job_id"], {}).get("ok")]

    def execute(job):
        row = {"job_id": job["job_id"]}
        try:
            row.update(operation(job), ok=True)
        except Exception as exc:
            row.update(ok=False, error_type=type(exc).__name__)
            if isinstance(exc, ConnectionFailure):
                row["connection_failure"] = True
            if isinstance(exc, stop_on):
                row["batch_stop"] = str(exc)
        append(path, row)
        return row

    connection_failure = False
    batch_stop = None
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(execute, job) for job in pending]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            records[row["job_id"]] = row
            if count % 25 == 0 or count == len(pending) or not row["ok"]:
                print(f"{Path(path).parent.name}/{Path(path).name}: {count}/{len(pending)}, ok={row['ok']}", flush=True)
            if row.get("connection_failure") or row.get("batch_stop"):
                connection_failure = row.get("connection_failure", False)
                batch_stop = row.get("batch_stop")
                for queued in futures:
                    queued.cancel()
                reason = batch_stop or "RelayRouter connection unavailable"
                print(f"{reason}. Cancelling queued jobs. Completed records are retained.", flush=True)
                break
    # Include jobs that were already running when the queue was cancelled.
    records.update({r["job_id"]: r for r in read_jsonl(path)})
    failed = [j["job_id"] for j in jobs if not records.get(j["job_id"], {}).get("ok")]
    write_json(Path(path).with_suffix(".status.json"), {"expected": len(jobs), "failed": failed,
                                                       "status": "complete" if not failed else "incomplete"})
    if failed:
        if batch_stop:
            raise RuntimeError(f"{batch_stop}; {len(failed)} jobs pending in {path}")
        if connection_failure:
            raise ConnectionFailure(f"RelayRouter connection unavailable; {len(failed)} jobs pending in {path}. "
                                    "Fix network/proxy and rerun to resume.")
        raise RuntimeError(f"{len(failed)} incomplete jobs in {path}; rerun to resume")
    return records
