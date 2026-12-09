"""End-to-end checks of a running cohear_server: every route, the error replies, model switching and streams.

  python -I tools/server/smoke_test.py [--url http://127.0.0.1:8080] [--switch]

--switch also loads other models (the 2B in bf16 on the GPU, which a 4 GB card refuses, then nano on the CPU in
int8) and loads the original model back at the end. Uses only the standard library.
"""

import argparse
import array
import json
import pathlib
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave

NANO = "cohere-transcribe-2.0-nano"
BIG = "cohere-transcribe-2.0"
CLIP = pathlib.Path("models/cohere-transcribe-2.0-nano/tests/audio/en_us-1852__row_000300.wav")
LONG = pathlib.Path("testdata/en_5min-concat.wav")

failures = []


def check(condition, what):
    print(("  ok   " if condition else "  FAIL ") + what)
    if not condition:
        failures.append(what)


def call(url, method="GET", body=None, headers=None, timeout=600):
    request = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
            status = response.status
            kind = response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:
        data = error.read()
        status = error.code
        kind = error.headers.get("Content-Type", "")
    if "json" in kind and data:
        return status, json.loads(data)
    return status, data.decode("utf-8", "replace")


def post_json(url, value):
    return call(url, "POST", json.dumps(value).encode(), {"Content-Type": "application/json"})


def pcm16_floats(path):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        rate = w.getframerate()
        samples = array.array("h", w.readframes(w.getnframes()))
    return array.array("f", (s / 32768.0 for s in samples)), rate


def wait_ready(url, seconds=120):
    deadline = time.time() + seconds
    while time.time() < deadline:
        status, health = call(url + "/v1/health")
        if health["status"] != "loading":
            return health
        time.sleep(0.25)
    return health


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--switch", action="store_true")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    print("health and models")
    health = wait_ready(url)
    check(health["status"] == "ready", "a model is ready: " + json.dumps(health.get("model", {}).get("name")))
    original = health["model"]
    status, models = call(url + "/v1/models")
    names = [m["name"] for m in models["models"]]
    check(status == 200 and original["name"] in names, "/v1/models lists the loaded model")
    # clients resolve localhost to ::1 first; a server on IPv4 only costs them seconds per request on Windows
    parsed = urllib.parse.urlsplit(url)
    if parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        for host in ("localhost", "[::1]", "127.0.0.1"):
            started = time.time()
            try:
                status, _ = call("http://%s:%d/v1/health" % (host, parsed.port or 80), timeout=5)
            except OSError:
                status = 0
            elapsed = time.time() - started
            check(status == 200 and elapsed < 0.5, "%s answers in %.0f ms" % (host, elapsed * 1000))

    print("web page")
    for path, kind in [("/", "text/html"), ("/style.css", "text/css"), ("/app.js", "text/javascript"),
                       ("/favicon.svg", "image/svg+xml")]:
        request = urllib.request.Request(url + path)
        with urllib.request.urlopen(request) as response:
            check(response.status == 200 and response.headers["Content-Type"].startswith(kind),
                  "%s is served as %s" % (path, kind))
    for path in ["/nothing.html", "/..%2Fapi.cpp", "/web/index.html"]:
        status, _ = call(url + path)
        check(status == 404, "%s -> 404" % path)

    print("transcription")
    wav = CLIP.read_bytes()
    status, by_wav = call(url + "/v1/transcriptions?language=en&tokens=1", "POST", wav, {"Content-Type": "audio/wav"})
    check(status == 200 and by_wav["text"], "WAV body: " + by_wav.get("text", "")[:60])
    floats, rate = pcm16_floats(CLIP)
    status, by_raw = call(url + "/v1/transcriptions?language=en&tokens=1&sample_rate=%d" % rate, "POST",
                          floats.tobytes(), {"Content-Type": "application/octet-stream"})
    check(status == 200 and by_raw["tokens"] == by_wav["tokens"], "raw float32 body gives the WAV's tokens")

    print("errors")
    for what, (method, path, body, headers), expected in [
        ("unknown route", ("GET", "/v1/nothing", None, {}), 404),
        ("no Prometheus endpoint", ("GET", "/metrics", None, {}), 404),
        ("unsupported language", ("POST", "/v1/transcriptions?language=xx", wav, {"Content-Type": "audio/wav"}), 400),
        ("bad mode", ("POST", "/v1/transcriptions?mode=loud", wav, {"Content-Type": "audio/wav"}), 400),
        ("not a WAV", ("POST", "/v1/transcriptions", b"RIFF....nonsense", {"Content-Type": "audio/wav"}), 400),
        ("unsupported media type", ("POST", "/v1/transcriptions", b"x", {"Content-Type": "text/plain"}), 415),
        ("odd float32 length", ("POST", "/v1/transcriptions", b"abc", {"Content-Type": "application/octet-stream"}), 400),
        ("unknown model", ("POST", "/v1/models/load", b'{"model": "nope"}', {"Content-Type": "application/json"}), 404),
        ("model as a path", ("POST", "/v1/models/load", b'{"model": "../models/x"}', {"Content-Type": "application/json"}), 404),
        ("bad JSON", ("POST", "/v1/models/load", b'{"model": ', {"Content-Type": "application/json"}), 400),
        ("bad device", ("POST", "/v1/models/load", b'{"model": "%s", "device": "tpu"}' % NANO.encode(), {}), 400),
        ("unknown stream", ("GET", "/v1/streams/123", None, {}), 404),
        ("sample outside the directory", ("GET", "/v1/samples/..%2F..%2Fconfig.json", None, {}), 404),
    ]:
        status, reply = call(url + path, method, body, headers)
        check(status == expected and isinstance(reply, dict) and "error" in reply,
              "%s -> %d (%s)" % (what, status, reply["error"]["message"][:50] if isinstance(reply, dict) and "error" in reply else reply))
    host, port = urllib.parse.urlsplit(url).hostname, urllib.parse.urlsplit(url).port
    with socket.create_connection((host, port)) as s:
        s.sendall(b"POST /v1/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999\r\n\r\n")
        reply = s.recv(4096).decode()
    check(reply.startswith("HTTP/1.1 413"), "oversized body -> 413")

    print("stream")
    status, stream = post_json(url + "/v1/streams", {"language": "en", "sample_rate": rate})
    check(status == 201 and stream["id"], "open a stream")
    step = rate // 4
    for at in range(0, len(floats), step):
        chunk = floats[at:at + step]
        end = at + step >= len(floats)
        status, view = call(url + "/v1/streams/%s/audio%s" % (stream["id"], "?end=1" if end else ""), "POST",
                            chunk.tobytes(), {"Content-Type": "application/octet-stream"})
        time.sleep(0.02)
    deadline = time.time() + 60
    while not view["done"] and time.time() < deadline:
        time.sleep(0.1)
        status, view = call(url + "/v1/streams/" + stream["id"])
    check(view["done"] and view["passes"] > 0, "stream finishes after %d passes: %s" % (view["passes"], view["text"][:60]))
    status, _ = call(url + "/v1/streams/" + stream["id"], "DELETE")
    check(status == 204, "delete the stream")

    print("a stream stays responsive during a long upload")
    if LONG.exists():
        status, stream = post_json(url + "/v1/streams", {"language": "en", "sample_rate": rate})
        long_result = {}
        upload = threading.Thread(target=lambda: long_result.update(reply=call(
            url + "/v1/transcriptions?language=en", "POST", LONG.read_bytes(), {"Content-Type": "audio/wav"})))
        upload.start()
        time.sleep(0.3)
        slowest = 0.0
        while upload.is_alive():
            started = time.time()
            call(url + "/v1/streams/%s/audio" % stream["id"], "POST", floats[:step].tobytes(),
                 {"Content-Type": "application/octet-stream"})
            call(url + "/v1/metrics")
            slowest = max(slowest, time.time() - started)
            time.sleep(0.25)
        upload.join()
        status, reply = long_result["reply"]
        check(status == 200 and reply["chunks"] > 1, "5-minute upload: %d chunks in %.1f s" % (
            reply.get("chunks", 0), reply.get("timing", {}).get("processing_seconds", 0)))
        check(slowest < 0.5, "stream push + metrics answered within %.0f ms while it ran" % (slowest * 1000))
        call(url + "/v1/streams/" + stream["id"], "DELETE")

    print("metrics")
    status, m = call(url + "/v1/metrics")
    check(status == 200 and m["files"]["count"] > 0 and m["files"]["speed"] > 0 and m["live"]["passes"] > 0
          and m["live"]["pass_p50_seconds"] > 0 and m["memory"]["process_bytes"] > 0,
          "/v1/metrics: %d files at %.0fx, %d passes, median pass %.0f ms" % (
              m["files"]["count"], m["files"]["speed"], m["live"]["passes"], m["live"]["pass_p50_seconds"] * 1000))

    if args.switch:
        print("model switching")
        status, reply = post_json(url + "/v1/models/load", {"model": BIG, "device": "cuda", "precision": "bf16"})
        check(status == 202 and reply["status"] == "loading", "start loading the 2B in bf16 on the GPU")
        status, reply = call(url + "/v1/transcriptions", "POST", wav, {"Content-Type": "audio/wav"})
        check(status == 503, "a transcription during the load -> 503")
        status, reply = post_json(url + "/v1/models/load", {"model": NANO})
        check(status == 409, "a second load during the load -> 409")
        health = wait_ready(url)
        check(health["status"] == "ready" and health["load_error"] and health["model"]["name"] == original["name"],
              "it fails cleanly and the previous model is back: " + (health["load_error"] or "")[:70])

        post_json(url + "/v1/models/load", {"model": NANO, "device": "cpu", "precision": "int8"})
        health = wait_ready(url)
        check(health["status"] == "ready" and health["model"]["device"] == "cpu" and not health["load_error"],
              "switch to nano on the CPU in int8")
        status, reply = call(url + "/v1/transcriptions?language=en", "POST", wav, {"Content-Type": "audio/wav"})
        check(status == 200 and reply["model"]["precision"] == "int8", "transcribe with it")

        post_json(url + "/v1/models/load", {"model": BIG, "device": "cuda", "precision": "int8"})
        health = wait_ready(url)
        check(health["status"] == "ready" and health["model"]["name"] == BIG,
              "switch to the 2B on the GPU in int8 (%.0f MB on the GPU)" % (health["model"]["gpu_memory_bytes"] / 2**20))
        status, reply = call(url + "/v1/transcriptions?language=en", "POST", wav, {"Content-Type": "audio/wav"})
        check(status == 200, "transcribe with it: " + reply.get("text", "")[:60])

        post_json(url + "/v1/models/load", {"model": original["name"], "device": original["device"],
                                            "precision": original["precision"]})
        health = wait_ready(url)
        check(health["status"] == "ready" and health["model"]["name"] == original["name"] and
              health["model"]["device"] == original["device"], "back to the original model")
        status, reply = call(url + "/v1/transcriptions?language=en&tokens=1", "POST", wav, {"Content-Type": "audio/wav"})
        check(status == 200 and reply["tokens"] == by_wav["tokens"], "same tokens as before the switches")

    print("%d failed" % len(failures) if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
