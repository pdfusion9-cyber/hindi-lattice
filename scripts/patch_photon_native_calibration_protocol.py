#!/usr/bin/env python3
"""Apply a narrowly versioned stdout-JSON compatibility patch to pinned PHOTON."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

EXPECTED_GIT_BLOB_SHA = "062a67ba4e34c6c943e4164d7b813fd7221bad86"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: patch_photon_native_calibration_protocol.py PATH_TO_calibrate_native.py")

    path = Path(sys.argv[1])
    original = path.read_bytes()
    blob = hashlib.sha1(
        b"blob " + str(len(original)).encode("ascii") + b"\\0" + original
    ).hexdigest()
    if blob != EXPECTED_GIT_BLOB_SHA:
        raise SystemExit(
            f"Refusing to patch unexpected PHOTON calibrate_native.py: git blob {blob}"
        )

    source = original.decode("utf-8")
    source = source.replace(
        "import subprocess\\nimport tempfile\\n",
        "import subprocess\\nimport tempfile\\n",
    )
    source = source.replace(
        "def train(args, source, source_sha, output):\\n"
        "    chunk, prefix, rank = args.chunk, args.prefix, args.rank\\n",
        "def train(args, source, source_sha, output):\\n"
        "    protocol_noise = []\\n"
        "    chunk, prefix, rank = args.chunk, args.prefix, args.rank\\n",
        1,
    )

    old = (
        "                result = json.loads(line)\\n"
        "                if \\"error\\" in result:\\n"
        "                    raise ValueError(result[\\"error\\"])\\n"
        "                return result[\\"nll\\"]\\n"
    )
    new = (
        "                decoder = json.JSONDecoder()\\n"
        "                payload = line.lstrip()\\n"
        "                start = payload.find(\\"{\\")\\n"
        "                if start < 0:\\n"
        "                    protocol_noise.append({\\"line\\": payload[:1000], \\"kind\\": \\"no-json-object\\"})\\n"
        "                    raise ValueError(\\"native calibration worker returned no JSON object: \\" + payload[:500])\\n"
        "                try:\\n"
        "                    result, end = decoder.raw_decode(payload, start)\\n"
        "                except json.JSONDecodeError as error:\\n"
        "                    raise ValueError(\\"native calibration worker returned malformed JSON: \\" + payload[:1000]) from error\\n"
        "                if not isinstance(result, dict) or not (\\"nll\\" in result or \\"error\\" in result):\\n"
        "                    protocol_noise.append({\\"line\\": payload[:1000], \\"kind\\": \\"unexpected-json-record\\"})\\n"
        "                    raise ValueError(\\"native calibration worker JSON response lacks nll/error fields\\")\\n"
        "                prefix_text = payload[:start].strip()\\n"
        "                suffix_text = payload[end:].strip()\\n"
        "                if suffix_text:\\n"
        "                    try:\\n"
        "                        decoder.raw_decode(suffix_text)\\n"
        "                    except json.JSONDecodeError:\\n"
        "                        protocol_noise.append({\\"suffix\\": suffix_text[:1000], \\"kind\\": \\"trailing-non-json-output\\"})\\n"
        "                    else:\\n"
        "                        raise ValueError(\\"native calibration worker emitted multiple JSON objects on one line\\")\\n"
        "                if prefix_text:\\n"
        "                    protocol_noise.append({\\"prefix\\": prefix_text[:1000], \\"kind\\": \\"leading-non-json-output\\"})\\n"
        "                if \\"error\\" in result:\\n"
        "                    raise ValueError(result[\\"error\\"])\\n"
        "                return result[\\"nll\\"]\\n"
    )
    if source.count(old) != 1:
        raise SystemExit("Expected native calibration JSON parser block was not found exactly once")
    source = source.replace(old, new, 1)

    audit_anchor = (
        '             "train_sha256": digest(args.train), "validation_sha256": digest(args.validation)}\\n'
    )
    audit_replacement = (
        '             "train_sha256": digest(args.train), "validation_sha256": digest(args.validation),\\n'
        '             "worker_stdout_protocol_noise": protocol_noise}\\n'
    )
    if source.count(audit_anchor) != 1:
        raise SystemExit("Expected calibration audit block was not found exactly once")
    source = source.replace(audit_anchor, audit_replacement, 1)

    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")
    print("Applied checked PHOTON native calibration stdout parser patch.")


if __name__ == "__main__":
    main()
