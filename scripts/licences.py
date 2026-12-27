#!/usr/bin/env python3
"""Write assets/licences.txt: the licence texts of everything inside aipro's program, which
`aipro --licences` prints. Run it after a change of Cargo.lock (a test says when it is stale)."""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets/licences.txt"
NAMES = ("license", "licence", "copying", "notice", "unlicense", "copyright")
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""


def shipped(meta: dict) -> list[dict]:
    """The outside packages the launcher is built from (no tests, no build scripts)."""
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    todo, seen = [next(p["id"] for p in meta["packages"] if p["name"] == "aipro-app")], set()
    while todo:
        if (i := todo.pop()) not in seen:
            seen.add(i)
            todo += [d["pkg"] for d in nodes[i]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
    return sorted((packages[i] for i in seen if packages[i]["source"]), key=lambda p: (p["name"], p["version"]))


def texts(p: dict) -> list[str]:
    """Its licence texts: Apache-2.0's alone (and its notices) where that is one of a free choice."""
    folder = Path(p["manifest_path"]).parent
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.name.lower().startswith(NAMES))
    if "AND" not in p["license"] and "Apache-2.0" in p["license"]:
        apache = [f for f in files if "apache" in f.name.lower()]
        files = apache + [f for f in files if f.name.lower().startswith("notice")] if apache else files
    found = [f.read_text(errors="replace") for f in files]
    if not found:
        assert "MIT" in p["license"], f"{p['name']}: no licence text, and not MIT: add it by hand"
        found = [f"Copyright (c) {re.sub(r' *<[^>]*>', '', ', '.join(p['authors'])) or 'the ' + p['name'] + ' authors'}\n\n{MIT}"]
    return found


def main() -> None:
    meta = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", "x86_64-unknown-linux-gnu"],
        cwd=ROOT))
    packages = shipped(meta)
    by_text: dict[str, tuple[str, list[str]]] = {}

    def add(who: str, text: str) -> None:
        clean = "\n".join(line.rstrip() for line in text.replace("\f", "").strip("\n").splitlines())
        by_text.setdefault(re.sub(r"\s+", " ", clean).strip(), (clean, []))[1].append(who)

    for p in packages:
        for text in texts(p):
            add(f"{p['name']} {p['version']}", text)
    add("the Rust standard library", (ROOT / "LICENSE").read_text())
    add("EchoMimic (Ant Group), its Python files", (ROOT / "crates/engines/py/media/vendor/echomimic/LICENSE.txt").read_text())
    add("the Qwen4 expert profile of TensorFold", (ROOT / "crates/engines/assets/qwen4exp-40x256.prof.LICENSE").read_text())
    locked = (ROOT / "Cargo.lock").read_text().count("[[package]]")
    head = [
        "aipro is licensed under Apache-2.0. Its program contains the software below, each under its own",
        "licence. Engines and models are not in it: they come under their own licences when downloaded.",
        "",
        f"Made by scripts/licences.py from Cargo.lock ({locked} packages).",
        "",
        *(f"- {p['name']} {p['version']}: {p['license']}" for p in packages),
    ]
    blocks = ["=" * 80 + "\n" + "\n".join(who) + "\n" + "-" * 80 + "\n" + text for text, who in by_text.values()]
    OUT.write_text("\n".join(head) + "\n\n" + "\n\n".join(blocks) + "\n")
    print(f"{OUT.relative_to(ROOT)}: {len(packages)} packages, {len(by_text)} texts, {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
