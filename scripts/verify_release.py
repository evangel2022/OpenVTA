#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Lei Meng
"""Verify the public release manifest, license files, docs links/images, and hygiene.

Pure standard library so it can run in GitHub Actions without installing the
project's GPU dependencies. It does not execute the model.
"""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def slug(s: str) -> str:
    s = re.sub(r"[`*_~]", "", s.strip().lower())
    s = re.sub(r"[^\w\s\u4e00-\u9fff-]", "", s)
    return re.sub(r"\s+", "-", s)


def main() -> int:
    errs = []
    # Required license / notice files
    for f in ["LICENSE", "NOTICE", "THIRD-PARTY-NOTICES.md", "LICENSE-NOTICE.md", "README.md", "README.zh-CN.md",
              "docs/INSTALLATION.md", "docs/INSTALLATION.zh-CN.md", "release/RELEASE-NOTES.md",
              "release/RELEASE-MANIFEST.json", "release/SHA256SUMS"]:
        if not (ROOT / f).is_file():
            errs.append("missing required file: " + f)
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8") if (ROOT / "LICENSE").is_file() else ""
    if "Apache License" not in lic or "Version 2.0, January 2004" not in lic:
        errs.append("LICENSE is not the Apache-2.0 text")
    if hashlib.sha256((ROOT / "LICENSE").read_bytes()).hexdigest().upper() != "CFC7749B96F63BD31C3C42B5C471BF756814053E847C10F3EB003417BC523D30":
        errs.append("LICENSE differs from official Apache-2.0 text hash")
    # Release manifest
    man = json.loads((ROOT / "release/RELEASE-MANIFEST.json").read_text(encoding="utf-8"))
    mf = {f["path"]: f for f in man["files"]}
    for f in man["files"]:
        p = ROOT / f["path"]
        if not p.is_file():
            errs.append("manifest missing: " + f["path"]); continue
        if p.stat().st_size != f["bytes"] or sha(p) != f["sha256"]:
            errs.append("manifest mismatch: " + f["path"])
    sums = {}
    for line in (ROOT / "release/SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if "  " in line:
            h, rel = line.split("  ", 1); sums[rel] = h
    for rel, f in mf.items():
        if sums.get(rel) != f["sha256"]:
            errs.append("SHA256SUMS mismatch: " + rel)
    actual = set()
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        if rel.startswith(".git/") or "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
            continue
        if rel in {"release/RELEASE-MANIFEST.json", "release/SHA256SUMS"}:
            continue
        actual.add(rel)
    extra = sorted(actual - set(mf)); missing = sorted(set(mf) - actual)
    if extra: errs.append("unexpected files not in manifest: " + ", ".join(extra[:10]))
    if missing: errs.append("manifest files absent: " + ", ".join(missing[:10]))
    # Forbidden public content
    bad_parts = ["p1/models/", ".venv/", "target/", "build/", "p4/evidence/", "p4/outputs/", "p5/", "release-candidate/", "__pycache__/"]
    bad = [f for f in actual if any(b in f for b in bad_parts) or f.endswith((".safetensors", ".pt", ".whl", ".pyc", ".dll", ".exe"))]
    if bad: errs.append("forbidden files: " + ", ".join(bad[:10]))
    # README / docs links, images, anchors, bilingual links, author/contact, key disclosures
    md_files = [ROOT / "README.md", ROOT / "README.zh-CN.md", ROOT / "docs/INSTALLATION.md", ROOT / "docs/INSTALLATION.zh-CN.md",
                ROOT / "LICENSE-NOTICE.md", ROOT / "THIRD-PARTY-NOTICES.md", ROOT / "release/RELEASE-NOTES.md"]
    heads = {}
    for p in md_files:
        heads[p] = [slug(m.group(2)) for m in re.finditer(r"^(#{1,6})\s+(.*)$", p.read_text(encoding="utf-8"), re.M)]
    for p in md_files:
        t = p.read_text(encoding="utf-8")
        body = re.sub(r"```.*?```", "", t, flags=re.S)
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", body):
            target = m.group(1).strip().split()[0].strip("<>")
            if target.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            path, _, anc = target.partition("#")
            q = (p.parent / unquote(path)).resolve() if path else p
            if not q.exists():
                errs.append(f"broken link in {p.relative_to(ROOT)}: {target}"); continue
            if anc and q.suffix == ".md":
                if q not in heads:
                    heads[q] = [slug(mm.group(2)) for mm in re.finditer(r"^(#{1,6})\s+(.*)$", q.read_text(encoding="utf-8"), re.M)]
                if unquote(anc) not in heads[q]:
                    errs.append(f"broken anchor in {p.relative_to(ROOT)}: {target}")
    en = (ROOT / "README.md").read_text(encoding="utf-8"); zh = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    for token in ["Apache", "Lei Meng", "evangel2022@163.com", "527.166", "531.201", "539.650", "531.474", "549.875", "1.158", "500", "FAILED_SAFE", "README.zh-CN.md"]:
        if token not in en: errs.append("README.md missing: " + token)
    for token in ["Apache", "Lei Meng", "evangel2022@163.com", "527.166", "531.201", "539.650", "531.474", "549.875", "1.158", "500", "FAILED_SAFE", "README.md"]:
        if token not in zh: errs.append("README.zh-CN.md missing: " + token)
    for token in ["NO_LICENSE_GRANTED", "no open-source license has been granted", "WAITING FOR HUMAN REVIEW", "publication pending"]:
        for name, txt in [("README.md", en), ("README.zh-CN.md", zh), ("LICENSE-NOTICE.md", (ROOT / "LICENSE-NOTICE.md").read_text(encoding="utf-8"))]:
            if token in txt: errs.append(f"stale license/status text in {name}: {token}")
    # SPDX coverage for project source files
    src_suffix = {".py", ".rs", ".cpp", ".h", ".hpp", ".ps1"}
    missing_spdx = []
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in src_suffix and ".git" not in p.parts and "p4/evidence" not in str(p):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            if rel.startswith(("scripts/", "crates/", "python/", "native/", "p4/", "p2/", "tests/")):
                if "SPDX-License-Identifier: Apache-2.0" not in p.read_text(encoding="utf-8", errors="ignore"):
                    missing_spdx.append(rel)
    if missing_spdx: errs.append("source files missing SPDX: " + ", ".join(missing_spdx[:15]))
    out = {"ok": not errs, "files_in_manifest": len(man["files"]), "manifest_total_bytes": man["total_bytes"], "actual_files": len(actual),
           "license_sha256": sha(ROOT / "LICENSE").upper() if (ROOT / "LICENSE").is_file() else None,
           "links_images_checked": len(md_files), "errors": errs}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if not errs else 1


if __name__ == "__main__":
    raise SystemExit(main())
