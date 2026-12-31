#!/usr/bin/env python3
"""Recover the source listings printed in the appendices of an AIRR PDF.

This is my own re-implementation (for READING ONLY) of the documented listing
format: a row "FILE <path>", a row "SHA256 <hex>", then rows "NNNN|text"
(new logical line) and "NNNN+text" (continuation of logical line NNNN).
Nothing recovered is executed.  Each recovered file is checked against the
SHA-256 digest printed in the PDF.

usage: extract_embedded.py <raw pdftotext output> <output directory>
"""
import hashlib
import os
import re
import sys


def main():
    src, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    files = {}          # path -> list of logical lines
    digests = {}
    path = None
    number = 0
    with open(src, encoding="utf-8") as fh:
        for raw in fh:
            row = raw.rstrip("\n")
            parts = row.split()
            if len(parts) == 2 and parts[0] == "FILE":
                p = parts[1]
                if not re.fullmatch(r"([A-Za-z0-9_-]+/)?[A-Za-z0-9_.-]+", p) or ".." in p:
                    raise SystemExit("bad file label: %r" % p)
                if p in files:
                    raise SystemExit("repeated file label: %r" % p)
                path = p
                files[path] = []
                number = 0
                continue
            if path and len(parts) == 2 and parts[0] == "SHA256" and len(parts[1]) == 64:
                digests[path] = parts[1]
                continue
            if path and re.match(r"^[0-9]{4}\|", row):
                number += 1
                if int(row[:4]) != number:
                    raise SystemExit("missing line in %s at %s" % (path, row[:4]))
                files[path].append(row[5:])
                continue
            if path and re.match(r"^[0-9]{4}\+", row):
                if int(row[:4]) != number:
                    raise SystemExit("bad continuation in %s" % path)
                files[path][-1] += row[5:]
                continue
    ok = bad = 0
    report = []
    for p, lines in files.items():
        data = ("\n".join(lines) + "\n").encode("utf-8")
        h = hashlib.sha256(data).hexdigest()
        status = "OK" if h == digests.get(p) else "MISMATCH"
        if status == "OK":
            ok += 1
        else:
            bad += 1
        dest = os.path.join(outdir, p)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as out:
            out.write(data)
        report.append("%s  %s  %s  lines=%d" % (status, h, p, len(lines)))
    print("\n".join(report))
    print("files=%d ok=%d mismatch=%d" % (len(files), ok, bad))


if __name__ == "__main__":
    main()
