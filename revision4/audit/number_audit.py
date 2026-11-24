"""
Round 4 (copy of revision3/audit/number_audit.py; remapped SpeechBrain outputs replace the originals) final check (copy of revision2/e5/number_audit.py with the round-2/3 records added, and table cells also
checked against the records): every number in the prose of paper/main.tex (abstract, intro, body, conclusions; not in tables or
comments) is checked against (a) every table cell of main.tex and (b) every numeric value in the result records
(outputs/*.json, revision/*/results.json, revision/*/paired.json, revision/p3/*.json, revision/step1/*.json,
revision/p6/*.json, revision/p8/p8b.json, revision/p10/probe.json), at the paper's rounding (1 or 2 decimals).
Numbers that match nothing are listed for manual checking. Also lists the corpus/device name variants used.
  btp7thSem/bin/python revision2/e5/number_audit.py   (writes revision2/e5/audit.md)
"""
import os
import re
import json
import glob
import collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEX = os.path.join(ROOT, "paper", "main.tex")
OUT = os.path.join(ROOT, "revision4", "audit", "audit.md")
REMAP = os.path.join(ROOT, "revision4", "remapped")


def sub(f):  # round 4: an output rerun on the SpeechBrain runs replaces the original
    r = os.path.join(REMAP, os.path.relpath(f, ROOT))
    return r if os.path.exists(r) else f

SKIP = {"2017", "2019", "2021", "2025", "2026", "2023", "2022", "2020", "2018", "1,000", "1000", "16", "12", "10", "0", "1", "2", "3", "4", "5", "6", "8", "13", "9", "27", "24", "23", "42", "40", "30", "50", "100", "95", "90", "0.5", "4", "64", "512", "192", "120", "0.1"}


def strip_comments(s):
    return "\n".join(l.split("%")[0] if not l.lstrip().startswith("%") else "" for l in s.replace("\\%", "\x00").splitlines()).replace("\x00", "\\%")


def walk(o, acc):
    if isinstance(o, dict):
        for v in o.values(): walk(v, acc)
    elif isinstance(o, list):
        for v in o: walk(v, acc)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        acc.add(round(float(o), 2)); acc.add(round(float(o), 1)); acc.add(round(float(o)))
    elif isinstance(o, str):
        for m in re.findall(r"-?\d+\.\d+", o): acc.add(round(float(m), 2)); acc.add(round(float(m), 1))


def main():
    s = strip_comments(open(TEX).read())
    tables = "".join(m.group(0) for m in re.finditer(r"\\begin\{tabular\}.*?\\end\{tabular\}", s, re.S))
    prose = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", s, flags=re.S)
    prose = re.sub(r"\\caption\{.*?\}\n", "", prose)
    table_vals = {float(x) for x in re.findall(r"(?<![\w.])-?\d+\.\d+(?![\w.])", tables)}
    table_vals |= {float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?![\w.])", tables)}
    rec = set()
    files = glob.glob(os.path.join(ROOT, "outputs", "*.json")) + glob.glob(os.path.join(ROOT, "revision", "*", "*.json")) + \
        glob.glob(os.path.join(ROOT, "revision", "step1", "*.json")) + glob.glob(os.path.join(ROOT, "revision2", "*", "*.json"))
    files += glob.glob(os.path.join(ROOT, "revision4", "*.json")) + glob.glob(os.path.join(ROOT, "revision4", "analysis", "*.json"))
    for f in map(sub, files):
        try: walk(json.load(open(f)), rec)
        except Exception: pass
    files3 = glob.glob(os.path.join(ROOT, "revision3", "*", "*.json"))
    for f in map(sub, files3):
        try: walk(json.load(open(f)), rec)
        except Exception: pass
    for f in (glob.glob(os.path.join(ROOT, "revision", "*", "*.md")) + glob.glob(os.path.join(ROOT, "revision", "step1", "*.md"))
              + glob.glob(os.path.join(ROOT, "revision2", "*", "*.md")) + glob.glob(os.path.join(ROOT, "revision3", "*", "*.md"))
              + glob.glob(os.path.join(ROOT, "revision4", "analysis", "*.md"))):
        for m in re.findall(r"-?\d+\.\d+", open(sub(f)).read()): rec.add(round(float(m), 2)); rec.add(round(float(m), 1))
    unmatched, matched = [], 0
    for m in re.finditer(r"(?<![\w.\-])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)(?![\w.])", prose):
        txt = m.group(1)
        if txt in SKIP: continue
        v = float(txt.replace(",", ""))
        ctx = prose[max(0, m.start() - 60):m.end() + 40].replace("\n", " ")
        ok = v in table_vals or v in rec or round(v, 1) in rec or (v >= 100 and v in table_vals)
        if "." in txt and len(txt.split(".")[1]) == 1:  # 1-decimal prose value: accept 2-decimal source rounding to it
            ok = ok or any(abs(round(x, 1) - v) < 1e-9 for x in table_vals)
        if ok: matched += 1
        else: unmatched.append((txt, ctx))
    tab_unmatched = []
    for t in sorted({x for x in re.findall(r"(?<![\w.])-?\d+\.\d+(?![\w.])", tables)}):
        v = float(t)
        if not (v in rec or round(v, 1) in rec or abs(v) in rec or round(abs(v), 2) in rec):
            tab_unmatched.append(t)
    names = collections.Counter(re.findall(r"ASVspoof ?20\d\d(?: V2| PA)?|20\d\d V2|20\d\d PA|ReMASC(?: Core| Eval)?|SRS-X\d+|ATH-AD700X|iPod(?: Touch)?|DT ?770|RLS|2021 PA (?:real|simulated|trim|notrim)", prose))
    with open(OUT, "w") as f:
        f.write(f"# E5 number audit\n\nProse numbers checked: {matched + len(unmatched)}; matched a table cell or a record: {matched}; "
                f"unmatched (manual check): {len(unmatched)}\n\n| Value | Context |\n|---|---|\n")
        for txt, ctx in unmatched: f.write(f"| {txt} | …{ctx.replace('|', '/')}… |\n")
        f.write(f"\n## Table cells (decimals) matching no record: {len(tab_unmatched)}\n\n" + ", ".join(tab_unmatched) + "\n")
        f.write("\n## Corpus / device name variants in prose\n\n| Name | Count |\n|---|---|\n")
        for n, c in names.most_common(): f.write(f"| {n} | {c} |\n")
    print(open(OUT).read())


if __name__ == "__main__":
    main()
