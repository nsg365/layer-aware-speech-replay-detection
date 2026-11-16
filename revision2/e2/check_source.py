"""
Round 2, E2: static checks on paper/main.tex (no compile): duplicate labels, undefined refs/cites, every \\ref's
target type, multiplication signs not written with \\times, table footnote marks vs footnote text, stray '~',
unbalanced () [] and $ per paragraph, doubled words, hyphen vs en dash in numeric ranges, decimal precision per
table column, and E6 anonymity greps. Prints findings; writes revision2/e2/findings.md.
  btp7thSem/bin/python revision2/e2/check_source.py
"""
import os
import re
import collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEX = os.path.join(ROOT, "paper", "main.tex")
BIB = os.path.join(ROOT, "paper", "refs.bib")
OUT = os.path.join(ROOT, "revision2", "e2", "findings.md")


def strip_comments(s):
    return "\n".join(l.split("%")[0] if not l.lstrip().startswith("%") else "" for l in s.replace("\\%", "\x00").splitlines()).replace("\x00", "\\%")


def main():
    raw = open(TEX).read()
    s = strip_comments(raw)
    lines = s.splitlines()
    F = []  # (category, line, text)
    def add(cat, ln, txt): F.append((cat, ln, txt))

    labels = collections.Counter(re.findall(r"\\label\{([^}]*)\}", s))
    for k, n in labels.items():
        if n > 1: add("duplicate label", 0, k)
    label_env = {}
    for m in re.finditer(r"\\begin\{(table\*?|figure\*?)\}.*?\\label\{([^}]*)\}.*?\\end\{\1\}", s, re.S):
        label_env[m.group(2)] = m.group(1).rstrip("*")
    for m in re.finditer(r"\\(?:ref|eqref)\{([^}]*)\}", s):
        k = m.group(1); ln = s[:m.start()].count("\n") + 1
        if k not in labels: add("undefined ref", ln, k); continue
        ctx = s[max(0, m.start() - 12):m.start()]
        env = label_env.get(k)
        if env and (("Table" in ctx and env != "table") or ("Figure" in ctx and env != "figure")):
            add("ref type mismatch", ln, f"{ctx.strip()}~\\ref{{{k}}} -> {env}")
        if k.startswith("sec:") and not re.search(r"Section~?$", ctx): add("ref wording", ln, f"'{ctx.strip()}' before \\ref{{{k}}}")
    bib = open(BIB).read()
    for m in re.finditer(r"\\cite\{([^}]*)\}", s):
        for k in m.group(1).split(","):
            if "{" + k.strip() + "," not in bib: add("undefined citation", s[:m.start()].count("\n") + 1, k)

    for i, l in enumerate(lines, 1):
        for m in re.finditer(r"\d\s*(?:x|×)\s*\d", l): add("multiplication without \\times", i, l[max(0, m.start() - 20):m.end() + 20])
        if re.search(r"(?<![\\\w])~(?=\s)|(?<=\s)~(?![\w\\$\\(])", l): add("stray ~", i, l[:120])
        for m in re.finditer(r"\b(\w+)\s+\1\b", l):
            if m.group(1).lower() not in ("that", "had", "is"): add("doubled word", i, m.group(0))
        for m in re.finditer(r"(?<![\w$])(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)(?![\w])", l):
            if "\\cite" not in l and "label" not in l and "L0-" not in l: add("hyphen in numeric range (use --)", i, m.group(0))
        body = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", "", l)
        if body.count("(") != body.count(")"): add("unbalanced ()", i, l[:120])
        if body.count("[") != body.count("]"): add("unbalanced []", i, l[:120])
        if l.count("$") % 2: add("odd number of $", i, l[:120])

    marks = re.findall(r"\^\{\\dagger\}|\\dagger", s)
    foot = re.findall(r"\\multicolumn\{\d+\}\{l\}\{\\footnotesize\s*\$\^\{\\dagger\}\$", s)
    if marks and not foot: add("footnote mark without text", 0, f"{len(marks)} dagger marks, 0 footnote lines")
    for m in re.finditer(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}", s, re.S):
        ln = s[:m.start()].count("\n") + 1
        rows = [r for r in m.group(2).split("\\\\") if "&" in r and "multicolumn" not in r]
        cols = collections.defaultdict(set)
        for r in rows:
            for j, cell in enumerate(r.split("&")):
                for num in re.findall(r"(?<![\w.])\d+\.(\d+)(?![\w.])", cell):
                    cols[j].add(len(num))
        for j, prec in cols.items():
            if len(prec) > 1: add("mixed decimal precision in a table column", ln, f"column {j + 1}: decimals {sorted(prec)}")

    # E6: anonymity
    for pat in ("Nihar", "Sagar", "Dileep", "IIT", "Mandi", "nsg365", "@", "/Users/", "home/user", "nihar_sagar"):
        for i, l in enumerate(raw.splitlines(), 1):
            if pat in l and not l.lstrip().startswith("%"): add("anonymity", i, f"'{pat}' in: {l[:100]}")
    ack = re.search(r"\\section\*\{\\uppercase\{Acknowledgements\}\}", s)
    add("anonymity", 0, "acknowledgements section active in source" if ack else "acknowledgements commented out: OK")

    with open(OUT, "w") as f:
        f.write("# E2/E6 static checks on paper/main.tex\n\n| Category | Line | Text |\n|---|---|---|\n")
        for cat, ln, txt in F:
            f.write(f"| {cat} | {ln or ''} | `{txt.replace('|', '\\|')}` |\n")
    for cat, ln, txt in F:
        print(f"{cat:<40} {ln:>4}  {txt}")
    print(f"\n{len(F)} findings -> {OUT}")


if __name__ == "__main__":
    main()
