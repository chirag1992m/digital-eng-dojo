"""Author tool. Builds data/gallery.json and data/refs.json from local clones of Raschka's repositories.
    python tools/build_data.py <folder with the clones> [slugs.txt]     needs pyyaml"""
import json, pathlib, re, subprocess, sys
import yaml
ROOT = pathlib.Path(__file__).resolve().parent.parent / "routes" / "ml_llm"
R = pathlib.Path(sys.argv[1])
slugs = set(open(sys.argv[2]).read().split()) if len(sys.argv) > 2 else None

d = next(yaml.safe_load_all((R / "llm-architecture-gallery/models.yml").read_text()))
out = []
for n, m in d.items():
    s = re.sub(r"[^a-z0-9]+", "-", n.lower()).strip("-")
    fs = m.get("from_scratch")
    out.append(dict(name=n, date=str(m["date"]), org=m["company"], scale=m["scale"], attn=m["attention"], mix=m.get("layer_mix"), kv=m.get("kv_cache_per_token_bf16"),
                    type=m["decoder_type"], note=m["highlight"], concepts=m.get("related_concepts") or [], code=fs.get("url") if isinstance(fs, dict) else fs,
                    url=f"https://sebastianraschka.com/llm-architecture-gallery/models/{s}/" if slugs is None or s in slugs else "https://sebastianraschka.com/llm-architecture-gallery/"))
    if slugs and s not in slugs:
        print("no page for", s)
out.sort(key=lambda m: m["date"])
(ROOT / "data/gallery.json").write_text(json.dumps(out, ensure_ascii=False, indent=0))


def block(lines, i):
    """The def/class starting at line i, with its decorators, up to the next line at the same indent."""
    ind = len(lines[i]) - len(lines[i].lstrip())
    a = i
    while a and lines[a - 1].lstrip().startswith("@"):
        a -= 1
    depth, j = 0, i
    while True:                       # a signature may span lines
        depth += lines[j].count("(") - lines[j].count(")")
        j += 1
        if depth <= 0:
            break
    while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > ind):
        j += 1
    while not lines[j - 1].strip():
        j -= 1
    return a, j


refs, bad = {}, 0
for f in sorted((ROOT / "missions").glob("*/mission.py")):
    ns = {}
    exec(f.read_text(), ns)
    items = []
    for r in ns["META"].get("refs", []):
        repo = R / r["repo"]
        sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        url = f"https://github.com/rasbt/{r['repo']}/blob/{sha}/{r['path']}"
        try:
            src = (repo / r["path"]).read_text()
            code = None
            if r["path"].endswith(".ipynb"):
                for c in json.loads(src)["cells"]:
                    s = "".join(c["source"])
                    if c["cell_type"] == "code" and r["symbol"] in s:
                        L = s.split("\n"); a, b = block(L, next(i for i, l in enumerate(L) if r["symbol"] in l)); code = "\n".join(L[a:b]); break
            else:
                L = src.split("\n")
                i = next(i for i, l in enumerate(L) if r["symbol"] in l)
                a, b = block(L, i)
                if r["path"].endswith(".md"):
                    b = next((k for k in range(i, b) if L[k].startswith("```")), b)
                code = "\n".join(L[a:b]); url += f"#L{a + 1}-L{b}" if not r["path"].endswith(".md") else f"?plain=1#L{a + 1}-L{b}"
            assert code
        except Exception as e:
            print("BAD REF", f.parent.name, r["path"], r["symbol"], type(e).__name__, e); bad += 1; continue
        items.append(dict(repo=r["repo"], path=r["path"], symbol=r["symbol"].rstrip("(:"), note=r.get("note", ""), url=url, code=code))
    refs[f.parent.name] = items
(ROOT / "data/refs.json").write_text(json.dumps(refs, ensure_ascii=False))
print(len(out), "models,", sum(map(len, refs.values())), "refs,", bad, "bad")
