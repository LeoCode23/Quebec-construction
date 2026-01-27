import os, re, sys, json, math, time, shutil, unicodedata, subprocess
from pathlib import Path
from collections import Counter, defaultdict

def _env_int(k, d):
    try: return int(os.environ.get(k, d))
    except: return d

def _env_bool(k, d):
    v = os.environ.get(k)
    if v is None: return d
    return v.strip().lower() in {"1","true","yes","y","on"}

MIN_TF = _env_int("MIN_TF", 100)
TOP_K_TFIDF = _env_int("TOP_K_TFIDF", 250)
ENABLE_TFIDF = _env_bool("ENABLE_TFIDF", True)
MAX_LINKS_TOTAL = _env_int("MAX_LINKS_TOTAL", 80)
MAX_LINKS_PER_TERM = _env_int("MAX_LINKS_PER_TERM", 2)
NGRAM_MAX = _env_int("NGRAM_MAX", 1)

STOP_FR = {
    "a","à","alors","au","aucuns","aussi","autre","avant","avec","avoir","bon","car","ce","cela","ces","ceux",
    "chaque","ci","comme","comment","dans","de","des","du","dedans","dehors","depuis","devrait","doit","donc",
    "dos","début","elle","elles","en","encore","essai","est","et","eu","fait","faites","fois","font","hors","ici",
    "il","ils","je","juste","la","le","les","leur","là","ma","maintenant","mais","mes","mine","moins","mon","mot",
    "même","ni","nommés","notre","nous","ou","où","par","parce","pas","peut","peu","plupart","pour","pourquoi",
    "quand","que","quel","quelle","quelles","quels","qui","sa","sans","ses","seulement","si","sien","son","sont",
    "sous","soyez","sujet","sur","ta","tandis","tellement","tels","tes","ton","tous","tout","trop","très","tu",
    "un","une","valeur","voie","voient","vont","votre","vous","vu","ça","étaient","état","étions","été","être",
}

RE_FRONT = re.compile(r"(?s)\A---\n.*?\n---\n")
RE_FENCED = re.compile(r"(?s)(```.*?```|~~~.*?~~~)")
RE_INLINE = re.compile(r"`[^`]*`")
RE_MDLINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
RE_WIKIL = re.compile(r"\[\[([^\]]+)\]\]")
RE_HTML = re.compile(r"<[^>]+>")
RE_IMG = re.compile(r"!\[[^\]]*\]\([^)]+\)")
RE_SENT = re.compile(r"(?<=[\.\!\?])\s+")
RE_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ'\-]{1,}")

def strip_acc(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def norm_key(s):
    s = strip_acc(s.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s

def lex_norm(token):
    t = norm_key(token)
    if len(t) > 4 and t.endswith("s"): t = t[:-1]
    if len(t) > 6 and t.endswith("aux"): t = t[:-3] + "al"
    return t

def slugify(s):
    s2 = strip_acc(s.lower())
    s2 = re.sub(r"[^a-z0-9]+", "-", s2).strip("-")
    s2 = re.sub(r"-{2,}", "-", s2)
    return s2 or "terme"

def safe_read(p):
    return p.read_text(encoding="utf-8", errors="replace")

def safe_write(p, s):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s, encoding="utf-8", errors="strict")

def clean_md(md):
    md2 = RE_FRONT.sub("", md)
    md2 = RE_FENCED.sub(" ", md2)
    md2 = RE_INLINE.sub(" ", md2)
    md2 = RE_MDLINK.sub(r"\1", md2)
    def _wk(m):
        inner = m.group(1)
        return inner.split("|",1)[1] if "|" in inner else inner
    md2 = RE_WIKIL.sub(_wk, md2)
    md2 = RE_HTML.sub(" ", md2)
    md2 = RE_IMG.sub(" ", md2)
    md2 = re.sub(r"\s+", " ", md2).strip()
    return md2

def extract_title(md, fallback):
    md2 = RE_FRONT.sub("", md)
    for line in md2.splitlines():
        if line.startswith("# "):
            t = line[2:].strip()
            return t or fallback
    return fallback

def ensure_sklearn():
    if not ENABLE_TFIDF:
        return None
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        return TfidfVectorizer
    except Exception:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "scikit-learn"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            return None
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        return TfidfVectorizer
    except Exception:
        return None

def list_md_files(main_dir, exclude_parts):
    out = []
    for p in main_dir.rglob("*.md"):
        if any(part in exclude_parts for part in p.parts):
            continue
        out.append(p)
    return sorted(out)

# --- PDF (Niveau 1) ---

def list_pdf_files(main_dir, exclude_parts):
    out = []
    for p in main_dir.rglob("*.pdf"):
        if any(part in exclude_parts for part in p.parts):
            continue
        out.append(p)
    return sorted(out)

def write_pdf_index(main_dir, pdf_files):
    groups = defaultdict(list)
    for p in pdf_files:
        rel = p.relative_to(main_dir).as_posix()
        folder = str(Path(rel).parent).replace("\\", "/")
        groups[folder].append(rel)

    out = []
    out.append("# Bibliothèque PDF\n")
    out.append("> [!info] Index généré automatiquement.\n")
    out.append(f"- Total: **{len(pdf_files)}** PDF\n")

    for folder in sorted(groups.keys()):
        title = folder if folder != "." else "(racine de main/)"
        out.append(f"\n## {title}\n")
        for rel in sorted(groups[folder]):
            stem = Path(rel).stem
            out.append(f"- [[{rel}|{stem}]]")

    safe_write(main_dir / "_pdf" / "index.md", "\n".join(out).strip() + "\n")

# --- Sémantique ---

def assoc_score(n_docs, df_a, df_b, co_ab):
    if co_ab <= 0 or df_a <= 0 or df_b <= 0:
        return float("-inf")
    return math.log((co_ab * n_docs) / (df_a * df_b))

def build_terms(files, main_dir, TfidfVectorizer):
    doc_texts, doc_paths, doc_titles, doc_keys = [], [], [], []
    tf, df = Counter(), Counter()
    surf = defaultdict(Counter)

    for f in files:
        raw = safe_read(f)
        title = extract_title(raw, f.stem)
        txt = clean_md(raw)
        rel = f.relative_to(main_dir).as_posix()
        doc_texts.append(txt)
        doc_paths.append(rel)
        doc_titles.append(title)
        keys = set()
        for w in RE_WORD.findall(txt):
            w0 = w.strip("-'").lower()
            if len(w0) < 3:
                continue
            k = lex_norm(w0)
            if k in STOP_FR or len(k) < 3:
                continue
            tf[k] += 1
            keys.add(k)
            surf[k][w] += 1
        for k in keys:
            df[k] += 1
        doc_keys.append(keys)

    selected = set(k for k,v in tf.items() if v >= MIN_TF)

    if TfidfVectorizer is not None and ENABLE_TFIDF and TOP_K_TFIDF > 0:
        sw = sorted(STOP_FR)
        vec = TfidfVectorizer(
            stop_words=sw,
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(1, max(1, NGRAM_MAX)),
            token_pattern=r"(?u)\b[^\W\d_][^\W\d_'\-]{2,}\b",
            max_features=200000,
        )
        try:
            X = vec.fit_transform(doc_texts)
            vocab = vec.get_feature_names_out()
            scores = X.sum(axis=0).A1
            for term,_ in sorted(zip(vocab, scores), key=lambda x: x[1], reverse=True)[:TOP_K_TFIDF]:
                k = lex_norm(term)
                if k and k not in STOP_FR and len(k) >= 3:
                    selected.add(k)
        except Exception:
            pass

    def disp(k):
        return surf[k].most_common(1)[0][0] if k in surf and surf[k] else k

    slug_used = {}
    key_to_meta = {}
    for k in sorted(selected):
        d = disp(k)
        s = slugify(d)
        if s in slug_used:
            slug_used[s] += 1
            s = f"{s}-{slug_used[s]}"
        else:
            slug_used[s] = 1
        key_to_meta[k] = {"key": k, "term": d, "slug": s, "tf": int(tf.get(k,0)), "df": int(df.get(k,0))}

    term_files = defaultdict(list)
    doc_term_sets = []
    for rel, keys in zip(doc_paths, doc_keys):
        ks = set(k for k in keys if k in selected)
        doc_term_sets.append(ks)
        for k in ks:
            term_files[k].append(rel)

    co = defaultdict(int)
    for s in doc_term_sets:
        lst = sorted(s)
        for i in range(len(lst)):
            for j in range(i+1, len(lst)):
                co[(lst[i], lst[j])] += 1

    assoc = defaultdict(list)
    n_docs = len(files)
    for (a,b),c in co.items():
        sa = assoc_score(n_docs, df[a], df[b], c)
        assoc[a].append((b, sa))
        assoc[b].append((a, sa))
    for k in assoc:
        assoc[k] = sorted(assoc[k], key=lambda x: x[1], reverse=True)[:12]

    defs = {}
    for k in selected:
        t = key_to_meta[k]["term"]
        target = norm_key(t)
        sens = []
        for txt, rel in zip(doc_texts, doc_paths):
            if rel not in term_files.get(k, []):
                continue
            for s in RE_SENT.split(txt):
                s2 = s.strip()
                if len(s2) < 50 or len(s2) > 240:
                    continue
                if target in norm_key(s2):
                    sens.append(s2)
        seen, out = set(), []
        for s in sens:
            sk = norm_key(s)
            if sk in seen:
                continue
            seen.add(sk)
            out.append(s)
            if len(out) >= 4:
                break
        defs[k] = out

    files_meta = {rel: {"title": title, "path": rel} for rel, title in zip(doc_paths, doc_titles)}
    for k in selected:
        key_to_meta[k]["files"] = sorted(set(term_files.get(k, [])))
        key_to_meta[k]["assoc"] = [(key_to_meta[o]["term"], float(score), key_to_meta[o]["slug"]) for o,score in assoc.get(k, []) if o in key_to_meta]
        key_to_meta[k]["definition"] = defs.get(k, [])

    return key_to_meta, files_meta, doc_term_sets, co

def render_index(term_meta, nb_pdfs=0):
    items = sorted(term_meta.values(), key=lambda x: (x["tf"], x["df"]), reverse=True)
    top, mid, rest = items[:80], items[80:240], items[240:]
    def row(t):
        return f'- [[_terms/{t["slug"]}|{t["term"]}]] — **tf={t["tf"]}**, **df={t["df"]}**'
    out = []
    out.append("# Index sémantique (auto)\n")
    out.append("> [!info] Généré automatiquement.\n")
    out.append("## Concepts majeurs\n")
    out.extend(row(t) for t in top)
    out.append("\n## Concepts secondaires\n")
    out.extend(row(t) for t in mid)
    if rest:
        out.append("\n## Autres concepts\n")
        out.extend(row(t) for t in rest[:400])
        if len(rest) > 400:
            out.append(f'\n> [!note] {len(rest)-400} autres termes non listés ici.\n')
    out.append("\n## Dashboard\n- [[_semantic/dashboard|Explorer (graph + recherche)]]\n")

    if nb_pdfs > 0:
        out.append("\n## Bibliothèque PDF\n")
        out.append(f"- [[_pdf/index|Index des PDF]] — **{nb_pdfs}** fichiers\n")

    return "\n".join(out).strip() + "\n"

def render_term_page(t):
    fm = ["---", f'title: "{t["term"]}"', "tags: [terme]", "aliases:", f'  - "{t["term"]}"', "---", ""]
    out = [f"# {t['term']}\n"]
    if t["definition"]:
        out.append("## Définition (synthèse auto)\n")
        out.extend(f"- {s}" for s in t["definition"])
        out.append("")
    out.append("## Où ce terme apparaît\n")
    for p in t["files"]:
        no_ext = p[:-3] if p.endswith(".md") else p
        out.append(f"- [[{no_ext}]]")
    out.append("")
    if t["assoc"]:
        out.append("## Termes associés (forte co-occurrence)\n")
        for term, score, slug in t["assoc"][:12]:
            out.append(f"- [[_terms/{slug}|{term}]] (score={score:.3f})")
        out.append("")
    out.append("> [!tip] Dans Quartz, le Graph View sur cette page donnera un graphe cliquable (terme ↔ fichiers ↔ termes).\n")
    return "\n".join(fm + out).strip() + "\n"

def write_dashboard(main_dir):
    dash_md = (
        "# Dashboard sémantique\n\n"
        "> [!info] Lisible dans Obsidian. Le graph interactif est dans `dashboard.html`.\n\n"
        "- `dashboard.html` (web)\n"
    )
    safe_write(main_dir / "_semantic" / "dashboard.md", dash_md)
    html = """<!doctype html><html lang="fr"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/><title>Dashboard sémantique</title><link rel="stylesheet" href="./dashboard.css"/><script src="https://cdn.jsdelivr.net/npm/d3@7"></script></head><body><div class="wrap"><h1>Dashboard sémantique</h1><div class="controls"><input id="q" placeholder="Rechercher un terme…"/><button id="reset">Réinitialiser</button><span id="meta"></span></div><div id="graph"></div><div id="panel"><h2 id="panelTitle">Détails</h2><div id="panelBody"></div></div></div><script src="./dashboard.js"></script></body></html>"""
    css = """:root{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial,sans-serif}.wrap{max-width:1200px;margin:24px auto;padding:0 16px}.controls{display:flex;gap:12px;align-items:center;margin:12px 0 16px}#q{flex:1;padding:10px 12px;border:1px solid #ccc;border-radius:10px}#reset{padding:10px 12px;border:1px solid #ccc;border-radius:10px;background:#fff;cursor:pointer}#meta{opacity:.7;font-size:14px}#graph{border:1px solid #e5e5e5;border-radius:16px;min-height:620px}#panel{margin-top:16px;border:1px solid #e5e5e5;border-radius:16px;padding:12px 14px}a{color:inherit}"""
    js = r"""async function j(p){const r=await fetch(p);if(!r.ok)throw new Error(p+" "+r.status);return await r.json()}function e(t,a={},c=[]){const n=document.createElement(t);for(const[k,v]of Object.entries(a))k==="html"?n.innerHTML=v:k==="text"?n.textContent=v:n.setAttribute(k,v);for(const x of c)n.appendChild(x);return n}function enc(p){return p.split("/").map(encodeURIComponent).join("/")}function gdata(terms,co){const nodes=[],idx=new Map();for(const t of terms){idx.set(t.slug,nodes.length);nodes.push({id:t.slug,label:t.term,tf:t.tf,df:t.df,files:t.files||[],assoc:t.assoc||[]})}const links=[];for(const ed of co.edges||[]){if(idx.has(ed.a)&&idx.has(ed.b))links.push({source:ed.a,target:ed.b,w:ed.w})}return{nodes,links}}function panel(d){const T=document.getElementById("panelTitle"),B=document.getElementById("panelBody");T.textContent=d?d.label:"Détails";B.innerHTML="";if(!d)return;B.appendChild(e("div",{html:`<div><b>tf</b>: ${d.tf} — <b>df</b>: ${d.df}</div>`}));B.appendChild(e("div",{html:`<div style="margin-top:8px"><a href="../_terms/${encodeURIComponent(d.id)}.html"><b>Ouvrir la page du terme</b></a></div>`}));B.appendChild(e("h3",{text:"Fichiers"}));const ul=e("ul");for(const p of d.files.slice(0,40)){const noExt=p.endsWith(".md")?p.slice(0,-3):p;ul.appendChild(e("li",{},[e("a",{href:`../${enc(noExt)}.html`,text:p})]))}if(d.files.length>40)ul.appendChild(e("li",{text:`… +${d.files.length-40} autres`}));B.appendChild(ul)}function draw(container,graph,onSel){const w=container.clientWidth,h=Math.max(620,container.clientHeight);container.innerHTML="";const svg=d3.select(container).append("svg").attr("viewBox",[0,0,w,h]).style("width","100%").style("height",h+"px");const G=svg.append("g");svg.call(d3.zoom().on("zoom",ev=>G.attr("transform",ev.transform)));const link=G.append("g").selectAll("line").data(graph.links).join("line").attr("stroke-opacity",.35).attr("stroke-width",d=>Math.max(1,Math.log1p(d.w)));const node=G.append("g").selectAll("circle").data(graph.nodes).join("circle").attr("r",d=>Math.max(4,Math.min(14,2+Math.log1p(d.tf)))).attr("stroke","#999").attr("stroke-width",.5).call(d3.drag().on("start",ds).on("drag",dg).on("end",de)).on("click",(ev,d)=>{ev.stopPropagation();onSel(d)});const label=G.append("g").selectAll("text").data(graph.nodes).join("text").text(d=>d.label).attr("font-size",10).attr("opacity",.8);const sim=d3.forceSimulation(graph.nodes).force("link",d3.forceLink(graph.links).id(d=>d.id).distance(40).strength(.3)).force("charge",d3.forceManyBody().strength(-70)).force("center",d3.forceCenter(w/2,h/2)).force("collide",d3.forceCollide().radius(d=>8+Math.log1p(d.tf)));sim.on("tick",()=>{link.attr("x1",d=>d.source.x).attr("y1",d=>d.source.y).attr("x2",d=>d.target.x).attr("y2",d=>d.target.y);node.attr("cx",d=>d.x).attr("cy",d=>d.y);label.attr("x",d=>d.x+8).attr("y",d=>d.y+3)});svg.on("click",()=>onSel(null));function ds(ev){if(!ev.active)sim.alphaTarget(.2).restart();ev.subject.fx=ev.subject.x;ev.subject.fy=ev.subject.y}function dg(ev){ev.subject.fx=ev.x;ev.subject.fy=ev.y}function de(ev){if(!ev.active)sim.alphaTarget(0);ev.subject.fx=null;ev.subject.fy=null}return{node,label,link}}(async()=>{const terms=await j("./data/termes.json"),co=await j("./data/cooccurrences.json");document.getElementById("meta").textContent=`${terms.length} termes — ${(co.edges||[]).length} liens`;const graph=gdata(terms,co),container=document.getElementById("graph");panel(null);const view=draw(container,graph,d=>panel(d));const q=document.getElementById("q"),reset=document.getElementById("reset");function filt(s){s=(s||"").trim().toLowerCase();const keep=new Set();if(!s){for(const n of graph.nodes)keep.add(n.id)}else{for(const n of graph.nodes)if(n.label.toLowerCase().includes(s))keep.add(n.id)}view.node.attr("display",d=>keep.has(d.id)?null:"none");view.label.attr("display",d=>keep.has(d.id)?null:"none");view.link.attr("display",d=>keep.has(d.source.id)&&keep.has(d.target.id)?null:"none")}q.addEventListener("input",()=>filt(q.value));reset.addEventListener("click",()=>{q.value="";filt("");panel(null)})})().catch(err=>{document.getElementById("meta").textContent=String(err)})"""
    base = main_dir / "_semantic"
    safe_write(base / "dashboard.html", html + "\n")
    safe_write(base / "dashboard.css", css + "\n")
    safe_write(base / "dashboard.js", js + "\n")

def export_json(main_dir, term_meta, files_meta, co_counts):
    terms_out = []
    for t in sorted(term_meta.values(), key=lambda x: x["tf"], reverse=True):
        terms_out.append({
            "term": t["term"], "slug": t["slug"], "key": t["key"], "tf": t["tf"], "df": t["df"],
            "files": t["files"],
            "assoc": [{"term": a, "score": s, "slug": sl} for a,s,sl in t["assoc"]],
        })
    edges = []
    seen = set()
    for (a,b),c in co_counts.items():
        if a not in term_meta or b not in term_meta:
            continue
        sa = assoc_score(len(files_meta), term_meta[a]["df"], term_meta[b]["df"], c)
        if not math.isfinite(sa):
            continue
        sa = float(sa)
        sa = max(-10.0, min(10.0, sa))
        A, B = term_meta[a]["slug"], term_meta[b]["slug"]
        k = tuple(sorted((A,B)))
        if k in seen:
            continue
        seen.add(k)
        edges.append({"a": k[0], "b": k[1], "w": sa})
    edges = sorted(edges, key=lambda x: x["w"], reverse=True)[:5000]
    base = main_dir / "_semantic" / "data"
    safe_write(base / "termes.json", json.dumps(terms_out, ensure_ascii=False, indent=2) + "\n")
    safe_write(base / "fichiers.json", json.dumps(files_meta, ensure_ascii=False, indent=2) + "\n")
    safe_write(base / "cooccurrences.json", json.dumps({"edges": edges}, ensure_ascii=False, indent=2) + "\n")

def mask_blocks(s):
    prot = []
    def _mask(rx, tag, s0):
        def repl(m):
            prot.append(m.group(0))
            return f"\u0000{tag}{len(prot)-1}\u0000"
        return rx.sub(repl, s0)
    s2 = s
    s2 = _mask(RE_FRONT, "FM", s2)
    s2 = _mask(RE_FENCED, "CB", s2)
    s2 = _mask(RE_MDLINK, "ML", s2)
    s2 = _mask(RE_WIKIL, "WL", s2)
    s2 = _mask(RE_INLINE, "IC", s2)
    return s2, prot

def unmask_blocks(s, prot):
    def repl(m):
        i = int(re.sub(r"\D", "", m.group(0)))
        return prot[i]
    return re.sub(r"\u0000[A-Z]{2}\d+\u0000", repl, s)

def patch_links(path, main_dir, keys_in_file, key_to_term, key_to_slug):
    raw = safe_read(path)
    s, prot = mask_blocks(raw)
    if not keys_in_file:
        return raw, 0
    terms = []
    for k in keys_in_file:
        t = key_to_term[k]
        terms.append(t)
        terms.append(strip_acc(t))
    terms = sorted(set(terms), key=lambda x: len(x), reverse=True)[:1000]
    if not terms:
        return raw, 0
    alt = "|".join(re.escape(t) for t in terms)
    left = r"(?<![A-Za-zÀ-ÖØ-öø-ÿ0-9_])"
    right = r"(?![A-Za-zÀ-ÖØ-öø-ÿ0-9_])"
    rx = re.compile(left + r"(" + alt + r")" + right, flags=re.IGNORECASE)
    per_term = defaultdict(int)
    total = 0
    def cb(m):
        nonlocal total
        if total >= MAX_LINKS_TOTAL:
            return m.group(0)
        surface = m.group(1)
        k = lex_norm(surface)
        if k not in key_to_term:
            k2 = lex_norm(strip_acc(surface))
            if k2 in key_to_term:
                k = k2
            else:
                return surface
        if k not in keys_in_file:
            return surface
        if per_term[k] >= MAX_LINKS_PER_TERM:
            return surface
        per_term[k] += 1
        total += 1
        slug = key_to_slug[k]
        return f"[[_terms/{slug}|{surface}]]"
    s2 = rx.sub(cb, s)
    s2 = unmask_blocks(s2, prot)
    return s2, total

def backup_files(files, main_dir):
    ts = time.strftime("%Y%m%d_%H%M%S")
    dst_root = main_dir / ".semantic_backup" / ts
    for f in files:
        rel = f.relative_to(main_dir)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)

def main():
    root = Path.cwd()
    main_dir = root / "main"
    if not main_dir.exists() or not main_dir.is_dir():
        print("Erreur: dossier main/ introuvable dans le répertoire courant.")
        sys.exit(1)

    exclude = {"_terms", "_semantic", "_pdf", ".semantic_backup", ".git"}

    files = list_md_files(main_dir, exclude)
    if not files:
        print("Erreur: aucun fichier .md trouvé dans main/.")
        sys.exit(1)

    pdfs = list_pdf_files(main_dir, exclude)
    if pdfs:
        (main_dir / "_pdf").mkdir(parents=True, exist_ok=True)
        write_pdf_index(main_dir, pdfs)

    TfidfVectorizer = ensure_sklearn()
    term_meta, files_meta, doc_term_sets, co_counts = build_terms(files, main_dir, TfidfVectorizer)

    (main_dir / "_terms").mkdir(parents=True, exist_ok=True)
    (main_dir / "_semantic" / "data").mkdir(parents=True, exist_ok=True)

    safe_write(main_dir / "index.md", render_index(term_meta, nb_pdfs=len(pdfs)))
    for t in term_meta.values():
        safe_write(main_dir / "_terms" / f'{t["slug"]}.md', render_term_page(t))
    write_dashboard(main_dir)
    export_json(main_dir, term_meta, files_meta, co_counts)

    key_to_term = {k: v["term"] for k, v in term_meta.items()}
    key_to_slug = {k: v["slug"] for k, v in term_meta.items()}
    keys_selected = set(term_meta.keys())

    by_file_keys = {}
    for f in files:
        raw = safe_read(f)
        txt = clean_md(raw)
        ks = set()
        for w in RE_WORD.findall(txt):
            w0 = w.strip("-'").lower()
            if len(w0) < 3:
                continue
            k = lex_norm(w0)
            if k in keys_selected:
                ks.add(k)
        by_file_keys[f] = ks

    backup_files(files, main_dir)

    changed = 0
    added = 0
    for f in files:
        ks = by_file_keys.get(f, set())
        if not ks:
            continue
        patched, n = patch_links(f, main_dir, ks, key_to_term, key_to_slug)
        if n > 0 and patched != safe_read(f):
            safe_write(f, patched)
            changed += 1
            added += n

    print(f"OK | fichiers={len(files)} | pdf={len(pdfs)} | termes={len(term_meta)} | modifiés={changed} | liens_ajoutés={added}")

if __name__ == "__main__":
    main()