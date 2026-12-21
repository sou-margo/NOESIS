"""Local-first PDF ingestion and evidence-grounded research discovery."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "data" / "workspaces"
DB = ROOT / "data" / "noesis_workspace.sqlite3"
GENERIC_CONCEPTS = {
    "knowledge", "model", "models", "data", "approach", "approaches", "research",
    "study", "studies", "method", "methods", "methodology", "result", "results",
    "system", "systems", "paper", "papers", "work", "using", "use", "based",
    "analysis", "information", "process", "processes", "new", "different", "large",
    "complex", "important", "problem", "problems", "task", "tasks", "application",
    "applications", "scientific", "machine", "learning", "et al", "al", "page",
    "graph", "embedding", "embeddings", "relation", "relations", "drug", "drugs",
    "best", "triple", "triples", "pretrained", "training", "score", "performance",
    "approach", "based", "existing", "proposed", "various", "potential",
}


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA busy_timeout=30000")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS workspace(id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS paper(id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspace(id) ON DELETE CASCADE, filename TEXT NOT NULL, title TEXT, authors TEXT, year TEXT, abstract TEXT, body TEXT, analysis TEXT, status TEXT NOT NULL, warning TEXT, sha256 TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    CREATE TABLE IF NOT EXISTS discovery(id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspace(id) ON DELETE CASCADE, paper_a TEXT NOT NULL, paper_b TEXT NOT NULL, kind TEXT NOT NULL, score REAL NOT NULL, explanation TEXT NOT NULL, evidence TEXT NOT NULL, direction TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
    """)
    return con


def create_workspace(name: str):
    wid = uuid.uuid4().hex[:12]
    con = connect()
    con.execute("INSERT INTO workspace(id,name) VALUES (?,?)", (wid, name.strip() or "Untitled research"))
    con.commit(); con.close()
    (STORE / wid).mkdir(parents=True, exist_ok=True)
    return wid


def workspaces():
    con = connect()
    rows = con.execute("SELECT w.*, COUNT(p.id) paper_count FROM workspace w LEFT JOIN paper p ON p.workspace_id=w.id GROUP BY w.id ORDER BY w.created_at DESC").fetchall()
    con.close()
    return [dict(r) for r in rows]


def _ollama_base():
    value = os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434"
    return value.removesuffix("/api/generate").rstrip("/")


def _local_model():
    configured = os.getenv("NOESIS_OLLAMA", "").strip()
    if configured:
        return configured
    try:
        req = urllib.request.Request(_ollama_base() + "/api/tags")
        with urllib.request.urlopen(req, timeout=1.5) as response:
            models = json.loads(response.read()).get("models", [])
        local = [m for m in models if m.get("size", 0) and not str(m.get("name", "")).endswith(":cloud")]
        return str(local[0]["name"]) if local else ""
    except Exception:
        return ""


def _ollama_json(model: str, prompt: str):
    payload = {"model": model, "prompt": prompt, "stream": False, "format": "json", "options": {"temperature": 0.1}}
    req = urllib.request.Request(_ollama_base() + "/api/generate", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.loads(json.loads(response.read()).get("response", "{}"))


def _pdf_text(data: bytes):
    try:
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
    except ImportError:
        try:
            import fitz
            doc = fitz.open(stream=data, filetype="pdf")
        except ImportError:
            try:
                from pypdf import PdfReader
                import io
                pdf = PdfReader(io.BytesIO(data))
                return [(i + 1, p.extract_text() or "") for i, p in enumerate(pdf.pages)]
            except ImportError as e:
                raise RuntimeError("PDF extraction dependency missing. Install requirements.txt (PyMuPDF).") from e
    return [(i + 1, page.get_text("text").strip()) for i, page in enumerate(doc) if page.get_text("text").strip()]


def _tidy_text(text: str):
    text = text.replace("\u00ad", "").replace("\ufffd", " ")
    return re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)


def _abstract(text: str):
    match = re.search(r"(?im)^\s*abstract(?:\.|:)?\s*$", text)
    if match:
        body = text[match.end():]
    else:
        match = re.search(r"(?i)\babstract\.\s*", text)
        if not match:
            return ""
        body = text[match.end():]
    stop = re.search(r"(?im)^\s*(?:key\s*words?|keywords?|\d+(?:\.\d+)*\s+introduction)\b", body)
    if stop:
        body = body[:stop.start()]
    return re.sub(r"\s+", " ", body).strip()[:3600]


def _author_line(line: str):
    if re.search(r"\d{4}[-‐‑–−]\d{4}[-‐‑–−]\d{4}[-‐‑–−]\d{4}|[\w.+-]+@[\w.-]+", line):
        return True
    if any(mark in line for mark in ("†", "‡", "∗")) and re.search(r"\b[A-Z][a-z]+", line):
        return True
    return False


def _title(text: str, filename: str):
    page_parts = re.split(r"(?m)^\[Page\s+\d+\]\s*$", text, maxsplit=1)
    first_page = page_parts[1] if len(page_parts) > 1 else text
    lines = [re.sub(r"\s+", " ", x).strip() for x in first_page.splitlines() if x.strip()]
    title_parts = []
    for line in lines:
        if re.fullmatch(r"\[Page\s+\d+\]", line, re.I):
            continue
        if re.match(r"^(?:journal\b|preprint\b|arxiv:|copyright\b|doi:)", line, re.I):
            continue
        if line.upper() == "PREPRINT":
            continue
        if re.match(r"^(?:abstract\b|key\s*words?\b|keywords?\b)", line, re.I) or _author_line(line):
            break
        if len(line) < 3 or re.fullmatch(r"[\d\W]+", line):
            continue
        title_parts.append(line)
        if len(title_parts) >= 6:
            break
    candidate = re.sub(r"\s+", " ", " ".join(title_parts)).strip(" .:-")
    if len(candidate) < 12 or len(candidate) > 280:
        return Path(filename).stem
    return candidate


def _concepts(values):
    out = []
    seen = set()
    for value in values or []:
        term = re.sub(r"\s*\([^)]*\)", "", str(value).casefold().replace("_", " "))
        term = re.sub(r"\s+", " ", term).strip(" .,:;-")
        words = term.split()
        normalized = []
        for word in words:
            if len(word) > 5 and word.endswith("ies"):
                word = word[:-3] + "y"
            elif len(word) > 5 and word.endswith("s") and not word.endswith("ss"):
                word = word[:-1]
            normalized.append(word)
        term = " ".join(normalized)
        words = term.split()
        if not term or term in seen or any(re.fullmatch(r"\d+", w) for w in words):
            continue
        if len(words) == 1 and term in GENERIC_CONCEPTS:
            continue
        if len(term) < 4 or term in {"kg", "lp"}:
            continue
        seen.add(term)
        out.append(term)
    return out[:12]


def _short_title(value: str, limit: int = 58):
    value = re.sub(r"\s+", " ", str(value)).strip()
    if len(value) <= limit:
        return value
    return value[:limit].rsplit(" ", 1)[0].rstrip(" -,:;") + "…"


def analyze_text(text: str, title: str):
    text = _tidy_text(text)
    abstract = _abstract(text) or re.sub(r"\s+", " ", text[:1800]).strip()
    out = {"title": title, "abstract": abstract[:3000], "research_question": "", "methods": "", "findings": "", "limitations": "", "concepts": []}
    # Abstract-labelled methods/results give a conservative local fallback.
    for key, pattern, end in [
        ("methods", r"\bmethods?\s*:\s*", r"(?=\bresults?\s*:|\bconclusions?\s*:|\bkeywords?\b|$)"),
        ("findings", r"\bresults?\s*:\s*", r"(?=\bconclusions?\s*:|\bkeywords?\b|$)"),
        ("limitations", r"\blimitations?\s*:\s*", r"(?=\b(?:conclusions?|keywords?)\b|$)"),
    ]:
        m = re.search(pattern + r"(.*?)" + end, abstract, re.I)
        if m:
            out[key] = re.sub(r"\s+", " ", m.group(1)).strip()[:1200]
    if not out["findings"]:
        m = re.search(r"\b(?:results show|we found|we demonstrate|our results|findings show)\b[^.!?]*[.!?]", abstract, re.I)
        if m:
            out["findings"] = m.group(0)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        stop = set(TfidfVectorizer(stop_words="english").get_stop_words())
        vector = TfidfVectorizer(stop_words=list(stop), ngram_range=(1, 3), max_features=2400)
        matrix = vector.fit_transform([text])
        vals = matrix.toarray()[0]
        names = vector.get_feature_names_out()
        ranked = [str(names[i]) for i in vals.argsort()[::-1] if vals[i] > .04]
        out["concepts"] = _concepts(ranked)
    except Exception:
        out["concepts"] = []

    model = _local_model()
    if model:
        prompt = """Analyze this scientific article. Return JSON with exactly these keys: research_question, methods, findings, limitations, concepts. Use concise strings for the first four and an array of 6 to 12 domain-specific concepts. Prefer specific multiword terms and methods over broad words such as knowledge, model, data, study, or research. Never infer a result or limitation that the text does not state. If not present, return an empty string.\n\nTITLE: """ + title + "\n\nARTICLE TEXT:\n" + text[:18000]
        try:
            richer = _ollama_json(model, prompt)
            for key in ("research_question", "methods", "findings", "limitations"):
                if richer.get(key):
                    out[key] = str(richer[key]).strip()[:1600]
            if richer.get("concepts"):
                out["concepts"] = _concepts(list(richer["concepts"]) + out.get("concepts", []))
            out["analysis_mode"] = f"Local Ollama model: {model}"
        except Exception as e:
            out["analysis_mode"] = "Local extraction; Ollama unavailable: " + str(e)[:180]
    else:
        out["analysis_mode"] = "Local extraction and TF-IDF concepts"
    return out


def ingest(wid: str, upload):
    raw = upload.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    con = connect()
    dupe = con.execute("SELECT id,title FROM paper WHERE workspace_id=? AND sha256=?", (wid, digest)).fetchone()
    if dupe:
        con.close()
        return {"duplicate": True, "title": dupe["title"]}
    pid = uuid.uuid4().hex
    con.execute("INSERT INTO paper(id,workspace_id,filename,status,sha256) VALUES (?,?,?,'processing',?)", (pid, wid, upload.name, digest))
    con.commit()
    try:
        pages = _pdf_text(raw)
        text = "\n\n".join(f"[Page {n}]\n{_tidy_text(t)}" for n, t in pages)
        if len(text) < 160:
            raise ValueError("Very little text was extracted. This may be a scanned PDF; OCR is not configured.")
        title = _title(text, upload.name)
        year_match = re.search(r"\b(?:19|20)\d{2}\b", text[:8000])
        analysis = analyze_text(text, title)
        warning = "" if len(text) > 2000 else "Short extraction; analysis may be incomplete."
        saved = STORE / wid / (pid + ".pdf")
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(raw)
        con.execute("UPDATE paper SET title=?,year=?,abstract=?,body=?,analysis=?,status='ready',warning=? WHERE id=?", (title, year_match.group(0) if year_match else "", analysis.get("abstract", ""), text, json.dumps(analysis, ensure_ascii=False), warning, pid))
        con.commit()
        return {"id": pid, "title": title, "warning": warning, "pages": len(pages)}
    except Exception as e:
        con.execute("UPDATE paper SET status='error',warning=? WHERE id=?", (str(e), pid))
        con.commit()
        return {"error": str(e)}
    finally:
        con.close()


def papers(wid):
    con = connect()
    rows = con.execute("SELECT * FROM paper WHERE workspace_id=? ORDER BY created_at DESC", (wid,)).fetchall()
    con.close()
    return [dict(r) for r in rows]


def import_preprocessed_record(wid: str, record: dict):
    """Add an existing OpenAlex-preprocessed record using its abstract as evidence."""
    source_id = str(record.get("id") or "").strip()
    title = str(record.get("title") or "Untitled article").strip()
    abstract = re.sub(r"\s+", " ", str(record.get("abstract") or "")).strip()
    if not abstract:
        return {"error": "This preprocessed record has no abstract to analyze."}
    filename = "OpenAlex preprocessed record"
    concepts = record.get("topics") or []
    if isinstance(concepts, str):
        concepts = [x.strip() for x in concepts.split(";") if x.strip()]
    if not concepts and record.get("primary_topic"):
        concepts = [record["primary_topic"]]
    pid = uuid.uuid4().hex
    analysis = {
        "title": title, "abstract": abstract,
        "research_question": "", "methods": "", "findings": "", "limitations": "",
        "concepts": _concepts(concepts),
        "analysis_mode": "Existing OpenAlex preprocessing; abstract and topic metadata",
        "source_id": source_id, "doi": record.get("doi", ""),
        "primary_field": record.get("primary_field", ""),
        "primary_domain": record.get("primary_domain", ""),
    }
    # Mark the abstract as page 1 so evidence retrieval can cite its source and
    # preserve it separately from full-text PDF pages.
    body = "[Page 1]\n" + abstract
    con = connect()
    duplicate = con.execute(
        "SELECT id,title FROM paper WHERE workspace_id=? AND json_extract(analysis,'$.source_id')=?",
        (wid, source_id),
    ).fetchone() if source_id else None
    if duplicate:
        con.close()
        return {"duplicate": True, "title": duplicate["title"]}
    con.execute(
        "INSERT INTO paper(id,workspace_id,filename,title,year,abstract,body,analysis,status,warning) VALUES (?,?,?,?,?,?,?,?, 'ready',?)",
        (pid, wid, filename, title, str(record.get("publication_year") or ""), abstract, body,
         json.dumps(analysis, ensure_ascii=False), "Abstract-only source; verify the full article before relying on evidence."),
    )
    con.commit(); con.close()
    return {"id": pid, "title": title}


def remove_paper(wid, pid):
    con = connect()
    row = con.execute("SELECT id FROM paper WHERE id=? AND workspace_id=?", (pid, wid)).fetchone()
    con.execute("DELETE FROM paper WHERE id=? AND workspace_id=?", (pid, wid))
    con.commit(); con.close()
    if row:
        (STORE / wid / (pid + ".pdf")).unlink(missing_ok=True)


def reanalyze_workspace(wid: str):
    """Re-extract stored source PDFs with the current analysis pipeline."""
    con = connect()
    rows = con.execute("SELECT id,filename FROM paper WHERE workspace_id=?", (wid,)).fetchall()
    updated = []
    for row in rows:
        path = STORE / wid / (row["id"] + ".pdf")
        try:
            raw = path.read_bytes()
            pages = _pdf_text(raw)
            body = "\n\n".join(f"[Page {n}]\n{_tidy_text(t)}" for n, t in pages)
            if len(body) < 160:
                raise ValueError("Very little text was extracted. This may be a scanned PDF; OCR is not configured.")
            title = _title(body, row["filename"])
            year = re.search(r"\b(?:19|20)\d{2}\b", body[:8000])
            analysis = analyze_text(body, title)
            warning = "" if len(body) > 2000 else "Short extraction; analysis may be incomplete."
            con.execute("UPDATE paper SET title=?,year=?,abstract=?,body=?,analysis=?,status='ready',warning=? WHERE id=?", (title, year.group(0) if year else "", analysis.get("abstract", ""), body, json.dumps(analysis, ensure_ascii=False), warning, row["id"]))
            updated.append({"id": row["id"], "title": title, "status": "ready"})
        except Exception as err:
            con.execute("UPDATE paper SET status='error',warning=? WHERE id=?", (str(err), row["id"]))
            updated.append({"id": row["id"], "title": row["filename"], "status": "error", "error": str(err)})
        con.commit()
    con.close()
    return updated


def _page_blocks(text: str):
    matches = list(re.finditer(r"(?m)^\[Page\s+(\d+)\]\s*$", text))
    blocks = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = re.sub(r"\s+", " ", text[match.end():end]).strip()
        if body:
            blocks.append((int(match.group(1)), body))
    return blocks


def _evidence(text: str, terms):
    candidates = []
    for page, body in _page_blocks(text):
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", body)
        for sentence in sentences:
            clean = re.sub(r"\s+", " ", sentence).strip(" \t\n")
            if len(clean) < 80:
                continue
            matched = [term for term in terms if term.casefold() in clean.casefold()]
            if not matched or re.search(r"\bet al\.|doi\.org|\b(?:references|bibliography)\b|^\[\d+\]", clean, re.I):
                continue
            specificity = sum(2 if len(t.split()) > 1 else 1 for t in matched)
            # Avoid giant chunks when the PDF has sparse punctuation.
            if len(clean) > 680:
                continue
            candidates.append((specificity, -abs(len(clean) - 260), page, clean))
    candidates.sort(reverse=True)
    selected, seen = [], set()
    for _, _, page, sentence in candidates:
        key = sentence.casefold()
        if key in seen:
            continue
        seen.add(key)
        selected.append({"page": page, "text": sentence})
        if len(selected) == 2:
            break
    return selected


def _tfidf_similarity(a: str, b: str):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        stop = set(TfidfVectorizer(stop_words="english").get_stop_words())
        matrix = TfidfVectorizer(stop_words=list(stop), ngram_range=(1, 2), max_features=5000).fit_transform([a, b])
        return float(cosine_similarity(matrix[0], matrix[1])[0, 0])
    except Exception:
        return 0.0


def discover(wid):
    model = _local_model()
    ps = [p for p in papers(wid) if p["status"] == "ready"]
    results = []
    for i, a in enumerate(ps):
        A = json.loads(a["analysis"] or "{}")
        for b in ps[i + 1:]:
            B = json.loads(b["analysis"] or "{}")
            ca = set(_concepts(A.get("concepts", [])))
            cb = set(_concepts(B.get("concepts", [])))
            shared = sorted(ca & cb, key=lambda x: (-len(x.split()), x))
            if not shared:
                continue
            ea = _evidence(a["body"] or "", shared[:6])
            eb = _evidence(b["body"] or "", shared[:6])
            if not ea or not eb:
                continue
            methods_a, methods_b = A.get("methods", ""), B.get("methods", "")
            findings_a, findings_b = A.get("findings", ""), B.get("findings", "")
            kind = "Shared concepts"
            explanation = f"Both papers discuss {', '.join(shared[:4])}. The first paper focuses on {a['title']}; the second focuses on {b['title']}. Their excerpts show the shared concept in those different contexts, but do not establish that the papers support or validate each other's findings."
            interpretation = "This is a possible research lead only. The papers do not test a combined approach."
            direction = f"Could an idea in “{_short_title(b['title'])}” inform the problem studied in “{_short_title(a['title'])}” around {shared[0]}? What evaluation would test that connection?"
            strength = "Source passages from both papers mention the shared concept; no direct comparison is shown."
            if model:
                task = {
                    "paper_a": {"title": a["title"], "question": A.get("research_question", ""), "methods": methods_a, "findings": findings_a, "passages": ea},
                    "paper_b": {"title": b["title"], "question": B.get("research_question", ""), "methods": methods_b, "findings": findings_b, "passages": eb},
                    "shared_concepts": shared[:8],
                }
                prompt = """Compare only the supplied article details and quoted passages. Return JSON with keys relationship_type, research_direction, evidence_strength. relationship_type must be one of: Shared concepts, Complementary methods, Potential method transfer, Conflicting findings, Unclear relationship. Default to Shared concepts when the articles have different research questions or merely discuss the same concept. Only choose Complementary methods when both methods are explicit and the text shows how they complement one another. Only choose Potential method transfer when a clearly named method is explicitly proposed for a problem in the other paper. Only choose Conflicting findings when both papers address the same question and explicitly report opposing findings. Do not infer that a motivation or open question is a result. Do not claim relative effectiveness unless the papers directly compare it. research_direction must be one concise testable question, not a claim. It must connect both papers and use only the supplied information. evidence_strength is a short explanation, not a probability.\n\n""" + json.dumps(task, ensure_ascii=False)
                try:
                    answer = _ollama_json(model, prompt)
                    allowed = {"Shared concepts", "Complementary methods", "Potential method transfer", "Conflicting findings", "Unclear relationship"}
                    candidate_kind = answer.get("relationship_type")
                    if candidate_kind in allowed:
                        kind = candidate_kind
                    # Require explicit method evidence on both sides before claiming complementarity.
                    if kind == "Complementary methods" and not (methods_a and methods_b):
                        kind = "Shared concepts"
                    # A conflict requires both studies to report findings on a clearly shared question.
                    if kind == "Conflicting findings" and not (findings_a and findings_b and A.get("research_question") and B.get("research_question")):
                        kind = "Shared concepts"
                    proposed_direction = str(answer.get("research_direction") or "").strip()
                    title_a = a["title"].casefold()
                    title_b = b["title"].casefold()
                    shared_words = set(re.findall(r"[a-z]{4,}", " ".join(shared)))
                    ignored = GENERIC_CONCEPTS | shared_words | {"could", "would", "paper", "using", "apply", "applied", "study", "approach"}
                    try:
                        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
                        ignored |= set(ENGLISH_STOP_WORDS)
                    except Exception:
                        pass
                    def distinctive_words(title):
                        return [w for w in re.findall(r"[a-z]{5,}", title.casefold()) if w not in ignored]
                    a_markers = distinctive_words(a["title"])
                    b_markers = distinctive_words(b["title"])
                    mentions_both = any(w in proposed_direction.casefold() for w in a_markers) and any(w in proposed_direction.casefold() for w in b_markers)
                    if proposed_direction.endswith("?") and mentions_both:
                        direction = proposed_direction[:1000]
                    # Keep evidence strength tied to retrieval, not the model's interpretation.
                    strength = "Source passages from both papers mention the shared concept; no direct comparison is shown."
                except Exception as err:
                    strength += " Local model unavailable: " + str(err)[:120]
            ta = (a["abstract"] or "") + " " + (a["body"] or "")[:10000]
            tb = (b["abstract"] or "") + " " + (b["body"] or "")[:10000]
            similarity = _tfidf_similarity(ta, tb)
            score = min(.95, .25 + .08 * len(shared) + .35 * similarity + .04 * min(len(ea) + len(eb), 4))
            evidence = {"paper_a": ea, "paper_b": eb, "concepts": shared[:8], "interpretation": interpretation, "evidence_strength": strength, "method_a": methods_a[:700], "method_b": methods_b[:700], "finding_a": findings_a[:700], "finding_b": findings_b[:700]}
            results.append({"a": a, "b": b, "kind": kind, "score": score, "explanation": explanation, "evidence": evidence, "direction": direction})

    # Only hold a SQLite write transaction while replacing the completed results.
    # Local model calls above can take a while, so keep them outside the transaction.
    con = connect()
    try:
        con.execute("BEGIN IMMEDIATE")
        con.execute("DELETE FROM discovery WHERE workspace_id=?", (wid,))
        for item in results:
            con.execute(
                "INSERT INTO discovery VALUES (?,?,?,?,?,?,?,?,?,CURRENT_TIMESTAMP)",
                (uuid.uuid4().hex, wid, item["a"]["id"], item["b"]["id"], item["kind"], item["score"], item["explanation"], json.dumps(item["evidence"], ensure_ascii=False), item["direction"]),
            )
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return sorted(results, key=lambda x: x["score"], reverse=True)


def discoveries(wid):
    con = connect()
    rows = con.execute("SELECT * FROM discovery WHERE workspace_id=? ORDER BY score DESC", (wid,)).fetchall()
    con.close()
    lookup = {p["id"]: p for p in papers(wid)}
    out = []
    for row in rows:
        item = dict(row)
        item["a"] = lookup.get(item["paper_a"])
        item["b"] = lookup.get(item["paper_b"])
        item["evidence"] = json.loads(item["evidence"])
        out.append(item)
    return out
