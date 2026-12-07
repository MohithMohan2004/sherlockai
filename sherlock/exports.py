"""Render a stored report (JSON content) to Markdown, HTML, PDF and DOCX.
Evidence links are preserved as clickable hyperlinks in every format."""
from __future__ import annotations

import html
import io
from pathlib import Path


def _cites_md(cits: list[dict]) -> str:
    return "; ".join(f"[{c['evidence_label']} {c['location_text']}]({c['link']})" for c in cits)


def to_markdown(r: dict) -> str:
    L = [f"# {r['title']}", "", f"*Version {r['version']} - generated {r['generated_at']}*", "",
         f"> {r['disclaimer']}", ""]
    if r["case"].get("question"):
        L += [f"**Investigator's question:** {r['case']['question']}", ""]
    L += ["## Summary", ""]
    for snt in r["summary"]["sentences"]:
        L.append(f"- {snt['text']}" + (f" [{', '.join(snt['cites'])}]" if snt["cites"] else ""))
    st = r["stats"]
    L += ["", f"Findings: {st['supported']} supported, {st['unverified']} unverified, "
              f"{st['rejected_by_critic']} rejected by critic, {st['rejected_by_reviewer']} rejected by reviewer.", ""]

    def fsec(title, items, empty="None."):
        L.extend([f"## {title}", ""])
        if not items:
            L.extend([empty, ""])
        for d in items:
            tag = f" - reviewer: {d['review_status']}" if d["review_status"] != "pending" else ""
            L.append(f"- **{d['label']}** {d['claim']}")
            if d.get("original_claim"):
                L.append(f"  - original machine text: {d['original_claim']}")
            L.append(f"  - confidence **{d['confidence']:.2f}** ({d['status']}{tag}) - {d['confidence_explanation']}")
            L.append(f"  - sources: {_cites_md(d['citations'])}")
            for c in d["citations"][:3]:
                if c["quote"]:
                    L.append(f"    > {c['quote'][:300]}")
        L.append("")

    fsec("Key findings", r["key_findings"])
    fsec("Conflicts and contradictions", r["timeline_conflicts"])
    fsec("Forensic and authenticity indicators", r["forensic"])
    L += ["## Timeline", ""]
    for e in r["timeline"]:
        flag = " **[CONFLICT]**" if any(x.startswith("conflict:") for x in e["flags"]) else ""
        L.append(f"- `{e['ts'] or 'undated'}` ({e['when_text']}) {e['description'][:300]} - conf {e['confidence']:.2f}"
                 f"{flag} - {_cites_md(e['citations'][:3])}")
    L += ["", "## Relationships", ""]
    for x in r["relationships"][:60]:
        L.append(f"- {x['src']} -[{x['label']}]- {x['dst']} ({x['kind']}, conf {x['confidence']:.2f}, "
                 f"{x['weight']} context(s)) - {_cites_md(x['citations'][:2])}")
    L += ["", "## Entities", ""]
    for e in r["entities"][:60]:
        L.append(f"- {e['name']} ({e['type']}) - {e['mentions']} mention(s) in {', '.join(e['sources'])}")
    L.append("")
    fsec("Unverified findings (not supported by sufficient evidence)", r["unverified"])
    L += ["## Evidence inventory", "", "| Label | File | Type | SHA-256 | Integrity | Flags |", "|---|---|---|---|---|---|"]
    for e in r["evidence"]:
        L.append(f"| [{e['label']}]({e['link']}) | {e['filename']} | {e['mime']} | `{e['sha256']}` | "
                 f"{'ok' if e['integrity_ok'] else ('FAILED' if e['integrity_ok'] is False else 'not checked')} | "
                 f"{', '.join(e['flags']) or '-'} |")
    L += ["", "## Limitations", ""] + [f"- {x}" for x in r["limitations"] or ["None recorded."]]
    L += ["", "## Methodology", "", r["methodology"], ""]
    return "\n".join(L)


def to_html(r: dict) -> str:
    e = html.escape

    def cites(cs):
        return "; ".join(f'<a href="{e(c["link"])}">{e(c["evidence_label"])} {e(c["location_text"])}</a>' for c in cs)

    def fsec(title, items):
        out = [f"<h2>{e(title)}</h2>"]
        if not items:
            out.append("<p>None.</p>")
        for d in items:
            q = "".join(f"<blockquote>{e(c['quote'][:300])}</blockquote>" for c in d["citations"][:3] if c["quote"])
            orig = f"<div class=m>original machine text: {e(d['original_claim'])}</div>" if d.get("original_claim") else ""
            out.append(f"<div class=f><b>{e(d['label'])}</b> {e(d['claim'])}{orig}<div class=m>confidence "
                       f"<b>{d['confidence']:.2f}</b> ({e(d['status'])}, reviewer: {e(d['review_status'])}) - "
                       f"{e(d['confidence_explanation'])}</div><div class=m>sources: {cites(d['citations'])}</div>{q}</div>")
        return "".join(out)

    tl = "".join(f"<tr><td>{e(x['ts'] or 'undated')}</td><td>{e(x['description'][:300])}"
                 f"{' <b>[CONFLICT]</b>' if any(f.startswith('conflict:') for f in x['flags']) else ''}</td>"
                 f"<td>{x['confidence']:.2f}</td><td>{cites(x['citations'][:3])}</td></tr>" for x in r["timeline"])
    inv = "".join(f"<tr><td><a href='{e(x['link'])}'>{e(x['label'])}</a></td><td>{e(x['filename'])}</td>"
                  f"<td><code>{e(x['sha256'])}</code></td><td>{e(', '.join(x['flags']) or '-')}</td></tr>"
                  for x in r["evidence"])
    summ = "".join(f"<li>{e(s['text'])} {e(', '.join(s['cites']))}</li>" for s in r["summary"]["sentences"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{e(r['title'])}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:960px;margin:2em auto;padding:0 16px;color:#1a1a1a}}
.f{{border-left:3px solid #8a8f98;padding:4px 10px;margin:10px 0}}.m{{color:#555;font-size:.9em}}
blockquote{{margin:4px 0 4px 10px;color:#444;font-style:italic}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:4px;font-size:.9em;vertical-align:top}}.d{{background:#f4f4f4;padding:10px}}</style>
</head><body><h1>{e(r['title'])}</h1><p class=m>Version {r['version']} - {e(r['generated_at'])}</p>
<p class=d>{e(r['disclaimer'])}</p><h2>Summary</h2><ul>{summ}</ul>
{fsec('Key findings', r['key_findings'])}{fsec('Conflicts and contradictions', r['timeline_conflicts'])}
{fsec('Forensic and authenticity indicators', r['forensic'])}
<h2>Timeline</h2><table><tr><th>When</th><th>Event</th><th>Conf.</th><th>Sources</th></tr>{tl}</table>
{fsec('Unverified findings', r['unverified'])}
<h2>Evidence inventory</h2><table><tr><th>Label</th><th>File</th><th>SHA-256</th><th>Flags</th></tr>{inv}</table>
<h2>Limitations</h2><ul>{''.join(f'<li>{e(x)}</li>' for x in r['limitations'])}</ul>
<h2>Methodology</h2><p>{e(r['methodology'])}</p></body></html>"""


# ----------------------------------------------------------------- PDF
FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial Unicode.ttf",
                   "C:/Windows/Fonts/arial.ttf"]


def to_pdf(r: dict) -> bytes:
    from fpdf import FPDF
    pdf = FPDF()
    pdf.set_auto_page_break(True, margin=15)
    pdf.add_page()
    font = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    if font:
        pdf.add_font("U", "", font)
        bold = font.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
        pdf.add_font("U", "B", bold if Path(bold).exists() else font)
        fam = "U"
    else:
        fam = "Helvetica"

    def t(x: str) -> str:
        return x if font else x.encode("latin-1", "replace").decode("latin-1")

    W = pdf.epw

    def h(text, size=14):
        pdf.set_font(fam, "B", size)
        pdf.multi_cell(W, 8, t(text), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    def p(text, size=9.5, link=""):
        pdf.set_font(fam, "", size)
        if link:
            pdf.set_text_color(20, 70, 160)
        pdf.multi_cell(W, 5, t(text), new_x="LMARGIN", new_y="NEXT", link=link)
        pdf.set_text_color(0, 0, 0)

    def cites(cs):
        for c in cs[:4]:
            p(f"   -> {c['evidence_label']} {c['location_text']} ({c['filename']})", 8.5, link=c["link"])
            if c["quote"]:
                p(f'      "{c["quote"][:220]}"', 8.5)

    h(r["title"], 16)
    p(f"Version {r['version']} - generated {r['generated_at']}", 8.5)
    pdf.ln(2)
    p(r["disclaimer"], 8.5)
    pdf.ln(2)
    h("Summary")
    for s in r["summary"]["sentences"]:
        p("- " + s["text"] + (f" [{', '.join(s['cites'])}]" if s["cites"] else ""))
    for title, items in (("Key findings", r["key_findings"]), ("Conflicts and contradictions", r["timeline_conflicts"]),
                         ("Forensic and authenticity indicators", r["forensic"])):
        pdf.ln(2)
        h(title)
        if not items:
            p("None.")
        for d in items:
            pdf.set_font(fam, "B", 9.5)
            pdf.multi_cell(W, 5, t(f"{d['label']}  {d['claim']}"), new_x="LMARGIN", new_y="NEXT")
            p(f"confidence {d['confidence']:.2f} ({d['status']}, reviewer: {d['review_status']}) - "
              f"{d['confidence_explanation']}", 8.5)
            cites(d["citations"])
            pdf.ln(1)
    pdf.ln(2)
    h("Timeline")
    for e in r["timeline"]:
        flag = " [CONFLICT]" if any(x.startswith("conflict:") for x in e["flags"]) else ""
        p(f"{e['ts'] or 'undated'}{flag}: {e['description'][:250]} (conf {e['confidence']:.2f})")
        cites(e["citations"][:2])
    pdf.ln(2)
    h("Unverified findings")
    for d in r["unverified"] or [None]:
        if d is None:
            p("None.")
            break
        p(f"{d['label']} [UNVERIFIED] {d['claim']} (conf {d['confidence']:.2f}; {d['critic_note']})")
        cites(d["citations"][:2])
    pdf.ln(2)
    h("Evidence inventory")
    for e in r["evidence"]:
        p(f"{e['label']}  {e['filename']}  ({e['mime']})", link=e["link"])
        p(f"   SHA-256 {e['sha256']}   flags: {', '.join(e['flags']) or '-'}", 8)
    pdf.ln(2)
    h("Limitations")
    for x in r["limitations"] or ["None recorded."]:
        p("- " + x, 8.5)
    h("Methodology")
    p(r["methodology"], 8.5)
    return bytes(pdf.output())


# ----------------------------------------------------------------- DOCX
def _hyperlink(paragraph, url: str, text: str):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1F4E9A")
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(color)
    rpr.append(u)
    run.append(rpr)
    txt = OxmlElement("w:t")
    txt.text = text
    txt.set(qn("xml:space"), "preserve")
    run.append(txt)
    link.append(run)
    paragraph._p.append(link)


def to_docx(r: dict) -> bytes:
    import docx
    d = docx.Document()
    d.add_heading(r["title"], 0)
    d.add_paragraph(f"Version {r['version']} - generated {r['generated_at']}")
    d.add_paragraph().add_run(r["disclaimer"]).italic = True
    d.add_heading("Summary", 1)
    for s in r["summary"]["sentences"]:
        d.add_paragraph(s["text"] + (f" [{', '.join(s['cites'])}]" if s["cites"] else ""), style="List Bullet")

    def cites(cs):
        for c in cs[:4]:
            para = d.add_paragraph("Source: ")
            _hyperlink(para, c["link"], f"{c['evidence_label']} {c['location_text']} ({c['filename']})")
            if c["quote"]:
                d.add_paragraph(f"\u201c{c['quote'][:300]}\u201d").style = "Quote"

    for title, items in (("Key findings", r["key_findings"]), ("Conflicts and contradictions", r["timeline_conflicts"]),
                         ("Forensic and authenticity indicators", r["forensic"]),
                         ("Unverified findings", r["unverified"])):
        d.add_heading(title, 1)
        if not items:
            d.add_paragraph("None.")
        for f in items:
            para = d.add_paragraph()
            para.add_run(f"{f['label']} ").bold = True
            para.add_run(f["claim"])
            d.add_paragraph(f"Confidence {f['confidence']:.2f} ({f['status']}, reviewer: {f['review_status']}) - "
                            f"{f['confidence_explanation']}")
            cites(f["citations"])
    d.add_heading("Timeline", 1)
    for e in r["timeline"]:
        flag = " [CONFLICT]" if any(x.startswith("conflict:") for x in e["flags"]) else ""
        d.add_paragraph(f"{e['ts'] or 'undated'}{flag}: {e['description'][:300]} (conf {e['confidence']:.2f})",
                        style="List Bullet")
        cites(e["citations"][:2])
    d.add_heading("Evidence inventory", 1)
    tbl = d.add_table(rows=1, cols=4)
    for i, hdr in enumerate(("Label", "File", "SHA-256", "Flags")):
        tbl.rows[0].cells[i].text = hdr
    for e in r["evidence"]:
        row = tbl.add_row().cells
        row[0].text = ""
        _hyperlink(row[0].paragraphs[0], e["link"], e["label"])
        row[1].text, row[2].text, row[3].text = e["filename"], e["sha256"], ", ".join(e["flags"]) or "-"
    d.add_heading("Limitations", 1)
    for x in r["limitations"] or ["None recorded."]:
        d.add_paragraph(x, style="List Bullet")
    d.add_heading("Methodology", 1)
    d.add_paragraph(r["methodology"])
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
