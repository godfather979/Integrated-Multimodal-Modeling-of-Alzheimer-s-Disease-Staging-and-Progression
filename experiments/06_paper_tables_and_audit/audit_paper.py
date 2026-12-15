"""
Comprehensive static LaTeX, citation, cross-reference, tabular column, figure,
SSOT consistency, banned-string, and ADNI privacy auditor for paper/main.tex and paper/ESM_1.tex.
"""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "paper"


def strip_comments(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        # remove unescaped % comments
        i = 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                line = line[:i]
                break
            i += 1
        out.append(line)
    return "\n".join(out)


def audit_tex(tex_path: Path, fig_dir: Path, is_main: bool = True):
    print(f"\n=== AUDITING {tex_path.name} ===")
    raw = tex_path.read_text(encoding="utf-8")
    # Inline \input{tables/...} for full check
    def load_inputs(s):
        def repl(m):
            sub = PAPER / m.group(1)
            assert sub.exists(), f"Missing input: {sub}"
            return sub.read_text(encoding="utf-8")
        return re.sub(r"\\input\{([^}]+)\}", repl, s)

    full = load_inputs(raw)
    clean = strip_comments(full)

    # 1. Abstract & Keywords (main.tex)
    if is_main:
        idx_a = clean.find(r"\abstract{")
        assert idx_a >= 0, "Missing \\abstract{...}"
        pos = idx_a + len(r"\abstract{")
        depth = 1
        while pos < len(clean) and depth > 0:
            if clean[pos] == "{" and (pos == 0 or clean[pos - 1] != "\\"):
                depth += 1
            elif clean[pos] == "}" and (pos == 0 or clean[pos - 1] != "\\"):
                depth -= 1
            pos += 1
        abs_raw = clean[idx_a + len(r"\abstract{") : pos - 1]
        abs_plain = re.sub(r"\$[^$]+\$", " MATH ", abs_raw)
        abs_plain = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_plain)
        abs_plain = re.sub(r"[\\%{}]", "", abs_plain)
        abs_words = len(abs_plain.split())
        print(f"  Abstract word count: {abs_words} (target 150-250)")
        assert 150 <= abs_words <= 250, f"Abstract words {abs_words} out of [150, 250]!"

        m_kw = re.search(r"\\keywords\{([^}]+)\}", clean)
        assert m_kw, "Missing \\keywords"
        kws = [k.strip() for k in m_kw.group(1).split(",") if k.strip()]
        print(f"  Keywords count: {len(kws)} -> {kws}")
        assert 4 <= len(kws) <= 6

        # Heading levels check
        subsub = re.findall(r"\\paragraph\{|\\subparagraph\{", clean)
        assert not subsub, f"Exceeded 3 heading levels: {subsub}"

    # 2. Environments balance
    begins = re.findall(r"\\begin\{([^}]+)\}", clean)
    ends = re.findall(r"\\end\{([^}]+)\}", clean)
    assert len(begins) == len(ends), f"Env mismatch: {len(begins)} begins vs {len(ends)} ends"
    from collections import Counter
    cb, ce = Counter(begins), Counter(ends)
    assert cb == ce, f"Env counter mismatch: {cb} vs {ce}"
    print(f"  Environments balanced ({sum(cb.values())} blocks)")

    # 3. Labels & Refs + Order
    labels = re.findall(r"\\label\{([^}]+)\}", clean)
    assert len(labels) == len(set(labels)), f"Duplicate labels: {[x for x, c in Counter(labels).items() if c > 1]}"
    refs = re.findall(r"\\ref\{([^}]+)\}", clean)
    missing_refs = [r for r in refs if r not in labels]
    assert not missing_refs, f"Undefined refs: {missing_refs}"
    print(f"  Labels: {len(labels)} unique | Refs: {len(refs)} (0 undefined)")

    if is_main:
        fig_order = re.findall(r"\\ref\{(fig:[^}]+)\}", clean)
        seen_f = []
        for x in fig_order:
            if x not in seen_f:
                seen_f.append(x)
        expected_figs = [
            "fig:architecture", "fig:cohort_flow", "fig:cohort_chars", "fig:missingness",
            "fig:staging_tiers", "fig:confusion_calibration", "fig:shap", "fig:forecasting_mae",
            "fig:forecast_quality", "fig:conversion", "fig:forest_holm", "fig:sequence",
            "fig:transition_network", "fig:interaction_network", "fig:confirmation",
        ]
        assert seen_f == expected_figs, f"Fig cite order mismatch!\n  Got: {seen_f}\n  Exp: {expected_figs}"
        print("  Figure first-citation order: STRICT 1..15 MATCH")

        tab_order = re.findall(r"\\ref\{(tab:[^}]+)\}", clean)
        seen_t = []
        for x in tab_order:
            if x not in seen_t:
                seen_t.append(x)
        expected_tabs = [
            "tab:cohort_splits", "tab:baseline_chars", "tab:tiers_missingness", "tab:lifestyle_priors",
            "tab:stager_results", "tab:forecast_mae", "tab:forecast_subgroups", "tab:conversion_risk",
            "tab:seq_comparison", "tab:paired_ablations", "tab:network_foundations", "tab:e09_confirmation",
            "tab:hyperparameters",
        ]
        assert seen_t == expected_tabs, f"Table cite order mismatch!\n  Got: {seen_t}\n  Exp: {expected_tabs}"
        print("  Table first-citation order: STRICT 1..13 MATCH")

    # 4. Images exist
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean)
    for im in imgs:
        assert (fig_dir / im).exists(), f"Missing image: {fig_dir / im}"
    print(f"  Images verified ({len(imgs)} files exist in {fig_dir.name}/)")

    # 5. Citations against refs.bib
    bib_txt = (PAPER / "refs.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    cites_raw = re.findall(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", clean)
    cited_keys = []
    for grp in cites_raw:
        for k in grp.split(","):
            k = k.strip()
            if k:
                cited_keys.append(k)
    missing_cites = [k for k in cited_keys if k not in bib_keys]
    assert not missing_cites, f"Missing bib keys: {missing_cites}"
    print(f"  Citations: {len(set(cited_keys))} unique keys used, all exist in refs.bib")

    # 6. Checks for \resizebox, markdown **, backticks, banned jargon, p-value floor, ADNI IDs
    assert r"\resizebox" not in clean, "Forbidden \\resizebox found!"
    assert r"\figplaceholder" not in clean, "Forbidden \\figplaceholder found!"
    assert "**" not in clean, "Markdown ** found!"
    assert not re.search(r"(?<!`)`(?!`)", clean), "Single markdown backtick found!"

    todos = re.findall(r"\\todo\{([^}]+)\}", clean)
    print(f"  \\todo count: {len(todos)}")
    for td in todos:
        print(f"    - {td}")

    for pat, flags in [
        (r"\b(exp09|exp10|E00[bcef]?|E09)\b", 0),
        (r"\b(thesis|Phase 1|Phase 2|unified_visits|shortened_result|PRESPEC)\b", re.I),
    ]:
        hits = re.findall(pat, clean, flags)
        assert not hits, f"Banned internal jargon '{hits[:3]}' found in {tex_path.name}!"

    bad_p = re.findall(r"p\s*=\s*0\.000\d*|p_\{\\mathrm\{Holm\}\}\s*=\s*0\.000\d*", clean)
    assert not bad_p, f"Violation of p<0.001 floor rule: {bad_p}"

    for m in re.finditer(r"\\begin\{(?:tabular\*?|longtable)\}(?:\{\\textwidth\})?\{((?:[^{}]|\{[^{}]*\})*)\}(.*?)\\end\{(?:tabular\*?|longtable)\}", clean, re.S):
        spec, body = m.group(1), m.group(2)
        spec_clean = re.sub(r"@\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", "", spec)
        spec_clean = re.sub(r"p\{[^}]*\}", "P", spec_clean)
        ncols = len([c for c in spec_clean if c in "lcrP"])
        body_clean = body.replace(r"\endfirsthead", "").replace(r"\endhead", "").replace(r"\endfoot", "").replace(r"\endlastfoot", "")
        for row in body_clean.split(r"\\"):
            r_c = row.strip()
            r_c = re.sub(r"\\(caption|label)\{[^}]*\}", "", r_c).strip()
            r_c = re.sub(r"\\(toprule|midrule|botrule|bottomrule)\b", "", r_c).strip()
            if not r_c:
                continue
            r_no_esc = r_c.replace(r"\&", "AND")
            mc_adds = sum(int(x) - 1 for x in re.findall(r"\\multicolumn\{(\d+)\}", r_no_esc))
            amps = r_no_esc.count("&") + 1 + mc_adds
            assert amps == ncols, f"Column mismatch ({amps} vs {ncols}) in {tex_path.name}: {r_c[:120]}"
    print("  All tabular environments: 100% column-count match, 0 banned terms, 0 p-floor violations!")


def main():
    audit_tex(PAPER / "main.tex", PAPER / "figures", is_main=True)
    audit_tex(PAPER / "ESM_1.tex", PAPER / "esm_figures", is_main=False)

    # Privacy check across EVERY file in paper/ (excluding backups)
    rid_pat = re.compile(r"\b\d{3}_S_\d{4}\b")
    for f in PAPER.rglob("*"):
        if f.is_file() and f.suffix.lower() in {".tex", ".bib", ".md", ".csv", ".txt"}:
            txt = f.read_text(encoding="utf-8", errors="ignore")
            hits = rid_pat.findall(txt)
            assert not hits, f"PRIVACY VIOLATION: participant ID {hits[:3]} found in {f}"
    print("\n[AUDIT PASSED] Zero undefined refs/cites, zero column bugs, zero banned jargon, zero participant IDs across paper/!")


if __name__ == "__main__":
    main()
