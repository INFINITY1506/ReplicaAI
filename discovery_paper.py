"""Generate an offline article directly from measured results."""
from html import escape
from corpus import read

LABELS={'Section-aware':'TF-IDF with headings','Dense':'BGE embeddings','Hybrid':'Reciprocal rank fusion','Reranked':'MiniLM baseline','Candidate':'Selected rule'}
STYLE="""
*{box-sizing:border-box}body{margin:0;background:#f4f6fa;color:#1d2943;font:16px/1.58 'Segoe UI',Arial,sans-serif}
main{max-width:930px;margin:28px auto;background:white;padding:5% 6%;border-top:6px solid #5140ce}
h1,h2{font-family:Georgia,serif;letter-spacing:-.035em;line-height:1.15}h1{font-size:clamp(32px,5vw,48px);margin:22px 0}h2{font-size:26px;margin:32px 0 10px}
small,footer{font-size:13px;color:#61728b}strong,a{color:#4536bd}a{text-decoration:none}summary{cursor:pointer}section{background:#f0effd;padding:16px 20px;border-radius:12px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:10px 9px;border-bottom:1px solid #e1e5ee}th{background:#f3f5fa}td:first-child,th:first-child{text-align:left}
tr:last-child td{font-weight:600;color:#463cc1}.bars{display:flex;height:16px;border-radius:6px;overflow:hidden;margin-top:18px}
code{font-size:12px;overflow-wrap:anywhere}footer{border-top:1px solid #d7deeb;margin-top:28px;padding-top:14px}
@media print{main{margin:0;max-width:none;padding:0}body{background:white;font-size:11pt}h2{break-after:avoid}table,section,.bars{break-inside:avoid}.scroll{overflow:visible}*{print-color-adjust:exact}}
"""
def article(path):
    r=read(path/'results.json')
    p=read(path/'plan.json')['plan']
    rule=r['winner']
    base,selected=r['metrics'][-2:]
    primary=r['primary']
    n=base['n']
    label='Held-out evaluation' if primary else 'Development study'
    labels={'detail':'passage length','agreement':'rank agreement','heading':'heading overlap',
            'numbers':'numerical cues','evaluation':'evaluation headings','exact':'term overlap',
            'methods':'method headings','context':'neighboring passages'}
    signals=' and '.join(labels[k] for k in rule['signals'])
    title='Can '+signals+' improve evidence retrieval?'
    pct=lambda x:f'{100*x:.2f}%'
    summary=f"On {n} questions from {base['papers']} papers, the selected rule placed annotated evidence first {selected['correct']} times ({pct(selected['hit1'])}), compared with {base['correct']} times ({pct(base['hit1'])}) for MiniLM."
    if primary:
        summary+=f" The paired change was {primary['delta']*100:+.2f} percentage points (95% bootstrap interval {100*primary['ci'][0]:+.2f} to {100*primary['ci'][1]:+.2f}, exact two-sided p = {primary['p']:.4f})."
        conclusion={'Improved':'The selected rule improved top-rank retrieval on this split. Replication on another corpus is needed.',
                    'Declined':'The selected rule reduced top-rank retrieval on this split. Retain the baseline.',
                    'Inconclusive':'The result does not establish an improvement. Retain the baseline. The data are also compatible with a modest reduction in retrieval accuracy.'}[primary['outcome']]
    else:
        conclusion='These results informed selection. A separate evaluation on fresh data is needed before claiming a gain.'
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{STYLE}</style>
<main><strong>ReplicaAI &nbsp; / &nbsp; Discovery 10</strong> &nbsp; · &nbsp; {label}
<h1>{escape(title)}</h1><small>Automated research report · {r['created'][:10]} · {escape(rule['source'])} proposal · Not peer reviewed</small>
<h2>Abstract</h2><p>We tested whether a simple change to the order of five candidate passages could help locate human-annotated evidence in NLP papers. {summary}</p>
<section><strong>Interpretation</strong><br>{conclusion}</section>
<h2>Hypothesis and selection</h2>
<p>We proposed three combinations of retrieval signals using summaries of development errors. We selected the highest development Hit@1, breaking ties by reciprocal rank and then proposal order. The original baseline found {p['observations']['firstHits']} first-place matches in {p['observations']['questions']} development questions.</p>
<div class="scroll"><table><tr><th>Proposal</th><th>Signals</th><th>Bonus</th><th>Dev hits</th><th>Hit@1</th></tr>"""
    for entry in sorted(r['dev'],key=lambda e:e['rule']==rule):
        v,m=entry['rule'],entry['metrics']
        html+=f"<tr><td>{v['id']}{' · selected' if v==rule else ''}</td><td>{' + '.join(v['signals'])}</td><td>{p['weights'][v['strength']]:.2f}</td><td>{m['correct']}</td><td>{pct(m['hit1'])}</td></tr>"
    html+=f"""</table></div><p><b>Proposed mechanism.</b> {escape(rule['reason'])}</p>
<h2>Design</h2><p>We used QASPER v0.3, retaining answerable questions with an exact, whitespace-normalized evidence match in the paper body. We pooled annotations across readers. Abstracts, captions and figures were excluded.</p>
<p>TF-IDF with section headings and dense BGE embeddings supplied two rankings. Reciprocal rank fusion (k = 10) selected 20 candidates. MiniLM ranked them and retained five. For original rank j starting at 1, each candidate received 1 − 0.20 × (j − 1) plus {p['weights'][rule['strength']]} times the sum of the two signals. Ties retained the original ordering.</p>"""
    definitions={'agreement':'Mean reciprocal rank across the lexical, dense and hybrid top-five lists, with zero for absence.',
        'detail':'One for passages of at least 70 whitespace-separated words, zero otherwise.',
        'numbers':'One for a numerical question with a number in the candidate.',
        'exact':'Fraction of filtered question terms present in the candidate.',
        'heading':'Overlap of filtered question terms with the heading divided by two, capped at one.',
        'evaluation':'One when both question and section match the evaluation patterns.',
        'methods':'One when both question and section match the methods patterns.',
        'context':'One if an adjacent paragraph is also in the top five.'}
    html+='<ul>'+''.join('<li>'+definitions[k]+'</li>' for k in rule['signals'])+'</ul>'
    if primary:
        html+=f"""<p>We froze the rule locally before loading test annotations. We selected one eligible question per paper by the smallest SHA-256 hash of the fixed prefix ReplicaAI-7: and question ID. {r['totalPapers']-n} of {r['totalPapers']} papers had no eligible question. Our single primary comparison was Hit@1 against MiniLM at α = 0.05 using exact McNemar testing. The percentile interval used 10,000 paired paper resamples (seed 42). Other comparisons are descriptive.</p>"""
    html+='<h2>Results</h2><div class="scroll"><table><tr><th>Ranking</th><th>First hits</th><th>Hit@1</th><th>Hit@5</th><th>MRR@5</th></tr>'
    for x in r['metrics']:
        html+=f"<tr><td>{LABELS[x['method']]}</td><td>{x['correct']} / {n}</td><td>{pct(x['hit1'])}</td><td>{pct(x['hit5'])}</td><td>{x['mrr']:.3f}</td></tr>"
    html+='</table></div><p>Hit@k counts questions with any annotated passage in the first k results. MRR@5 averages the reciprocal rank of the first match, with zero for a miss.</p>'
    if primary:
        a=primary
        html+='<div class="bars">'+''.join(f'<span style="background:{color};width:{100*a[k]/n}%"></span>' for k,color in [('wins','#08896e'),('ties','#dce3ef'),('losses','#d36943')])+'</div>'
        html+=f"<small>First-place outcomes · {a['wins']} corrected (green) · {a['ties']} unchanged (gray) · {a['losses']} lost (orange)</small>"
    html+=f"""<h2>Limitations and next study</h2>
<p>Reordering cannot recover missing candidates. Human annotations may omit relevant passages, and the evaluation excludes non-textual evidence. These data measure retrieval on one corpus. They do not establish answer accuracy, experimental reproduction or scientific novelty. A future study could test whether adding new candidate passages improves coverage on an independent corpus.</p>
<h2>References</h2><ol>
<li><a href="https://aclanthology.org/2021.naacl-main.365/">Dasigi et al. (2021). A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers.</a></li>
<li><a href="https://doi.org/10.1145/1571941.1572114">Cormack, Clarke and Büttcher (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.</a></li>
<li><a href="https://huggingface.co/BAAI/bge-small-en-v1.5">BAAI BGE small English v1.5 model card</a> and <a href="https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2">MS MARCO MiniLM-L6-v2 model card</a>.</li></ol>
<footer>Local protocol fingerprint<br><code>{r['planDigest']}</code><br>Plan frozen {p['frozenAt']} · Completed {r['finished']}</footer></main></html>"""
    return html
