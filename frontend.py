"""Offline presentation shell for the experiment report; values come from saved runs."""
import re
from pathlib import Path


def decorate(page, summary, manifest, settings):
    sections = re.findall(r'<section>(.*?)</section>', page, re.S)
    names = ['Overview', 'Benchmark', 'Training', 'Translations', 'Attention', 'Method & sources']
    ids = ['overview', 'benchmark', 'training', 'translations', 'attention', 'method']
    nav = ''.join(f'<a href="#{key}"><span>0{i+1}</span>{name}</a>' for i,(key,name) in enumerate(zip(ids,names)))
    panels = []
    for i,(key,body) in enumerate(zip(ids, sections)):
        body = re.sub(r'<table>(.*?)</table>', r'<div class="table-wrap"><table>\1</table></div>', body, flags=re.S)
        if key == 'attention':
            tabs = '<div class="tabs" role="tablist" aria-label="Attention view">' + ''.join(f'<button role="tab" aria-selected="{str(j==0).lower()}" aria-controls="attention-{j}" id="tab-{j}" tabindex="{0 if j==0 else -1}" data-view="{j}">{label}</button>' for j,label in enumerate(['Encoder','Decoder','Cross-attention','Entropy'])) + '</div>'
            counter = iter(range(4))
            def panel(m):
                j=next(counter)
                return f'<div role="tabpanel" id="attention-{j}" aria-labelledby="tab-{j}" {"hidden" if j else ""}><a class="zoom" href="{m[1]}" target="_blank" rel="noopener"><img src="{m[1]}" alt="{m[2]}" loading="lazy"><span>Open full-size figure ↗</span></a></div>'
            body=re.sub(r'<img src="([^"]+)" alt="([^"]+)">',panel,body)
            body=body.replace('<div role="tabpanel"',tabs+'<div role="tabpanel"',1)
        panels.append(f'<section id="{key}" class="panel"><div class="section-number">EXPERIMENT / 0{i+1}</div>{body}</section>')
    runs=summary['runs']
    means={kind:sum(r['test']['perplexity'] for r in runs if r['kind']==kind)/sum(r['kind']==kind for r in runs) for kind in ['transformer','lstm']}
    bars=''.join(f'<div class="bar-row"><div><strong>{label}</strong><span>{means[kind]:.2f} PPL</span></div><div class="bar-track"><div class="bar {kind}" style="width:{100*means[kind]/max(means.values()):.2f}%"></div></div></div>' for kind,label in [('transformer','Transformer'),('lstm','Attentive LSTM')])
    hero=f'''<header class="hero"><div><div class="eyebrow">SEQUENCE MODELLING · RESEARCH DEMONSTRATION</div><h1>Transformer<br><em>Architecture</em></h1><p>A from-scratch Transformer and a matched LSTM baseline. Explore the architecture, follow the training, and inspect what the models learned.</p><div class="hero-links"><a class="primary" href="#benchmark">Explore the results ↓</a><a href="#attention">Inspect attention ↗</a></div><div class="byline">Pranit Shetty <span>B.Tech. CSE (Data Science)</span></div></div><div class="result-card"><div class="eyebrow">HELD-OUT PERPLEXITY</div><div class="big-number">{summary['mean_improvement_percent']:.1f}<span>%</span></div><h2>Mean relative reduction</h2><p>Transformer vs. attentive LSTM across {len(settings['seeds'])} training seeds</p>{bars}<div class="result-note">Lower perplexity is better. Means across seeds; relative reduction is averaged per seed.</div></div></header>'''
    metrics=f'''<div class="metrics"><div><span>Training pairs</span><strong>{manifest['splits']['train']['after_filter']:,}</strong><small>OPUS Books · EN → IT</small></div><div><span>Training seeds</span><strong>{len(settings['seeds']):02d}</strong><small>Matched batches within each seed</small></div><div><span>Updates / model</span><strong>{settings['steps']:,}</strong><small>Final equal-budget checkpoints</small></div><div><span>Evaluation</span><strong>CPU scale</strong><small>Saved experiment · no live training</small></div></div>'''
    template=Path(__file__).with_name('frontend.html').read_text(encoding='utf-8')
    for key,value in {'NAV':nav,'HERO':hero,'METRICS':metrics,'PANELS':''.join(panels)}.items():
        template=template.replace('{{'+key+'}}',value)
    return template
