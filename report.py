"""Generate experiment charts, paired bootstrap intervals and a readable HTML report."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from tokenizers import Tokenizer
from model import greedy_decode
from data import collate
from frontend import decorate
from visualize import load_checkpoint, render

def bootstrap(a,b,seed=2026,repetitions=2000):
    rng=np.random.default_rng(seed)
    na,nb=np.asarray(a['sentence_nll']),np.asarray(b['sentence_nll'])
    counts=np.asarray(a['sentence_tokens'])
    assert np.array_equal(counts,b['sentence_tokens'])
    values=[]
    for _ in range(repetitions):
        ids=rng.integers(0,len(counts),len(counts))
        values.append(100*(1-np.exp((na[ids].sum()-nb[ids].sum())/counts[ids].sum())))
    return np.percentile(values,[2.5,97.5]).tolist()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=Path('runs/benchmark'))
    p.add_argument('--data',type=Path,default=Path('data/opus_en_it'))
    args=p.parse_args()
    torch.set_num_threads(4)
    settings=json.loads((args.run/'settings.json').read_text(encoding='utf-8'))
    manifest=json.loads((args.data/'manifest.json').read_text(encoding='utf-8'))
    summary=json.loads((args.run/'summary.json').read_text(encoding='utf-8'))
    figures=args.run/'figures'
    figures.mkdir(exist_ok=True)
    reports={}
    for seed in settings['seeds']:
        for kind in ('transformer','lstm'):
            reports[kind,seed]=json.loads((args.run/f'{kind}_seed{seed}.json').read_text(encoding='utf-8'))
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    colors={'transformer':'#2166ac','lstm':'#d95f02'}
    for (kind,seed),r in reports.items():
        history=r['history']
        x=[h['target_tokens']/1000 for h in history]
        for ax,key in zip(axes[:2],['validation_perplexity','pre_clip_grad_norm']):
            ax.plot(x,[h[key] for h in history],color=colors[kind],alpha=.65,label=f'{kind} · {seed}')
            ax.set_xlabel('Training target tokens (thousands)')
    axes[0].set(ylabel='Validation perplexity (log scale)',yscale='log',title='Validation learning curves')
    axes[1].set(ylabel='Gradient norm before clipping',title='Gradient stabilization samples')
    axes[1].axhline(settings['clip'],color='grey',linestyle='--',label='Clipping threshold')
    axes[2].set(ylabel='Learning rate',title='Optimization schedules')
    steps=np.arange(1,settings['steps']+1)
    rates=settings['transformer_lr']*np.minimum(steps/settings['warmup'],np.sqrt(settings['warmup']/steps))
    axes[2].plot(steps,rates,color=colors['transformer'],label='Transformer')
    axes[2].plot(steps,np.full_like(steps,settings['lstm_lr'],dtype=float),color=colors['lstm'],label='LSTM')
    axes[2].set_xlabel('Optimizer update')
    axes[2].legend()
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=7)
    fig.savefig(figures/'training.png',dpi=150)
    plt.close(fig)
    rows=[]
    intervals={}
    for seed in settings['seeds']:
        a,b=reports['transformer',seed],reports['lstm',seed]
        interval=bootstrap(a['test'],b['test'])
        intervals[str(seed)]=interval
        improvement=100*(1-a['test']['perplexity']/b['test']['perplexity'])
        rows.append(f"<tr><td>{seed}</td><td>{a['training_target_tokens']:,}</td><td>{a['test']['perplexity']:.2f}</td><td>{b['test']['perplexity']:.2f}</td><td>{improvement:.2f}%</td><td>{interval[0]:.2f}% to {interval[1]:.2f}%</td></tr>")
    (args.run/'bootstrap.json').write_text(json.dumps({'intervals':intervals,'repetitions':2000,
        'interpretation':'Paired sentence bootstrap conditional on each trained pair; not a confidence interval over training seeds.'},indent=2),encoding='utf-8')
    first=settings['seeds'][0]
    attention=render(args.run/f'transformer_seed{first}.pt',args.data,figures)
    split=json.loads((args.data/'splits.json').read_text(encoding='utf-8'))['test']
    tok=Tokenizer.from_file(str(args.data/'tokenizer.json'))
    examples=[dict(source=r['source'],reference=r['target']) for r in split[:5]]
    for kind in ('transformer','lstm'):
        model,_=load_checkpoint(args.run/f'{kind}_seed{first}.pt')
        src,_,_=collate(split[:5])
        predicted=greedy_decode(model,src,model.config.max_length)
        for example,tokens in zip(examples,predicted):
            example[kind]=tok.decode(tokens.tolist())
    (args.run/'translations.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False),encoding='utf-8')
    sample_html=''.join('<tr>'+''.join(f'<td>{html.escape(e[k])}</td>' for k in ('source','reference','transformer','lstm'))+'</tr>' for e in examples)
    passed=summary['all_seeds_reach_10_percent']
    finding=('The 10% target was reached in every tested seed.' if passed else 'The 10% target was not reached in every tested seed.')
    a,b=reports['transformer',first],reports['lstm',first]
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Transformer versus LSTM experiment</title>
<style>body{{max-width:1180px;margin:40px auto;padding:0 24px;font:16px/1.55 system-ui;color:#182235;background:#f7f9fc}}h1,h2{{line-height:1.2}}section{{background:white;padding:24px;margin:20px 0;border-radius:12px;border:1px solid #dce3ed}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:10px;text-align:left;border-bottom:1px solid #dce3ed;vertical-align:top}}img{{max-width:100%;height:auto}}.finding{{font-size:20px;color:#174e81}}code{{background:#eaf0f7;padding:2px 5px}}a{{color:#175ca3}}</style>
<h1>Transformer versus attention-based LSTM</h1><p>Original post-layer-normalization architecture · CPU-scale English–Italian experiment</p>
<section><p class="finding">{html.escape(finding)} Mean relative reduction: {summary['mean_improvement_percent']:.2f}%.</p>
<p>These are results for this dataset subset, configuration and budget. They do not reproduce the paper's WMT result, establish convergence, or prove that one architecture is universally better. Inspect the generated translations below before judging practical translation quality.</p></section>
<section><h2>Matched experiment</h2><p>{manifest['splits']['train']['after_filter']:,} training pairs, {manifest['splits']['validation']['after_filter']:,} validation pairs and {manifest['splits']['test']['after_filter']:,} test pairs. Shared train-only byte-level BPE with {manifest['vocab_size']:,} tokens; duplicate normalized sources removed before splitting. Both models receive the identical shuffled batch schedule per seed, including source and target token counts. Test scores use final equal-budget checkpoints.</p>
<p>Transformer: {a['parameters']:,} parameters; LSTM: {b['parameters']:,}. The small profile has {a['config']['layers']} layers, dimension {a['config']['dim']}, {a['config']['heads']} attention heads. A separate six-layer, dimension-512 paper-base profile is implemented but was not trained here.</p>
<table><tr><th>Seed</th><th>Training target tokens/model</th><th>Transformer test PPL</th><th>LSTM test PPL</th><th>Reduction</th><th>95% paired bootstrap interval</th></tr>{''.join(rows)}</table>
<p>Intervals resample the same held-out sentence indices for each model; they describe test-sample uncertainty conditional on that trained pair. Variation across the three seeds is reported separately in <a href="summary.json">summary.json</a>. Perplexity is exp(total unsmoothed target negative log-likelihood / non-padding target tokens), including EOS.</p></section>
<section><h2>Training and stabilization</h2><img src="figures/training.png" alt="Learning curves, gradient norms and learning rates"><p>Both models use Adam, label smoothing and gradient clipping. The Transformer uses warmup and inverse-square-root decay; the LSTM uses a fixed learning rate. These preselected recipes were not tuned to the test set. A stronger baseline search, more training and more seeds may change the result.</p></section>
<section><h2>Generated translations</h2><p>First five test examples, seed {first}, greedy autoregressive generation. Examples are fixed by data order, not selected for quality.</p><table><tr><th>English</th><th>Reference Italian</th><th>Transformer</th><th>LSTM</th></tr>{sample_html}</table></section>
<section><h2>Attention across layers and heads</h2><p>Source: {html.escape(attention['source'])}<br>Reference: {html.escape(attention['reference'])}</p>
<p>These plots condition on the reference target tokens. Attention concentration is a descriptive statistic, not proof of linguistic understanding or a causal explanation.</p>
<img src="figures/encoder_attention.png" alt="All encoder layers and heads"><img src="figures/decoder_attention.png" alt="All decoder layers and heads"><img src="figures/cross_attention.png" alt="All cross attention layers and heads"><img src="figures/attention_entropy.png" alt="Mean entropy by layer">
<p>Raw matrices: <a href="figures/attention_arrays.npz">NumPy archive</a>; per-head statistics: <a href="figures/attention_analysis.json">analysis JSON</a>.</p></section>
<section><h2>Reproducibility and scope</h2><p>See <a href="settings.json">settings</a>, <a href="../../data/opus_en_it/manifest.json">data manifest</a> and the project README. This uses a random sentence split, not a document-held-out split. Related passages can occur in different splits. Long examples are filtered, which limits conclusions to shorter sequences. The old 60-step, word-token experiment is superseded and its scores are not comparable to these subword scores.</p><p>Sources: <a href="https://arxiv.org/abs/1706.03762">Attention Is All You Need</a>; <a href="https://huggingface.co/datasets/Helsinki-NLP/opus_books">OPUS Books</a>; <a href="https://aclanthology.org/D15-1166/">Luong attention</a>.</p></section></html>'''
    (args.run/'report.html').write_text(decorate(page, summary, manifest, settings),encoding='utf-8')
    print(f'Wrote {args.run / "report.html"}')

if __name__=='__main__':
    main()
