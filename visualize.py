"""Attention maps for every layer/head; NumPy entropy and raw NPZ export."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from tokenizers import Tokenizer
from model import Config, MultiHeadAttention, build_model, greedy_decode, BOS, EOS

def load_checkpoint(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model(saved['kind'], Config(**saved['config']))
    model.load_state_dict(saved['model'])
    return model.eval(), saved

def render(checkpoint, data, output, source=None, target=None):
    output.mkdir(parents=True, exist_ok=True)
    model, saved = load_checkpoint(checkpoint)
    if saved['kind'] != 'transformer':
        raise ValueError('Use a Transformer checkpoint for multi-head plots')
    tokenizer = Tokenizer.from_file(str(data/'tokenizer.json'))
    if source is None:
        # Fixed selection rule independent of model outcomes: first short held-out pair.
        rows = json.loads((data/'splits.json').read_text(encoding='utf-8'))['test']
        row = next((r for r in rows if 5 <= len(r['src']) <= 22 and len(r['tgt']) <= 24), rows[0])
        source, target = row['source'], row['target']
    src_ids = [BOS] + tokenizer.encode(source).ids + [EOS]
    dec_ids = [BOS] + tokenizer.encode(target).ids
    if max(len(src_ids),len(dec_ids)) > model.config.max_length:
        raise ValueError('Text exceeds checkpoint maximum length')
    src, dec = torch.tensor([src_ids]), torch.tensor([dec_ids])
    for module in model.modules():
        if isinstance(module, MultiHeadAttention):
            module.capture = True
    with torch.no_grad():
        model(src,dec)
    groups = {
        'encoder': [layer.attention.weights[0].numpy() for layer in model.encoder],
        'decoder': [layer.self_attention.weights[0].numpy() for layer in model.decoder],
        'cross': [layer.cross_attention.weights[0].numpy() for layer in model.decoder],
    }
    def labels(ids):
        return [tokenizer.id_to_token(i).replace('Ġ','·').replace('Ċ','↵') for i in ids]
    sl,tl=labels(src_ids),labels(dec_ids)
    statistics=[]
    for name, matrices in groups.items():
        xlabels=tl if name=='decoder' else sl
        ylabels=sl if name=='encoder' else tl
        fig,axes=plt.subplots(model.config.layers,model.config.heads,
            figsize=(model.config.heads*4.5,model.config.layers*4),squeeze=False,constrained_layout=True)
        for layer,heads in enumerate(matrices):
            for head,matrix in enumerate(heads):
                ax=axes[layer,head]
                image=ax.imshow(matrix,cmap='viridis',vmin=0,vmax=1,aspect='auto')
                ax.set_title(f'Layer {layer+1} · Head {head+1}',fontsize=10)
                ax.set_xticks(range(len(xlabels)),xlabels,rotation=90,fontsize=6)
                ax.set_yticks(range(len(ylabels)),ylabels,fontsize=6)
                entropy=-(matrix*np.log(np.clip(matrix,1e-12,None))).sum(-1)
                statistics.append({'attention':name,'layer':layer+1,'head':head+1,
                    'mean_entropy_nats':float(entropy.mean()),'mean_peak_weight':float(matrix.max(-1).mean())})
        fig.suptitle(f'{name.title()} attention — held-out reference, teacher forcing',fontsize=14)
        fig.colorbar(image,ax=axes.ravel().tolist(),shrink=.7,label='Attention probability')
        fig.savefig(output/f'{name}_attention.png',dpi=150)
        plt.close(fig)
    np.savez_compressed(output/'attention_arrays.npz',**{k:np.stack(v) for k,v in groups.items()})
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
    for name in groups:
        values=[np.mean([s['mean_entropy_nats'] for s in statistics if s['attention']==name and s['layer']==i+1]) for i in range(model.config.layers)]
        ax.plot(range(1,model.config.layers+1),values,marker='o',label=name)
    ax.set(xlabel='Layer',ylabel='Mean attention entropy (nats)',title='Attention concentration across layers')
    ax.set_xticks(range(1,model.config.layers+1))
    ax.legend()
    fig.savefig(output/'attention_entropy.png',dpi=150)
    plt.close(fig)
    # Disable capture before generation so reference maps remain clearly defined.
    for module in model.modules():
        if isinstance(module,MultiHeadAttention):
            module.capture=False
    generated=tokenizer.decode(greedy_decode(model,src,model.config.max_length)[0].tolist())
    report={'source':source,'reference':target,'generated':generated,'checkpoint':str(checkpoint),
        'mode':'teacher-forced reference attention; probabilities before dropout',
        'interpretation':'Entropy measures concentration, not causal explanation or translation correctness.',
        'statistics':statistics}
    (output/'attention_analysis.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,default=Path('runs/benchmark/transformer_seed11.pt'))
    p.add_argument('--data',type=Path,default=Path('data/opus_en_it'))
    p.add_argument('--output',type=Path,default=Path('runs/benchmark/figures'))
    p.add_argument('--source-text')
    p.add_argument('--target-text')
    args=p.parse_args()
    if (args.source_text is None)!=(args.target_text is None):
        p.error('Supply both source and target text, or neither')
    torch.set_num_threads(4)
    print(json.dumps(render(args.checkpoint,args.data,args.output,args.source_text,args.target_text),indent=2,ensure_ascii=False))

if __name__=='__main__':
    main()
