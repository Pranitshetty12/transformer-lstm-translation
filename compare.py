"""Shared experiment with repeated seeds, token auditing and resumable checkpoints."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from dataclasses import replace
import numpy as np
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.nn import functional as F
from model import Config, PAD, build_model, greedy_decode
from data import prepare, collate, batch_schedule, digest

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

def n_parameters(model):
    return sum(p.numel() for p in model.parameters())

def match_lstm(config):
    target = n_parameters(build_model('transformer', config))
    # Analytic count for tied embeddings, two LSTM stacks, general attention and output bridge.
    def count(h):
        recurrent = 2 * (4*h*(config.dim+h+2) + (config.layers-1)*4*h*(2*h+2))
        return config.vocab_size*config.dim + recurrent + h*h + (2*h+1)*config.dim
    h = min(range(8, max(128, config.dim*3)+1), key=lambda h: abs(count(h)-target))
    return replace(config, lstm_hidden=h)

@torch.no_grad()
def evaluate(model, rows, batch_size, device, per_sentence=False):
    model.eval()
    nll, counts = [], []
    for start in range(0, len(rows), batch_size):
        src, dec, label = (x.to(device) for x in collate(rows[start:start+batch_size]))
        pred = model(src, dec)
        losses = F.cross_entropy(pred.transpose(1, 2), label, ignore_index=PAD, reduction='none')
        nll.extend(losses.sum(1).double().cpu().tolist())
        counts.extend(label.ne(PAD).sum(1).cpu().tolist())
    mean = sum(nll) / sum(counts)
    answer = {'nll': mean, 'perplexity': math.exp(mean), 'tokens': sum(counts)}
    if per_sentence:
        answer.update(sentence_nll=nll, sentence_tokens=counts)
    return answer

def lr_at(kind, step, args):
    if kind == 'lstm':
        return args.lstm_lr
    # Paper's inverse-square-root shape, expressed with an explicit peak LR.
    return args.transformer_lr * min(step/args.warmup, math.sqrt(args.warmup/step))

def train_one(kind, seed, config, rows, schedule, args, device, output):
    seed_all(seed)
    model = build_model(kind, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(.9, .98), eps=1e-9)
    prefix = output / f'{kind}_seed{seed}'
    checkpoint = prefix.with_suffix('.pt')
    history, start, token_count, source_count, best_val = [], 0, 0, 0, float('inf')
    signature = digest({'config': config.dictionary(), 'schedule': schedule,
        'data': args.data_hash, 'warmup': args.warmup, 'lr': [args.transformer_lr, args.lstm_lr],
        'label_smoothing': args.smoothing, 'clip': args.clip, 'seed': seed, 'kind': kind})
    if checkpoint.exists() and not args.resume:
        raise FileExistsError(f'{checkpoint} exists; use --resume or a new --output directory')
    if args.resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['signature'] != signature:
            raise ValueError('Resume configuration/data differs from checkpoint')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history, start = saved['history'], saved['step']
        token_count, source_count, best_val = saved['target_tokens'], saved['source_tokens'], saved['best_validation_nll']
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    started = time.perf_counter()
    for index in range(start, len(schedule)):
        model.train()
        src, dec, label = (x.to(device) for x in collate([rows['train'][i] for i in schedule[index]]))
        rate = lr_at(kind, index+1, args)
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        pred = model(src, dec)
        loss = F.cross_entropy(pred.transpose(1, 2), label, ignore_index=PAD, label_smoothing=args.smoothing)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite training loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip, error_if_nonfinite=True)
        optimizer.step()
        token_count += label.ne(PAD).sum().item()
        source_count += src.ne(PAD).sum().item()
        if (index+1) % args.eval_every == 0 or index+1 == len(schedule):
            val = evaluate(model, rows['validation'], args.batch_size, device)
            best_val = min(best_val, val['nll'])
            record = {'step': index+1, 'target_tokens': token_count, 'train_smoothed_loss': loss.item(),
                'validation_nll': val['nll'], 'validation_perplexity': val['perplexity'],
                'lr': rate, 'pre_clip_grad_norm': float(norm)}
            history.append(record)
            print(f'{kind} seed={seed} step={index+1} tokens={token_count} val_ppl={val["perplexity"]:.2f}', flush=True)
            torch.save({'kind': kind, 'config': config.dictionary(), 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'step': index+1, 'target_tokens': token_count,
                'source_tokens': source_count, 'history': history, 'best_validation_nll': best_val,
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                'signature': signature, 'data_hash': args.data_hash}, checkpoint)
    # Evaluate final-budget checkpoint, not a differently budgeted early-stopped model.
    test = evaluate(model, rows['test'], args.batch_size, device, per_sentence=True)
    report = {'kind': kind, 'seed': seed, 'parameters': n_parameters(model), 'config': config.dictionary(),
        'training_target_tokens': token_count, 'training_source_tokens': source_count,
        'schedule_sha256': digest(schedule), 'training_steps': len(schedule),
        'seconds_this_invocation': time.perf_counter()-started, 'test': test, 'history': history}
    prefix.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, default=Path('runs/benchmark'))
    p.add_argument('--data', type=Path, default=Path('data/opus_en_it'))
    p.add_argument('--tsv', type=Path)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--max-pairs', type=int, default=6000)
    p.add_argument('--vocab-size', type=int, default=1500)
    p.add_argument('--max-length', type=int, default=64)
    p.add_argument('--profile', choices=['cpu', 'paper-base'], default='cpu')
    p.add_argument('--steps', type=int, default=600)
    p.add_argument('--batch-size', type=int, default=24)
    p.add_argument('--seeds', type=int, nargs='+', default=[11, 22, 33])
    p.add_argument('--split-seed', type=int, default=2026)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--warmup', type=int)
    p.add_argument('--transformer-lr', type=float)
    p.add_argument('--lstm-lr', type=float, default=.001)
    p.add_argument('--smoothing', type=float, default=.1)
    p.add_argument('--clip', type=float, default=1.)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    args.warmup = args.warmup if args.warmup is not None else (4000 if args.profile=='paper-base' else 100)
    args.transformer_lr = args.transformer_lr if args.transformer_lr is not None else (512**-.5 * args.warmup**-.5 if args.profile=='paper-base' else .002)
    if min(args.steps, args.batch_size, args.eval_every, args.warmup, args.threads) <= 0:
        p.error('Steps, batch size, eval interval, warmup and threads must be positive')
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.prepare or not (args.data/'manifest.json').exists():
        rows, manifest = prepare(args.data, args.max_pairs, args.max_length, args.vocab_size, args.split_seed, args.tsv)
    else:
        manifest = json.loads((args.data/'manifest.json').read_text(encoding='utf-8'))
        rows = json.loads((args.data/'splits.json').read_text(encoding='utf-8'))
    for name in rows:
        if digest(rows[name]) != manifest['splits'][name]['sha256']:
            raise ValueError('Data manifest hash mismatch')
    if hashlib.sha256((args.data/'tokenizer.json').read_bytes()).hexdigest() != manifest['tokenizer_sha256']:
        raise ValueError('Tokenizer manifest hash mismatch')
    args.data_hash = digest(manifest)
    if args.profile == 'paper-base':
        config = Config(manifest['vocab_size'], dim=512, layers=6, heads=8, ff=2048, max_length=manifest['max_length'])
    else:
        config = Config(manifest['vocab_size'], max_length=manifest['max_length'])
    config = match_lstm(config)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(config=config.dictionary(), torch_version=torch.__version__, numpy_version=np.__version__)
    (args.output/'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    reports = []
    for seed in args.seeds:
        schedule = batch_schedule(rows['train'], args.batch_size, args.steps, seed)
        pair = [train_one(kind, seed, config, rows, schedule, args, device, args.output) for kind in ('transformer', 'lstm')]
        assert pair[0]['training_target_tokens'] == pair[1]['training_target_tokens']
        assert pair[0]['training_source_tokens'] == pair[1]['training_source_tokens']
        reports.extend(pair)
    improvements = [100*(1-reports[i]['test']['perplexity']/reports[i+1]['test']['perplexity']) for i in range(0,len(reports),2)]
    summary = {'device': str(device), 'data_manifest_sha256': args.data_hash,
        'checkpoint_selection': 'final equal-budget checkpoint',
        'per_seed_improvement_percent': dict(zip(map(str,args.seeds),improvements)),
        'mean_improvement_percent': float(np.mean(improvements)),
        'seed_std_percent': float(np.std(improvements, ddof=1)) if len(improvements)>1 else None,
        'all_seeds_reach_10_percent': bool(np.all(np.array(improvements)>=10)),
        'runs': [{k:v for k,v in r.items() if k not in ('history', 'config')} for r in reports]}
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='runs'}, indent=2))

if __name__ == '__main__':
    main()
