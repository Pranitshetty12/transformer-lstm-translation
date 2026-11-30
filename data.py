"""Train-only joint BPE, auditable splits, deterministic shuffled batches."""
import csv
import hashlib
import json
import unicodedata
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
from model import PAD, BOS, EOS

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def prepare(folder, max_pairs=6000, max_length=64, vocab_size=1500, seed=2026, tsv=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if tsv:
        with open(tsv, encoding='utf-8', newline='') as stream:
            raw = [(r[0], r[1]) for r in csv.reader(stream, delimiter='\t') if len(r) >= 2]
        origin = {'file': str(tsv), 'sha256': hashlib.sha256(Path(tsv).read_bytes()).hexdigest()}
    else:
        from datasets import load_dataset
        ds = load_dataset('Helsinki-NLP/opus_books', 'en-it', split='train')
        raw = [(r['translation']['en'], r['translation']['it']) for r in ds]
        origin = {'dataset': 'Helsinki-NLP/opus_books', 'config': 'en-it', 'fingerprint': ds._fingerprint}
    # Keep one translation per normalized source; no source duplicates cross splits.
    seen, pairs = set(), []
    for s, t in raw:
        s, t = unicodedata.normalize('NFKC', s).strip(), unicodedata.normalize('NFKC', t).strip()
        key = ' '.join(s.casefold().split())
        if key and t and key not in seen:
            pairs.append([s, t])
            seen.add(key)
    rng = np.random.default_rng(seed)
    pairs = [pairs[i] for i in rng.permutation(len(pairs))[:max_pairs]]
    if len(pairs) < 30:
        raise ValueError('Need at least 30 unique nonempty source sentences')
    n = len(pairs)
    splits = dict(zip(('train', 'validation', 'test'), (pairs[:int(.8*n)], pairs[int(.8*n):int(.9*n)], pairs[int(.9*n):])))
    tok = Tokenizer(models.BPE(unk_token='[UNK]'))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=['[PAD]', '[UNK]', '[BOS]', '[EOS]'])
    tok.train_from_iterator((text for pair in splits['train'] for text in pair), trainer=trainer)
    tok.save(str(folder / 'tokenizer.json'))
    encoded, stats = {}, {}
    for name, split in splits.items():
        rows = []
        for s, t in split:
            src, tgt = [BOS] + tok.encode(s).ids + [EOS], tok.encode(t).ids + [EOS]
            if len(src) <= max_length and len(tgt) <= max_length:
                rows.append({'source': s, 'target': t, 'src': src, 'tgt': tgt})
        if not rows:
            raise ValueError(f'Length filter emptied {name}')
        encoded[name] = rows
        stats[name] = {'before_filter': len(split), 'after_filter': len(rows),
            'target_tokens': sum(len(r['tgt']) for r in rows), 'sha256': digest(rows)}
    manifest = {'origin': origin, 'split_seed': seed, 'max_pairs': max_pairs, 'max_length': max_length,
        'vocab_size': tok.get_vocab_size(), 'raw_pairs': len(raw), 'unique_sources': len(seen),
        'tokenizer_sha256': hashlib.sha256((folder/'tokenizer.json').read_bytes()).hexdigest(),
        'splits': stats, 'tokenizer_fit': 'training split before length filtering'}
    (folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (folder/'splits.json').write_text(json.dumps(encoded, ensure_ascii=False), encoding='utf-8')
    return encoded, manifest

def collate(rows):
    src = torch.full((len(rows), max(len(r['src']) for r in rows)), PAD, dtype=torch.long)
    dec = torch.full((len(rows), max(len(r['tgt']) for r in rows)), PAD, dtype=torch.long)
    labels = torch.full_like(dec, PAD)
    for i, r in enumerate(rows):
        s, t = r['src'], r['tgt']
        src[i, :len(s)] = torch.tensor(s)
        dec[i, :len(t)] = torch.tensor([BOS] + t[:-1])
        labels[i, :len(t)] = torch.tensor(t)
    return src, dec, labels

def batch_schedule(rows, batch_size, steps, seed):
    """Shuffle each epoch, then bucket by length within random pools."""
    rng, schedule = np.random.default_rng(seed), []
    while len(schedule) < steps:
        order = rng.permutation(len(rows)).tolist()
        epoch = []
        for offset in range(0, len(order), batch_size * 20):
            pool = sorted(order[offset:offset+batch_size*20], key=lambda i: max(len(rows[i]['src']), len(rows[i]['tgt'])))
            epoch.extend(pool[i:i+batch_size] for i in range(0, len(pool), batch_size))
        rng.shuffle(epoch)
        schedule.extend(epoch)
    return schedule[:steps]
