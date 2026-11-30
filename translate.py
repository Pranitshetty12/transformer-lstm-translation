"""Greedy autoregressive translation using the model configuration in a checkpoint."""
import argparse
from pathlib import Path
import torch
from tokenizers import Tokenizer
from model import BOS, EOS, greedy_decode
from visualize import load_checkpoint

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--tokenizer',type=Path,default=Path('data/opus_en_it/tokenizer.json'))
    p.add_argument('--text',required=True)
    args=p.parse_args()
    model,_=load_checkpoint(args.checkpoint)
    tokenizer=Tokenizer.from_file(str(args.tokenizer))
    src=[BOS]+tokenizer.encode(args.text).ids+[EOS]
    if len(src)>model.config.max_length:
        p.error('Input is longer than the checkpoint supports')
    print(tokenizer.decode(greedy_decode(model,torch.tensor([src]),model.config.max_length)[0].tolist()))
