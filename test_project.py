import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import Config, LayerNorm, PositionalEncoding, MultiHeadAttention, Transformer, AttentiveLSTM, PAD
from data import collate, batch_schedule, prepare
from compare import evaluate, match_lstm, n_parameters, train_one

class CorrectnessTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)
        self.config = Config(24, dim=16, layers=1, heads=4, ff=32, dropout=0., max_length=16, lstm_hidden=16)
        self.src = torch.tensor([[2,4,5,3,0], [2,7,3,0,0]])
        self.dec = torch.tensor([[2,8,9,3], [2,6,3,0]])

    def test_layer_norm_matches_reference_and_backward(self):
        custom = LayerNorm(16)
        x = torch.randn(2,5,16,requires_grad=True)
        expected = F.layer_norm(x, (16,), eps=1e-6)
        torch.testing.assert_close(custom(x), expected)
        custom(x).square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_positions_against_numpy_formula(self):
        p = PositionalEncoding(7,10).table[0].numpy()
        expected = np.array([[np.sin(pos/10000**(2*(i//2)/7)) if i%2==0 else np.cos(pos/10000**(2*(i//2)/7)) for i in range(7)] for pos in range(10)])
        np.testing.assert_allclose(p, expected, atol=1e-6)

    def test_attention_against_reference_and_mask(self):
        a = MultiHeadAttention(16,4,0.)
        x = torch.randn(2,5,16)
        mask = torch.ones(2,1,5,5,dtype=torch.bool).tril()
        out = a(x,x,x,mask)
        q,k,v = [layer(x).reshape(2,5,4,4).transpose(1,2) for layer in (a.q,a.k,a.v)]
        reference = F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(2,5,16)
        torch.testing.assert_close(out, a.output(reference))

    def test_future_tokens_cannot_change_past_predictions(self):
        for cls in (Transformer, AttentiveLSTM):
            model = cls(self.config).eval()
            changed = self.dec.clone()
            changed[:,2:] = 15
            torch.testing.assert_close(model(self.src,self.dec)[:,:2],model(self.src,changed)[:,:2])

    def test_padding_does_not_change_real_predictions(self):
        for cls in (Transformer, AttentiveLSTM):
            model = cls(self.config).eval()
            a = model(self.src, self.dec)
            b = model(F.pad(self.src,(0,3)), F.pad(self.dec,(0,2)))[:,:self.dec.size(1)]
            torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)

    def test_post_norm_residual_order(self):
        model = Transformer(self.config)
        layer = model.encoder[0]
        for p in layer.attention.parameters():
            p.data.zero_()
        for p in layer.ff.parameters():
            p.data.zero_()
        x = torch.randn(2,5,16)*4+2
        torch.testing.assert_close(layer(x, torch.ones(2,1,1,5,dtype=torch.bool)),layer.norm2(layer.norm1(x)))

    def test_dynamic_batching_and_budget_schedule(self):
        rows = [{'src':[2,4,3], 'tgt':[7,3]}, {'src':[2,5,6,3], 'tgt':[9,8,3]}]
        s,d,t = collate(rows)
        self.assertEqual(d.tolist(),[[2,7,0],[2,9,8]])
        self.assertEqual(t.ne(PAD).sum().item(),5)
        self.assertEqual(batch_schedule(rows,1,10,4),batch_schedule(rows,1,10,4))

    def test_parameter_matching(self):
        c = match_lstm(self.config)
        a,b = n_parameters(Transformer(c)),n_parameters(AttentiveLSTM(c))
        self.assertLess(abs(a-b)/a,.1)

    def test_perplexity_ignores_padding_and_is_token_weighted(self):
        class Uniform(torch.nn.Module):
            def forward(self,s,d):
                return torch.zeros(*d.shape,24)
        rows=[{'src':[2,4,3],'tgt':[5,3]},{'src':[2,7,3],'tgt':[6,7,8,3]}]
        result=evaluate(Uniform(),rows,2,'cpu')
        self.assertAlmostEqual(result['perplexity'],24,places=4)
        self.assertEqual(result['tokens'],6)

    def test_checkpoint_reload(self):
        model=Transformer(self.config).eval()
        with tempfile.TemporaryDirectory() as folder:
            file=Path(folder)/'checkpoint.pt'
            torch.save(model.state_dict(),file)
            other=Transformer(self.config).eval()
            other.load_state_dict(torch.load(file,weights_only=True))
            torch.testing.assert_close(model(self.src,self.dec),other(self.src,self.dec))

    def test_split_deduplication_and_no_source_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            pairs=[f'source {i}\ttarget {i}' for i in range(60)]
            pairs.append('SOURCE  0\tanother translation')
            (folder/'pairs.tsv').write_text('\n'.join(pairs),encoding='utf-8')
            rows,manifest=prepare(folder/'data',60,64,300,2026,folder/'pairs.tsv')
            sets=[{' '.join(r['source'].casefold().split()) for r in rows[k]} for k in rows]
            self.assertEqual(manifest['unique_sources'],60)
            self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
            self.assertEqual(sum(map(len,sets)),60)

    def test_resumed_training_matches_uninterrupted(self):
        rows=[{'src':[2,4,3],'tgt':[5,3]},{'src':[2,7,3],'tgt':[6,3]}]
        data={k:rows for k in ('train','validation','test')}
        schedule=[[0,1]]*4
        args=SimpleNamespace(data_hash='test',warmup=2,transformer_lr=.002,lstm_lr=.001,
            smoothing=.1,clip=1.,resume=False,eval_every=2,batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)
            full,partial=base/'full',base/'partial'
            full.mkdir();partial.mkdir()
            train_one('transformer',5,self.config,data,schedule,args,torch.device('cpu'),full)
            save=torch.save
            def interrupt_after_save(value,path):
                save(value,path)
                raise InterruptedError('Simulated interruption')
            with patch('compare.torch.save',side_effect=interrupt_after_save):
                with self.assertRaises(InterruptedError):
                    train_one('transformer',5,self.config,data,schedule,args,torch.device('cpu'),partial)
            args.resume=True
            train_one('transformer',5,self.config,data,schedule,args,torch.device('cpu'),partial)
            a=torch.load(full/'transformer_seed5.pt',weights_only=False)
            b=torch.load(partial/'transformer_seed5.pt',weights_only=False)
            for key in a['model']:
                torch.testing.assert_close(a['model'][key],b['model'][key],atol=0,rtol=0)
            self.assertEqual(a['history'],b['history'])

    def test_both_models_can_overfit_tiny_copy_task(self):
        src=torch.tensor([[2,4,5,3],[2,6,7,3],[2,8,9,3],[2,10,11,3]])
        dec=torch.tensor([[2,4,5],[2,6,7],[2,8,9],[2,10,11]])
        labels=torch.tensor([[4,5,3],[6,7,3],[8,9,3],[10,11,3]])
        for cls in (Transformer,AttentiveLSTM):
            torch.manual_seed(5)
            model=cls(self.config)
            optimizer=torch.optim.Adam(model.parameters(),lr=.02)
            for _ in range(180):
                loss=F.cross_entropy(model(src,dec).transpose(1,2),labels)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
            self.assertLess(loss.item(),.12,cls.__name__)

if __name__=='__main__':
    unittest.main(verbosity=2)
