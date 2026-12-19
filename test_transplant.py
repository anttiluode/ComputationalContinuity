import unittest
import torch
from transplant import Lab, parse, donor_pairs, add_last, match_norm, residual_change, split_key, stage_summary

class TransplantTests(unittest.TestCase):
    def test_pairs(self):
        target=[10,10,20,30,40,40,40]
        ds,other=donor_pairs(target,7)
        self.assertEqual((ds,other),donor_pairs(target,7))
        for i,(j,k) in enumerate(zip(ds,other)):
            self.assertEqual(len({target[i],target[j],target[k]}),3)

    def test_two_class_pairs(self):
        target=[10,10,20,20]
        ds,other=donor_pairs(target,7)
        for i,(j,k) in enumerate(zip(ds,other)):
            self.assertNotEqual(target[i],target[j])
            self.assertEqual(target[i],target[k])
            self.assertNotEqual(i,k)
        ds,other=donor_pairs([10,20],7)
        self.assertEqual(other,[0,1])
        with self.assertRaises(ValueError):
            donor_pairs([10,10],7)

    def test_norm(self):
        d=torch.randn(7,32)
        r=torch.randn(7,32)
        torch.testing.assert_close(match_norm(d,r).norm(dim=1),r.norm(dim=1))
        self.assertTrue(torch.equal(match_norm(torch.zeros_like(d),r),torch.zeros_like(d)))

    @torch.inference_mode()
    def test_trace_and_cuts(self):
        for dtype in (torch.float32,torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(2)
                e=Lab(parse(["--tiny"]))
                e.net.to(dtype)
                e.validate()
                texts=['Word: France\nblick:','Word: United States\nblick:']
                x,i,t=e.begin(texts)
                pulse=torch.randn_like(x[0,0].float())*.05
                xp=add_last(x,i,t,pulse)
                base,base_logits=e.trace(x,i,t)
                perturbed,logits=e.trace(xp,i,t)
                for k,clean in base.items():
                    block,phase=split_key(k)
                    delta=residual_change(clean,perturbed[k],i,t)
                    z=add_last(clean,i,t,delta)
                    # No changes to the earlier prompt positions are admissible.
                    m=torch.arange(z.size(1))[None,:]<t[:,None]
                    torch.testing.assert_close(perturbed[k][m],clean[m],rtol=0,atol=0)
                    # Every own-pulse reconstruction can continue the same computation.
                    recon=e.tail(z,i,t,block,phase)
                    torch.testing.assert_close(logits,recon,atol=.004 if dtype==torch.bfloat16 else 1e-6,
                                               rtol=.01 if dtype==torch.bfloat16 else 1e-5)
                for kind in ('attn','mlp','both'):
                    ab=e.cut_state(x,i,t,[19,20,21],kind,'cue')
                    torch.testing.assert_close(ab[m],base['B21'][m],rtol=0,atol=0)
                allcut=e.cut_state(x,i,t,[19,20,21],'both','all')
                self.assertTrue(torch.equal(allcut,x))
                # Hooks are removed after the intervention.
                _,after=e.trace(x,i,t)
                self.assertTrue(torch.equal(after,base_logits))

    @torch.inference_mode()
    def test_scores(self):
        lab=Lab(parse(["--tiny"]))
        logits=torch.tensor([[0.,2.,3.,1.],[2.,4.,0.,1.]])
        a,b=lab.score(logits,torch.tensor([1,1]),torch.tensor([2,0]))
        self.assertEqual((a['rec_rank'],a['don_rank'],a['top_id']),(2,1,2))
        self.assertAlmostEqual(a['margin'],1.,places=5)
        self.assertAlmostEqual(b['margin'],-2.,places=5)

if __name__=="__main__": unittest.main()
