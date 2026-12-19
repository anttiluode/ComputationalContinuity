import unittest
from experiment import *

class Tests(unittest.TestCase):
    def test_logits(self):
        ref=torch.full((1,4096),8.)
        got=ref.clone()
        got[0,0]+=.0625
        self.assertEqual(check_logits(got,ref,torch.bfloat16)[0],.0625)
        for actual,dtype in [(got,torch.float32),(ref+.0625,torch.bfloat16),
                             (ref*float('nan'),torch.bfloat16),(ref+1,torch.bfloat16)]:
            with self.assertRaises(ValueError):
                check_logits(actual,ref,dtype)
        with self.assertRaises(ValueError):
            check_logits(got-8,ref-8,torch.bfloat16)

    @torch.inference_mode()
    def test_bf16_native(self):
        e=Engine(parse(['--tiny']))
        e.net.bfloat16()
        text=['The sky is clear']
        ids,i,t=e.ids(text)
        x,_,_=e.begin(text)
        check_logits(e.finish(e.span(x,'intact'),i,t),
                     e.net(ids,use_cache=False,logits_to_keep=1).logits[:,0],e.net.dtype)

    def test_splits(self):
        for op,pairs,fit,test,demos in episodes(0):
            self.assertFalse({pairs[j][2] for j in fit}&{pairs[j][2] for j in test})
            self.assertTrue(len(test)>0)
    def test_maps(self):
        torch.manual_seed(3)
        x=torch.randn(60,12)
        y=x+torch.randn_like(x)
        w=maps(x,y,x,y,4)
        for k in ['random1','random2','random3']:
            torch.testing.assert_close((replace(x,w[k])-x).norm(dim=1),(replace(x,w['ridge'])-x).norm(dim=1))
        m=w['skew'][0]@w['skew'][1]
        torch.testing.assert_close(m,-m.T)
        torch.testing.assert_close(replace(x,w['rotation']).norm(dim=1),x.norm(dim=1))
        self.assertEqual(w['ridge'][0].shape,w['response'][0].shape)
    @torch.inference_mode()
    def test_native(self):
        e=Engine(parse(['--tiny']))
        text=['short text','a longer sentence for causal testing']
        x,i,t=e.begin(text)
        y=e.finish(e.span(x,'intact'),i,t)
        for j,s in enumerate(text):
            native=e.net(e.ids([s])[0],use_cache=False).logits[0,-1]
            torch.testing.assert_close(native,y[j],atol=2e-6,rtol=1e-5)
        self.assertTrue(torch.equal(x,e.span(x,'bypass')))
    def test_response_signal(self):
        x=torch.eye(8)[:4]
        p=torch.eye(8)[4:]
        w=maps(x,x,p,2*p,4)
        self.assertLess(float((replace(p,w['response'])-2*p).norm()),.2)
        self.assertGreater(float((replace(p,w['ridge'])-2*p).norm()),1.)

if __name__=='__main__': unittest.main()
