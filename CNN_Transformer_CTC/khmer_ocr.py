
import math, json, unicodedata
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image, ImageOps
import torch
from torch import nn
from torchvision.models import resnet18
from safetensors.torch import load_file

def normalize(text):
    return unicodedata.normalize('NFC',str(text)).replace('\u200b','')

def gray_image(im):
    im=ImageOps.exif_transpose(im)
    if im.mode in ('RGBA','LA','P') or 'transparency' in im.info:
        fg=im.convert('RGBA')
        bg=Image.new('RGBA',im.size,'white')
        bg.alpha_composite(fg)
        im=bg.convert('RGB')
    arr=np.asarray(im.convert('L')).copy()
    if not arr.size:
        raise ValueError('Empty image')
    border=np.concatenate((arr[0],arr[-1],arr[:,0],arr[:,-1]))
    if np.median(border)<100 and np.mean(arr)<125:
        arr=255-arr
    return arr

def enhance(g):
    clahe=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(g)
    return cv2.addWeighted(g,.35,clahe,.65,0)

def prep(im,height=80,max_width=3072):
    g=enhance(gray_image(im))
    h,w=g.shape
    margin=3
    scale=min((height-2*margin)/h,(max_width-2*margin)/w)
    nw=max(1,int(round(w*scale)))
    nh=max(1,int(round(h*scale)))
    nw=min(nw,max_width-2*margin)
    nh=min(nh,height-2*margin)
    core=cv2.resize(g,(nw,nh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    canvas=np.full((height,max(8,nw+2*margin)),255,dtype=np.uint8)
    y=(height-nh)//2
    x=(canvas.shape[1]-nw)//2
    canvas[y:y+nh,x:x+nw]=core
    return canvas


def khmer_base(c):
    return '\u1780'<=c<='\u17b3'

def khmer_clusters(text):
    text=normalize(text)
    parts=[]; i=0
    while i<len(text):
        start=i
        c=text[i]; i+=1
        if khmer_base(c):
            while i<len(text):
                c=text[i]
                if c=='\u17d2' and i+1<len(text) and khmer_base(text[i+1]):
                    i+=2
                elif ('\u17b6'<=c<='\u17d1') or c=='\u17d3' or c=='\u17dd':
                    i+=1
                else:
                    break
        parts.append(text[start:i])
    return parts

class HybridTokenizer:
    def __init__(self,tokens):
        self.tokens=list(tokens)
        self.mapping={t:i for i,t in enumerate(tokens)}
        assert self.tokens[0]=='<blank>' and len(self.mapping)==len(tokens)
    def encode(self,text):
        ids=[]
        for unit in khmer_clusters(text):
            if unit in self.mapping and self.mapping[unit]!=0:
                ids.append(self.mapping[unit])
            else:
                ids.extend(self.mapping[c] for c in unit)
        return ids
    def decode(self,ids):
        return normalize(''.join(self.tokens[int(i)] for i in ids if int(i)!=0))
    @classmethod
    def fit(cls,texts,min_count=30,limit=800):
        points=sorted(set(''.join(texts)))
        counts=Counter(u for text in texts for u in khmer_clusters(text) if len(u)>1)
        clusters=[u for u,n in sorted(counts.items(),key=lambda kv:(-kv[1],kv[0]))
                  if n>=min_count][:limit]
        return cls(['<blank>']+points+clusters),counts

def min_ctc_steps(ids):
    return len(ids)+sum(a==b for a,b in zip(ids,ids[1:]))


class CNNTransformerCTC(nn.Module):
    def __init__(self,cfg,num_classes):
        super().__init__()
        self.cfg=cfg
        c=resnet18(weights=None)
        c.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False)
        for layer in (c.layer2,c.layer3,c.layer4):
            b=layer[0]
            stride=(1,1) if layer is c.layer4 else (2,1)
            b.conv1.stride=stride
            b.downsample[0].stride=stride
        c.fc=nn.Identity()
        self.cnn=c
        self.shallow=nn.Sequential(nn.Conv2d(128,64,1,bias=False),nn.BatchNorm2d(64),nn.GELU())
        self.deep=nn.Sequential(nn.Conv2d(512,128,1,bias=False),nn.BatchNorm2d(128),nn.GELU())
        d=cfg['d_model']; bins=cfg['vertical_bins']
        self.proj=nn.Sequential(nn.Linear((64+128)*bins,d),nn.LayerNorm(d),nn.Dropout(cfg['dropout']))
        self.local=nn.Sequential(nn.Conv1d(d,d,3,padding=1,groups=d),nn.GELU(),nn.Conv1d(d,d,1))
        self.encoder=nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d,cfg['heads'],cfg['ff'],cfg['dropout'],
                activation='gelu',batch_first=True,norm_first=True),cfg['layers'],
            norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.head=nn.Linear(d,num_classes)
        n=(cfg['max_width']+3)//4+4
        pos=torch.arange(n,dtype=torch.float32).unsqueeze(1)
        freqs=torch.exp(torch.arange(0,d,2,dtype=torch.float32)*(-math.log(10000.0)/d))
        pe=torch.zeros(n,d); pe[:,0::2]=torch.sin(pos*freqs); pe[:,1::2]=torch.cos(pos*freqs)
        self.register_buffer('pe',pe,persistent=False)
    def forward(self,im,widths):
        c=self.cnn
        x=c.maxpool(c.relu(c.bn1(c.conv1(im))))
        early=c.layer2(c.layer1(x))
        late=c.layer4(c.layer3(early))
        bins=self.cfg['vertical_bins']
        w=early.shape[-1]
        a=nn.functional.adaptive_avg_pool2d(self.shallow(early),(bins,w))
        b=nn.functional.adaptive_avg_pool2d(self.deep(late),(bins,w))
        x=torch.cat([a,b],dim=1).permute(0,3,1,2).flatten(2)
        lengths=(widths+3)//4
        t=x.shape[1]
        assert t<=self.pe.shape[0] and int(lengths.max())<=t
        mask=torch.arange(t,device=x.device)[None,:]>=lengths.to(x.device)[:,None]
        x=self.proj(x).masked_fill(mask.unsqueeze(-1),0)
        x=x+self.local(x.transpose(1,2)).transpose(1,2)
        x=(x+self.pe[:t].to(dtype=x.dtype)).masked_fill(mask.unsqueeze(-1),0)
        x=self.encoder(x,src_key_padding_mask=mask)
        return self.head(x).float().log_softmax(-1).transpose(0,1),lengths


def greedy_ids(logp):
    seq=[]; prev=-1
    for j in np.asarray(logp).argmax(-1):
        j=int(j)
        if j!=0 and j!=prev:
            seq.append(j)
        prev=j
    return seq

def greedy(logp,tokens):
    return normalize(''.join(tokens[j] for j in greedy_ids(logp)))

NEG=-float('inf')
def logadd(a,b):
    if a==NEG: return b
    if b==NEG: return a
    if a<b: a,b=b,a
    return a+math.log1p(math.exp(b-a))

class CharLM:
    def __init__(self,counts,chars,order=5):
        self.counts=counts
        self.chars=list(chars)
        self.mapping={ch:i for i,ch in enumerate(self.chars)}
        self.order=order
        self.totals={k:sum(v.values()) for k,v in counts.items()}
    @classmethod
    def fit(cls,texts,chars,order=5):
        mapping={ch:i for i,ch in enumerate(chars)}
        counts=defaultdict(Counter)
        for text in texts:
            hist=()
            for ch in normalize(text):
                if ch not in mapping:
                    hist=(); continue
                token=mapping[ch]
                for k in range(min(order-1,len(hist))+1):
                    ctx=hist[-k:] if k else ()
                    counts[ctx][token]+=1
                hist=(hist+(token,))[-(order-1):]
        return cls(dict(counts),chars,order)
    @lru_cache(maxsize=150000)
    def score(self,context,token):
        context=context[-(self.order-1):]
        p=1/max(1,len(self.chars))
        for k in range(len(context)+1):
            sub=context[-k:] if k else ()
            c=self.counts.get(sub,{})
            total=self.totals.get(sub,0)
            p=(c.get(token,0)+12*p)/(total+12)
        return math.log(max(p,1e-12))
    def context(self,text):
        out=[]
        for ch in text[-(self.order-1):]:
            if ch not in self.mapping: out=[]
            else: out.append(self.mapping[ch])
        return tuple(out)
    def extend_score(self,context,text):
        s=0.
        for ch in text:
            j=self.mapping.get(ch)
            if j is None:
                context=()
                s-=math.log(max(1,len(self.chars)))
            else:
                s+=self.score(context,j)
                context=(context+(j,))[-(self.order-1):]
        return s
    def save(self,path):
        data=dict(order=self.order,chars=self.chars,
                  counts=[[list(ctx),dict(cnt)] for ctx,cnt in self.counts.items()])
        Path(path).write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
    @classmethod
    def load(cls,path):
        d=json.loads(Path(path).read_text(encoding='utf-8'))
        return cls({tuple(ctx):{int(k):v for k,v in cnt.items()} for ctx,cnt in d['counts']},
                   d['chars'],d['order'])

def beam_ids(logp,tokens,lm=None,width=12,topk=12,alpha=.12,bonus=.22):
    beams={(): (0.,NEG)}
    for frame in np.asarray(logp):
        k=min(topk,len(frame))
        choices=set(map(int,np.argpartition(frame,-k)[-k:]))
        new={}
        def update(prefix,blank=NEG,nonblank=NEG):
            old=new.get(prefix,(NEG,NEG))
            new[prefix]=(logadd(old[0],blank),logadd(old[1],nonblank))
        for prefix,(pb,pnb) in beams.items():
            total=logadd(pb,pnb)
            update(prefix,blank=total+float(frame[0]))
            last=prefix[-1] if prefix else -1
            context=lm.context(''.join(tokens[j] for j in prefix[-(lm.order-1):])) if lm else ()
            for j in choices|({last} if last>0 else set()):
                if j==0: continue
                v=float(frame[j])
                if j==last:
                    update(prefix,nonblank=pnb+v)
                    base=pb
                else:
                    base=total
                if base==NEG: continue
                extra=alpha*lm.extend_score(context,tokens[j])+bonus*len(tokens[j]) if lm else 0.
                update(prefix+(j,),nonblank=base+v+extra)
        beams=dict(sorted(new.items(),key=lambda kv:logadd(*kv[1]),reverse=True)[:width])
    return list(max(beams,key=lambda q:logadd(*beams[q])))

def decode_ids(lp,tokens,lm,cfg):
    if cfg['decoder']=='beam_lm' and lm is not None:
        return beam_ids(lp,tokens,lm,cfg['beam_width'],cfg['beam_topk'],cfg['lm_alpha'],cfg['lm_bonus'])
    return greedy_ids(lp)

def decode_line(lp,tokens,lm,cfg):
    return normalize(''.join(tokens[j] for j in decode_ids(lp,tokens,lm,cfg)))


def contrast_views(g,tta=False):
    if not tta: return [g]
    return [g]+[np.rint(255*(g.astype(np.float32)/255)**gamma).astype(np.uint8)
               for gamma in (.85,1.15)]

@torch.inference_mode()
def line_logits(model,g,cfg,device,tta=False):
    views=contrast_views(g,tta)
    w=g.shape[1]
    batch=np.full((len(views),1,g.shape[0],(w+3)//4*4),255,dtype=np.uint8)
    for i,v in enumerate(views): batch[i,0,:,:w]=v
    x=torch.from_numpy(batch).to(device).float()/127.5-1
    lp,lengths=model(x,torch.full((len(views),),w,dtype=torch.long))
    lp=lp[:int(lengths[0])]
    return (torch.logsumexp(lp,dim=1)-math.log(len(views))).cpu().numpy()

def acoustic_confidence(lp,ids):
    if not ids or min_ctc_steps(ids)>len(lp): return 0.
    x=torch.from_numpy(np.asarray(lp,dtype=np.float32)).unsqueeze(1)
    loss=nn.functional.ctc_loss(x,torch.tensor(ids,dtype=torch.long),
          torch.tensor([len(lp)]),torch.tensor([len(ids)]),blank=0,reduction='none')
    v=float(loss.item())
    return float(np.clip(math.exp(-max(0.,v)/len(ids)),0,1)) if math.isfinite(v) else 0.

class KhmerOCR:
    def __init__(self,folder,device=None):
        folder=Path(folder)
        self.config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
        self.tokens=json.loads((folder/'vocab.json').read_text(encoding='utf-8'))['tokens']
        self.tokenizer=HybridTokenizer(self.tokens)
        self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model=CNNTransformerCTC(self.config,len(self.tokens)).to(self.device)
        self.model.load_state_dict(load_file(str(folder/'model.safetensors')),strict=True)
        self.model.eval()
        self.lm=CharLM.load(folder/'char_lm.json') if self.config['decoder']=='beam_lm' else None
    @torch.inference_mode()
    def predict(self,image,bbox=None,return_details=False):
        if not isinstance(image,Image.Image):
            with Image.open(image) as im:
                image=im.copy()
        image=ImageOps.exif_transpose(image)
        if bbox is not None:
            x1,y1,x2,y2=map(int,bbox)
            if not (0<=x1<x2<=image.width and 0<=y1<y2<=image.height):
                raise ValueError('Invalid crop coordinates')
            image=image.crop((x1,y1,x2,y2))
        g=prep(image,self.config['height'],self.config['max_width'])
        lp=line_logits(self.model,g,self.config,self.device,self.config.get('tta',False))
        ids=decode_ids(lp,self.tokens,self.lm,self.config)
        text=self.tokenizer.decode(ids)
        if return_details:
            return dict(text=text,confidence=acoustic_confidence(lp,ids))
        return text
