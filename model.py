import math

import torch
import torch.nn as nn
from torch.nn import functional as F
from utils import CfgNode as CN

class NewGELU(nn.Module):
    #activate_func，在MLP当中取代ReLU
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

class CausalSelfAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        #每个注意力头处理维度数：n_embd/n_head
        assert config.n_embd%config.n_head==0
        self.n_head=config.n_head
        self.n_embd=config.n_embd
        #代码实现的时候QKV是合在一起的，不是理论讲解那时候那样子拆分成三个矩阵
        #并且将每个注意力头的结果拼接在一起之后得到shape为(batch,block_size,n_emdbd)，但是此时
        #只是把结果进行拼接了，所以我们使用一个Linear来对结果进行融合提取
        self.c_attn=nn.Linear(config.n_embd,3*config.n_embd)
        self.c_proj=nn.Linear(config.n_embd,config.n_embd)
        self.attn_dropout=nn.Dropout(config.attn_pdrop)
        self.resid_dropout=nn.Dropout(config.resid_pdrop)
        #构建mask矩阵并且进行注册：不被optimizer更新、保存到state_dict和跟随device
        self.register_buffer('bias',torch.tril(torch.ones(config.block_size,config.block_size))
                             .view(1,1,config.block_size,config.block_size))

    def forward(self,x):
        #传入的x是加了位置编码信息的词向量矩阵,s.shape=(batch,t,n_embd)
        B,T,C=x.size()
        q,k,v=self.c_attn(x).split(self.n_embd,dim=2)

        q=q.view(B,T,self.n_head,C//self.n_head).transpose(1,2)
        k=k.view(B,T,self.n_head,C//self.n_head).transpose(1,2)
        v=v.view(B,T,self.n_head,C//self.n_head).transpose(1,2)

        attn=(q@k.transpose(-2,-1))*(1.0/math.sqrt(k.size(-1)))
        attn=attn.masked_fill(self.bias[:,:,:T,:T]==0,float('-inf'))
        attn=F.softmax(attn,dim=-1)
        attn=self.attn_dropout(attn)
        y=attn@v
        y=y.transpose(1,2).contiguous().view(B,T,C)

        return self.resid_dropout(self.c_proj(y))

class Block(nn.Module):

    def __init__(self,config):
        super().__init__()
        self.ln_1=nn.LayerNorm(config.n_embd)
        self.ln_2=nn.LayerNorm(config.n_embd)
        self.attn=CausalSelfAttention(config)
        self.mlp=nn.ModuleDict(dict(
            c_fc=nn.Linear(config.n_embd,4*config.n_embd),
            act=NewGELU(),
            c_proj=nn.Linear(4*config.n_embd,config.n_embd),
            dropout=nn.Dropout(config.resid_pdrop)
        ))

    def mlpf(self, x):
        return self.mlp.dropout(
            self.mlp.c_proj(
                self.mlp.act(
                    self.mlp.c_fc(x)
                )
            )
        )

    def forward(self,x):
        x=x+self.attn(self.ln_1(x))
        x=x+self.mlpf(self.ln_2(x))
        return x


class GPT(nn.Module):
    @staticmethod
    def get_config( ):
        C=CN()
        #选择模型类型 or command-line传入
        C.model_type='gpt-mini'
        C.n_layer=None
        C.n_head=None
        C.n_embd=None
        #必须从外部进行填充
        C.block_size=None
        C.vocab_size=None
        #drop
        C.embd_pdrop = 0.1
        C.resid_pdrop = 0.1
        C.attn_pdrop = 0.1

        return C
    #传入的就是config.model
    def __init__(self,config):
        super().__init__()
        #进行属性设置+外部参数的传入
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.block_size=config.block_size
        given_type=config.model_type is not None
        params_given=all([config.n_layer is not None,config.n_head is not None,config.n_embd is not None])
        assert given_type^params_given
        if given_type:
            config.merge_from_dict({
                # names follow the huggingface naming conventions
                # GPT-1
                'openai-gpt':   dict(n_layer=12, n_head=12, n_embd=768),  # 117M params
                # GPT-2 configs
                'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
                'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
                'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
                'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
                # Gophers
                'gopher-44m':   dict(n_layer=8, n_head=16, n_embd=512),
                # (there are a number more...)
                # I made these tiny models up
                'gpt-mini':     dict(n_layer=6, n_head=6, n_embd=192),
                'gpt-micro':    dict(n_layer=4, n_head=4, n_embd=128),
                'gpt-nano':     dict(n_layer=3, n_head=3, n_embd=48),
            }[config.model_type])
        #搭建神经网络层
        self.transformer=nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size,config.n_embd),
            wpe=nn.Embedding(config.block_size,config.n_embd),
            drop=nn.Dropout(config.embd_pdrop),
            ln_f=nn.LayerNorm(config.n_embd),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        ))
        self.lm_head=nn.Linear(config.n_embd,config.vocab_size,bias=False)

        #用下划线开头表示这个函数是内部函数，建议只在内部进行调用，而不要在外部进行调用，这只是一个命名习惯
        #apply传入函数本体而不是函数调用;因为GPT继承了nn.Module，因此self可以直接调用父类的方法以及属性
        self.apply(self._init_weights)
        for pn,p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        n_params=sum([p.numel() for p in self.transformer.parameters()])
        print('参数总数量为：{:.2f}M'.format(n_params/1e6))

    def _init_weights(self,module:nn.Module)->None:
        #根据传入的module的不同采用不同策略的初始化
        if isinstance(module,nn.Linear):
            torch.nn.init.normal_(module.weight,mean=0.0,std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module,nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module,nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def configure_optimizer(self,train_config):
        decay=set()
        no_decay=set()
        #用黑白名单辅助参数的分拣
        #因为要用isinstance，所以使用tuple
        whitelist_weight_modules=(nn.Linear,)
        blacklist_weight_modules=(nn.LayerNorm,nn.Embedding)
        for mn,m in self.named_modules():
            for pn,p in m.named_parameters():
                #这里存入的是pn，直接观看名称易于管理，并且Tensor无法直接存入set当中
                fpn=mn+'.'+pn if mn else pn
                if pn.endswith('bias'):
                    no_decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m,whitelist_weight_modules):
                    decay.add(fpn)
                elif pn.endswith('weight') and isinstance(m,blacklist_weight_modules):
                    no_decay.add(fpn)
        #检查是否所有参数已经被分拣完成
        params_dict={pn:p for pn,p in self.named_parameters()}
        inter_params=decay&no_decay
        union_params=decay | no_decay

        assert len(inter_params)==0
        assert len(union_params)==len(params_dict.keys())

        #构建参数组+构建优化器AdamW
        optim_groups=[
            {'params':[params_dict[pn] for pn in sorted(list(decay))],'weight_decay':train_config.weight_decay},
            {'params':[params_dict[pn] for pn in sorted(list(no_decay))],'weight_decay':0.0}
        ]
        #AdamW的优势在于他会维护一阶矩二阶矩，通过参考历史梯度来：利用一阶矩更新参数；利用二阶矩来调整lr的大小
        optimizer=torch.optim.AdamW(optim_groups,lr=train_config.learning_rate,betas=train_config.betas)
        return optimizer

    def forward(self,idx,targets=None):
        #这里传入的idx就已经是batch形式的Token_id了，因此构建DataLoader不在这里进行
        device=idx.device
        b,t=idx.size()
        assert t<=self.block_size

        pos=torch.arange(0,t,dtype=torch.long,device=device,).unsqueeze(0)
        tok_embd=self.transformer.wte(idx)
        pos_embd=self.transformer.wpe(pos)

        #开始前向传播,Block的forward当中已经实现了两层正则化以及残差连接
        x=self.transformer.drop(tok_embd+pos_embd)
        for block in self.transformer.h:
            x=block(x)
        x=self.transformer.ln_f(x)
        logits=self.lm_head(x)

        loss=None
        if targets is not None:
            #注意这里要对logits和targets的shape进行变换；注意ignore_index传入的是你要忽略的index而不是T/F,用于PAD
            loss=F.cross_entropy(logits.view(-1,logits.size(-1)),targets.view(-1),ignore_index=-1)
        return logits,loss

    #上面的forward最后产出的是logits和loss，他在两个地方被调用：GPT.generate和Trainer.run当中
    #在进行推理/batch_end_callback的测试当中，调用GPT.generate来进行新Token的推理，训练时只需要有loss值就可以进行参数更新
    #这里传入的idx是Token_id，这个Token_id是接收外部字符串之后通过stoi得到的，因此有超过block_size的风险，
    #可以参考batch_end_callback函数的测试实现。而训练时的xy则是从DataLoader当中直接取出来的
    '''
    有人可能会有疑惑：既然我只需要得到最后一个Token的预测结果，那为什么我不在最开始的时候就只是把最后一个Token传进去而要把整句话传进去？
    因为每个Token在经过自注意力计算之后都会融合上下文语义信息，这是精准预测出下一个Token的必需品。
    比如输入：I like 和 you like，他们最后一个Token都是e，但是在训练的时候他们的下一个Token的target可不一样
    '''
    @torch.no_grad()
    def generate(self,idx, max_new_tokens, temperature=1.0, do_sample=False, top_k=None):
        assert temperature>0
        for _ in range(max_new_tokens):
            #提取最后的block_size个Token，并且你要记住Token的shape是(b,t)
            #注意：在对idx进行切片的时候，他是左闭右开的，你别把-1也给写上去了
            idx_cond = idx if idx.size(1)<=self.block_size else idx[:,-self.block_size:]
            #进行前向传播
            logits,_=self(idx_cond)
            #提取最新的预测结果
            logits=logits[:,-1,:]/temperature
            #取前k个结果
            if top_k is not None:
                v,_=torch.topk(logits,top_k)
                #把除了top_k个以外的注意力权重分数全部设置为负无穷，经过softmax之后就会变为0，为do_sample做准备
                logits[logits<v[:,[-1]]]=-float('inf')

            #经过softmax得到注意力得分
            probs=F.softmax(logits,dim=-1)

            #do_sample
            if do_sample:
                #multinomial返回的是随机取值取到的值的index
                idx_next=torch.multinomial(probs,num_samples=1)
            else:
                _,idx_next=torch.topk(probs,k=1,dim=-1)

            #concat
            idx=torch.cat(tensors=(idx,idx_next),dim=1)
        return idx