import os
import sys

import torch
from torch.utils.data import Dataset
from utils import set_seed,setup_logging,CfgNode as CN
from model import GPT
from trainer import *
from torch.utils.tensorboard import SummaryWriter


def get_default_config():

    #一个config统领多个config：data,system,trainer,model
    #为什么有些参数直接写在这里而不是写在对应的get_config()函数当中？方便直接修改

    C=CN()

    #system
    C.system=CN()
    C.system.seed=3407
    C.system.work_dir='./out'

    #data
    C.data=CharDataset.get_config()

    #model
    C.model=GPT.get_config()
    C.model.model_type='gpt-mini'

    #trainer
    C.trainer=Trainer.get_config()
    C.trainer.learning_rate=5e-4

    return C

def get_init_from():
    while True:
        init_from = input(
            '请输入模型的初始化形式（scratch / resume）：'
        ).strip().lower()

        if init_from in ('scratch', 'resume'):
            return init_from

        print('输入无效，请重新输入！')

class CharDataset(Dataset):
    @staticmethod
    def get_config( ):
        C=CN()
        C.block_size=128
        return C

    def __init__(self,config,data):
        #构建两个词表
        #构建属性：self.data,self.data_size,self.vocab_size

        chars = sorted(list(set(data)))

        #stoi在训练的时候用，itos在生成的时候用
        '''在本项目当中，一个字母就是一个Token。但在很多现代GPT模型当中，一个单词、一个字母都可能成为一个Token，
         以什么作为一个Token取决于项目本身所使用的Tokenizer'''
        self.stoi={ ch:i for i,ch in enumerate(chars)}
        self.itos={ i:ch for i,ch in enumerate(chars)}

        self.data=data
        self.config=config
        self.data_size=len(data)
        self.vocab_size=len(chars)

    def get_vocab_size(self):
        return self.vocab_size

    def get_block_size(self):
        return self.config.block_size

    def __len__(self):
        return self.data_size-self.config.block_size

    #为Dataloader准备的函数，让Dataloader调用这个函数来进行提取batch
    #Dataloader传入index，然后就可以从原文当中提取一段话所对应的Token_ID序列并且返回
    def __getitem__(self, idx):
        #提取原文--转化为对应的Token_ID序列--将普通类型的list转化为Tensor并设置dtype得到xy

        #提取原文
        chunk=self.data[idx:idx+self.config.block_size+1]
        #转化为对应的Token_ID
        Token_id=[ self.stoi[s] for s in chunk]
        #转化为xy
        x=torch.tensor(Token_id[:-1],dtype=torch.long)
        y=torch.tensor(Token_id[1:],dtype=torch.long)
        return x,y


if __name__=='__main__':

    #传入模型初始化方式进行模型的初始化
    init_from=get_init_from()

    #设置全局config并且从command-line当中提取传入的配置参数
    config=get_default_config()
    config.merge_from_args(sys.argv[1:])
    print(config)

    set_seed(config.system.seed)
    setup_logging(config)

    log_dir=os.path.join(config.system.work_dir,'logs')
    writer=SummaryWriter(log_dir)

    #构建train_dataset
    text=open('./data/input.txt','r').read()
    train_dataset=CharDataset(config.data,text)

    #构建model，把train_dataset的属性数值传给model的时候调用函数，形成一个封装更好
    config.model.vocab_size=train_dataset.get_vocab_size()
    config.model.block_size=train_dataset.get_block_size()

    dir_path = os.path.join(config.system.work_dir, 'newest_model.pt')
    model=GPT(config.model)
    if init_from =='scratch':
        print('初始化一个新的模型')
    elif init_from=='resume':
        print('加载已有模型')

        if not os.path.exists(dir_path):
            raise FileNotFoundError(f'模型文件不存在：{dir_path}')

        model.load_state_dict(torch.load(dir_path, map_location='cpu'))

    trainer=Trainer(config.trainer,model,train_dataset)

    def batch_end_callback(trainer):
        if trainer.iter_num % 10 == 0:
            writer.add_scalar('Train_Loss',trainer.loss.item(),trainer.iter_num)
            print(f"iter_dt {trainer.iter_dt * 1000:.2f}ms; iter {trainer.iter_num}: train loss {trainer.loss.item():.5f}")
        if trainer.iter_num%1000==0:
            trainer.model.eval()
            with torch.no_grad():
                context = "O God, O God!"
                #把输入文本context转化成为Token_ID序列，并且为（B，T）的shape
                x=torch.tensor([train_dataset.stoi[s] for s in context],dtype=torch.long).unsqueeze(0).to(trainer.device)
                y=trainer.model.generate(x,max_new_tokens=500,temperature=1.0,do_sample=True,top_k=10)[0]
                completion=''.join([train_dataset.itos[int(i)] for i in y])
                print(completion)
            trainer.model.train()
        if trainer.iter_num==trainer.config.max_iter:
            print('saving model')
            torch.save(trainer.model.state_dict(),dir_path)


    trainer.set_callback('batch_end_callback',batch_end_callback)

    try:
        trainer.run()
    finally:
        writer.close()
