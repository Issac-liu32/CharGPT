import time
import torch
from utils import CfgNode as CN
from torch.utils.data.dataloader import DataLoader
from collections import defaultdict

class Trainer:
    @staticmethod
    def get_config():
        C=CN()

        C.device='auto'
        C.num_workers=2
        C.max_iter=5000
        C.batch_size=64
        C.learning_rate=3e-4
        C.betas=(0.9,0.95)
        C.weight_decay=0.1
        C.grad_norm_clip=1.0
        return C

    def __init__(self,config,model,train_dataset):
        self.config=config
        self.model=model
        self.train_dataset=train_dataset
        self.optimizer=None
        self.callbacks=defaultdict(list)

        if config.device=='auto':
            self.device='cuda' if torch.cuda.is_available() else'cpu'
        elif config.device=='cuda' and torch.cuda.is_available():
                self.device=config.device
        else:
            self.device='cpu'

        self.model=self.model.to(self.device)
        print('running on device: {}'.format(self.device))

        self.iter_num=0
        self.iter_time=0.0
        self.iter_dt=0.0

    def add_callback(self,onevent,callback):
        self.callbacks[onevent].append(callback)

    def set_callback(self,onevent,callback):
        self.callbacks[onevent]=[callback]

    def trigger_callbacks(self,onevent):
        for callback in self.callbacks.get(onevent,[]):
            #这里传入的self是Trainer的实例化对象，因为有些函数他是需要传入实例对象的，例如我这里实现的batch_end_callback就要传入trainer
            callback(self)

    def run(self):
        model,config=self.model,self.config
        self.optimizer=model.configure_optimizer(config)
        #sampler这个参数是控制DataLoader在Dataset当中的采样规则的
        train_dataloader=DataLoader(self.train_dataset,batch_size=config.batch_size,shuffle=False,
                                    sampler=torch.utils.data.RandomSampler(self.train_dataset,replacement=True,num_samples=int(1e10)),
                                    num_workers=config.num_workers)
        model.train()
        self.iter_num=0
        self.iter_time=time.time()
        data_iter=iter(train_dataloader)
        while True:
            try:
                batch=next(data_iter)
            #StopIteration出现在当前 DataLoader 迭代器耗尽时出现，但是我在构建DataLoader的时候对Sampler设置的
            #参数1e10就是防止取完耗尽的，不过这里再次进行防御
            except StopIteration:
                data_iter=iter(train_dataloader)
                batch=next(data_iter)
            batch=[t.to(self.device) for t in batch]
            x,y=batch

            #把loss保存成为实例化属性，在回调函数和其他地方也要使用
            logits,self.loss=model(x,y)

            model.zero_grad(set_to_none=True)
            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),config.grad_norm_clip)
            self.optimizer.step()

            self.iter_num+=1
            time_now=time.time()
            self.iter_dt=time_now-self.iter_time
            self.iter_time=time_now

            self.trigger_callbacks('batch_end_callback')

            if config.max_iter is not None and self.iter_num >= config.max_iter:
                break


