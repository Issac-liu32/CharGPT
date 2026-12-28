import os
import torch

from chargpt import CharDataset, get_default_config
from model import GPT


def main():

    config=get_default_config()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('device is :{}'.format(device))

    with open('./data/input.txt','r') as f:
        data=f.read()
    train_dataset=CharDataset(config.data,data)

    config.model.block_size=train_dataset.get_block_size()
    config.model.vocab_size=train_dataset.get_vocab_size()

    model=GPT(config.model)
    model.to(device)

    path=os.path.join(config.system.work_dir,'newest_model.pt')
    if not os.path.exists(path):
        raise FileNotFoundError(f'模型文件不存在：{path}')

    state_dict=torch.load(path,'cpu')
    model.load_state_dict(state_dict)

    #开始与用户进行交互
    prompt=input('请输入prompt：')
    max_new_token=int(input('最大生成token数：'))

    x=torch.tensor([train_dataset.stoi[c] for c in prompt],
                   dtype=torch.long).unsqueeze(0).to(device)
    with torch.no_grad():
        y=model.generate(x,max_new_token,do_sample=True,top_k=5)
    completion=''.join([ train_dataset.itos[int(i)] for i in y[0].tolist()])


    print('\n========== 模型生成结果 ==========\n')
    print(completion)
    print('\n==================================')


if __name__ == '__main__':
    main()
