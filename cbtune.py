"""CBTune training loop and command-line interface."""
import argparse
import copy
import importlib
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from algorithms.replay_memory import ReplayMemory
from CoDA.coda_core import enlarge_dataset_generic
from CoDA.coda_mask import SimpleStackedAttn
from utils.misc import batch_block_diag, batch_block_diag_many


def bucket_action(action, k=8):
    """Quantize actions into k equal-width bins. Internal boundaries fall in the upper bin."""
    if not isinstance(k, int) or k < 2:
        raise ValueError("k must be an integer >= 2")
    a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
    if not np.isfinite(a).all():
        raise ValueError("non-finite action")
    index = np.minimum(k - 1, np.floor((a + 1) * k / 2)).astype(int)
    return (-1 + 2 * index / (k - 1)).astype(np.float32)


def threshold(episode, initial=.03, minimum=.02, decay=.98):
    if episode < 1 or not 0 < decay < 1 or not 0 <= minimum <= initial:
        raise ValueError("invalid threshold schedule")
    return max(minimum, initial * decay ** (episode - 1))


def reward_value(current, default, alpha=1.):
    """Weight relative throughput gains and latency reductions by alpha and 1 - alpha."""
    if not 0 <= alpha <= 1 or default[0] <= 0:
        raise ValueError("invalid alpha or default throughput")
    r = alpha * (current[0] - default[0]) / default[0]
    if alpha < 1:
        if default[1] <= 0:
            raise ValueError("default latency must be positive")
        r += (1-alpha) * (default[1] - current[1]) / default[1]
    return float(r)


def mlp(dims, final=None):
    layers = []
    for i, (a,b) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(a,b))
        if i < len(dims)-2:
            layers.append(nn.ReLU())
    if final is not None:
        layers.append(final)
    return nn.Sequential(*layers)


class Agent:
    def __init__(self, n, m, capacity=100000, batch_size=12, gamma=.9, tau=.002):
        self.actor = mlp([n,128,128,128,64,m], nn.Tanh())
        self.critic = mlp([n+m,128,256,256,64,1])
        self.target_actor = copy.deepcopy(self.actor).eval()
        self.target_critic = copy.deepcopy(self.critic).eval()
        for model in (self.target_actor,self.target_critic):
            for p in model.parameters(): p.requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(),lr=.001)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(),lr=.001)
        self.real, self.generated = ReplayMemory(capacity), ReplayMemory(capacity)
        self.batch_size,self.gamma,self.tau = batch_size,gamma,tau

    def sample(self):
        # Eq. (20): select a buffer per draw, then sample with replacement.
        nr,ng = len(self.real),len(self.generated)
        if nr+ng == 0: raise ValueError("empty replay buffers")
        samples = []
        for _ in range(self.batch_size):
            memory = self.real if np.random.random() < nr/(nr+ng) else self.generated
            samples.append(memory.data[np.random.randint(len(memory))])
        return [torch.as_tensor(np.asarray(x),dtype=torch.float32) for x in zip(*samples)]

    def update(self):
        s,a,r,ns,d = self.sample()
        r,d = r.reshape(-1,1),d.reshape(-1,1)
        with torch.no_grad():
            # Continuous target action, no bucketing (Eq. 17).
            y = r + self.gamma*(1-d)*self.target_critic(torch.cat([ns,self.target_actor(ns)],1))
        loss = nn.functional.mse_loss(self.critic(torch.cat([s,a],1)),y)
        self.critic_opt.zero_grad(); loss.backward(); self.critic_opt.step()
        for p in self.critic.parameters(): p.requires_grad_(False)
        policy = -self.critic(torch.cat([s,self.actor(s)],1)).mean()
        self.actor_opt.zero_grad(); policy.backward(); self.actor_opt.step()
        for p in self.critic.parameters(): p.requires_grad_(True)
        with torch.no_grad():
            for target,source in ((self.target_actor,self.actor),(self.target_critic,self.critic)):
                for tp,sp in zip(target.parameters(),source.parameters()):
                    tp.lerp_(sp,self.tau)
        return float(loss.detach()),float(policy.detach())

    def action(self,state,sigma):
        with torch.no_grad(): a=self.actor(torch.as_tensor(state,dtype=torch.float32)).numpy()
        return bucket_action(np.clip(a+np.random.normal(0,sigma,a.shape),-1,1))


def validate_groups(groups, size):
    if groups is None: return [[i] for i in range(size)]
    flat = [i for g in groups for i in g]
    if any(not g for g in groups) or sorted(flat)!=list(range(size)):
        raise ValueError("component groups must partition all dimensions exactly once")
    return groups


class HQCoDA:
    def __init__(self,n,m,real,state_groups=None,action_groups=None):
        self.sg,self.ag = validate_groups(state_groups,n),validate_groups(action_groups,m)
        self.n,self.m,self.real = n,m,real
        self.model = SimpleStackedAttn(n+m,n,num_attn_blocks=2,num_hidden_layers=3,num_hidden_units=256)
        self.reward = mlp([2*n+m,128,1])
        self.mo = torch.optim.Adam(self.model.parameters(),lr=3e-4)
        self.ro = torch.optim.Adam(self.reward.parameters(),lr=.001)

    @staticmethod
    def pack(x,groups):
        return batch_block_diag_many(*[x[:,g][:,None] for g in groups])

    @staticmethod
    def unpack(x,groups):
        result=np.empty((len(x),sum(map(len,groups))),dtype=x.dtype)
        for i,g in enumerate(groups): result[:,g]=x[:,i,g]
        return result

    def train(self, steps=1):
        if not len(self.real): return
        self.model.train(); self.reward.train()
        for _ in range(steps):
            s,a,r,ns,_=map(np.asarray,self.real.sample_batch(12))
            packed=batch_block_diag(self.pack(s,self.sg),self.pack(a,self.ag))
            pred=self.model(torch.as_tensor(packed,dtype=torch.float32))[:,:len(self.sg)]
            # Only observed state entries count in Eq. (14), not padded zeros.
            flat=torch.empty((len(s),self.n))
            for i,g in enumerate(self.sg): flat[:,g]=pred[:,i,g]
            loss=nn.functional.mse_loss(flat,torch.as_tensor(ns,dtype=torch.float32))
            self.mo.zero_grad();loss.backward();self.mo.step()
            inputs=torch.as_tensor(np.concatenate([s,a,ns],1),dtype=torch.float32)
            loss=nn.functional.mse_loss(self.reward(inputs),torch.as_tensor(r,dtype=torch.float32).reshape(-1,1))
            self.ro.zero_grad();loss.backward();self.ro.step()

    def get_mask(self,s,a,THRESH):
        self.model.eval()
        with torch.no_grad():
            _,scores=self.model.forward_with_mask(torch.as_tensor(batch_block_diag(s,a),dtype=torch.float32))
        scores=scores.numpy()
        scores[:,:,len(self.sg):]=0
        # Threshold directed dependencies FIRST; weak connectivity is used by CoDA.
        mask=scores>THRESH
        return np.logical_or(mask,mask.transpose(0,2,1)).astype(np.float32)

    def generate(self,episode,num_pairs=16):
        if not 1 <= episode <= 20: return []
        sources=[t for t in self.real.data if float(np.asarray(t[2]).item())>0 and not t[4]]
        # Terminal transitions cannot safely yield nonterminal counterfactuals.
        if len(sources)<2: return []
        s,a,_,ns,_=map(np.asarray,zip(*sources))
        s,a,ns=enlarge_dataset_generic(self.pack(s,self.sg),self.pack(a,self.ag),self.pack(ns,self.sg),
            num_pairs,4,self,pool=False,threshold=threshold(episode))
        if len(s)==0: return []
        s,a,ns=self.unpack(s,self.sg),self.unpack(a,self.ag),self.unpack(ns,self.sg)
        self.reward.eval()
        with torch.no_grad():
            r=self.reward(torch.as_tensor(np.concatenate([s,a,ns],1),dtype=torch.float32)).numpy().ravel()
        return [(x,y,float(z),v,False) for x,y,z,v in zip(s,a,r,ns) if np.isfinite(z)]


def train(env,episodes=100,seed=0,output="cbtune_run",aux_steps=1,num_pairs=16,state_groups=None,action_groups=None):
    """env must expose normalized [-1,1] actions and finite state vectors."""
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if not (np.all(env.action_space.low==-1) and np.all(env.action_space.high==1)):
        raise ValueError("CBTune requires env action range [-1,1]")
    n,m=env.observation_space.shape[0],env.action_space.shape[0]
    agent=Agent(n,m); augmenter=HQCoDA(n,m,agent.real,state_groups,action_groups)
    path=Path(output);path.mkdir(parents=True,exist_ok=True)
    sigma=.3
    try:
        with (path/"history.jsonl").open("w",encoding="utf-8") as log:
            for episode in range(1,episodes+1):
                state=np.asarray(env.reset(),dtype=np.float32)
                for step in range(12):
                    action=agent.action(state,sigma)
                    result=env.step(action)
                    if len(result)==5: ns,r,done,_,metrics=result
                    else: ns,r,done,metrics=result
                    ns=np.asarray(ns,dtype=np.float32)
                    if ns.shape!=(n,) or not np.isfinite(ns).all() or not np.isfinite(r):
                        raise ValueError("environment returned invalid transition")
                    agent.real.add((state.copy(),action.copy(),float(r),ns.copy(),bool(done)))
                    augmenter.train(aux_steps)
                    if episode<=20:
                        for t in augmenter.generate(episode,num_pairs): agent.generated.add(t)
                    losses=[]
                    if len(agent.real)>=12:
                        losses=[agent.update() for _ in range(2)]
                    log.write(json.dumps(dict(episode=episode,step=step+1,reward=float(r),done=bool(done),
                        real=len(agent.real),generated=len(agent.generated),losses=losses))+"\n")
                    log.flush();state=ns;sigma*=.99
                    if done: break
                torch.save(dict(actor=agent.actor.state_dict(),critic=agent.critic.state_dict(),
                    target_actor=agent.target_actor.state_dict(),target_critic=agent.target_critic.state_dict(),
                    mask=augmenter.model.state_dict(),reward=augmenter.reward.state_dict(),
                    n_states=n,n_actions=m,episode=episode),path/"models.pt")
        agent.real.save(path/"real.pkl");agent.generated.save(path/"generated.pkl")
    finally:
        env.close()
    return agent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory",required=True,help="module:function returning configured env; e.g. my_env:make_env")
    parser.add_argument("--episodes",type=int,default=100)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--output",default="cbtune_run")
    parser.add_argument("--groups",help="JSON with state_groups and action_groups")
    parser.add_argument("--aux-steps",type=int,default=1)
    parser.add_argument("--pairs",type=int,default=16)
    args=parser.parse_args()
    if args.episodes<1 or args.aux_steps<1 or args.pairs<1: parser.error("counts must be positive")
    groups=json.loads(Path(args.groups).read_text()) if args.groups else {}
    module,name=args.factory.split(":")
    env=getattr(importlib.import_module(module),name)()
    train(env,args.episodes,args.seed,args.output,args.aux_steps,args.pairs,**groups)

if __name__=="__main__": main()
