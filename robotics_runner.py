"""ReplicaAI Phase 27. Headless MuJoCo Fetch imitation learning, simulation only."""
import argparse
import json
import math
from pathlib import Path
import tempfile

JOB = None
TASKS=('FetchPush-v4','FetchPickAndPlace-v4')
POLICIES=('Random','Scripted','BC','DAgger')
STEPS=50
THRESHOLD=.05
EPOCHS=50
ROUNDS=2


def validate(c):
    if not isinstance(c,dict) or set(c)!={'environment','algorithm','demos','episodes','seed'}:
        raise ValueError('Invalid robotics job')
    if c['environment'] not in TASKS or c['algorithm'] not in ('BC','DAgger','Compare'):
        raise ValueError('Choose a supported Fetch task and imitation method')
    if any(type(c[k])!=int for k in ('demos','episodes','seed')) or c['demos'] not in (32,96,192) or c['episodes'] not in (16,64,128) or not 0<=c['seed']<2**31:
        raise ValueError('Check demonstrations, episodes and seed')
    return c


def splits(c):
    s=c['seed']
    return {'demo':list(range(s,s+c['demos'])),
            'aggregate':list(range(s+1000,s+1000+(0 if c['algorithm']=='BC' else c['demos']//2))),
            'test':list(range(s+3000,s+3000+c['episodes']))}


def policies(c):
    return POLICIES if c['algorithm']=='Compare' else (*POLICIES[:2],c['algorithm'])


def summarize(rows,name):
    distances=[]; returns=[]; successes=ever=0
    nontrivial=wins=0
    for row in rows:
        ds=[math.dist(frame[:3],row['goal']) for frame in row['traces'][name][1:]]
        if len(ds)!=STEPS or not all(map(math.isfinite,ds)):
            raise ValueError('Incomplete or nonfinite trajectory')
        distances.append(ds[-1])
        successes+=ds[-1]<THRESHOLD
        if math.dist(row['initial'],row['goal'])>=THRESHOLD:
            nontrivial+=1
            wins+=ds[-1]<THRESHOLD
        ever+=min(ds)<THRESHOLD
        returns.append(-sum(d>THRESHOLD for d in ds))
    n=len(rows)
    return dict(success=successes/n,ever=ever/n,distance=sum(distances)/n,meanReturn=sum(returns)/n,
                outside=nontrivial,winsOutside=wins)


def phase(pick,t):
    cuts=(10,16,21,29) if pick else (5,16,22,36)
    return sum(t>=cut for cut in cuts)


def expert(pick,t,o,start):
    import numpy as np
    g=o['observation'][:3]
    obj=o['achieved_goal']
    goal=o['desired_goal']
    k=phase(pick,t)
    if pick:
        offset=np.array([0.,0.,.005])
        if k==0:
            target=obj+[0,0,.11]
        elif k in [1,2]:
            target=obj+offset
        elif k==3:
            target=start+[0,0,.17]
        else:
            target=goal+offset
        finger=1. if k<2 else -1.
    else:
        direction=(goal-start)/max(.001,np.linalg.norm(goal-start))
        if k==0:
            target=np.array([g[0],g[1],.54])
        elif k==1:
            target=start-.085*direction+[0,0,.115]
        elif k==2:
            target=start-.085*direction
        else:
            target=goal-.048*direction
        finger=0.
    return np.array([*np.clip((target-g)*(8 if not pick and k>=3 else 12),-1,1),finger],dtype=np.float32)


def features(pick,t,o,start):
    import numpy as np
    state=o['observation']
    g=state[:3]
    target=o['desired_goal']
    delta=target-start
    direction=delta/max(.001,np.linalg.norm(delta))
    return np.concatenate([(o['achieved_goal']-g)*8,(target-g)*5,(start-g)*6,
                           direction,state[9:11]*20,[t/STEPS],
                           [float(phase(pick,t)==i) for i in range(5)]]).astype(np.float32)


def forward(weights,x):
    import numpy as np
    w1,b1,w2,b2,w3,b3=weights
    h1=np.maximum(x@w1+b1,0.)
    h2=np.maximum(h1@w2+b2,0.)
    return h1,h2,h2@w3+b3


def fit(x,y,seed):
    """Two hidden ReLU layers, MSE regression on demonstration actions, Adam."""
    import numpy as np
    rng=np.random.default_rng(seed)
    weights=[]
    for a,b in [(x.shape[1],64),(64,64),(64,4)]:
        weights.extend([rng.normal(0,math.sqrt(1/a),(a,b)).astype(np.float32),np.zeros(b,dtype=np.float32)])
    m=[np.zeros_like(w) for w in weights]
    v=[np.zeros_like(w) for w in weights]
    losses=[]
    step=0
    for epoch in range(EPOCHS):
        order=rng.permutation(len(x))
        error=0.
        for start in range(0,len(order),128):
            ids=order[start:start+128]
            z=x[ids]
            h1,h2,pred=forward(weights,z)
            diff=pred-y[ids]
            error+=float((diff**2).sum())
            d=2*diff/diff.size
            d2=(d@weights[4].T)*(h2>0)
            d1=(d2@weights[2].T)*(h1>0)
            grads=[z.T@d1,d1.sum(0),h1.T@d2,d2.sum(0),h2.T@d,d.sum(0)]
            step+=1
            lr=.002*(1-.85*epoch/EPOCHS)
            for i,g in enumerate(grads):
                m[i]=.9*m[i]+.1*g
                v[i]=.999*v[i]+.001*g*g
                weights[i]-=lr*(m[i]/(1-.9**step))/((v[i]/(1-.999**step))**.5+1e-8)
        losses.append(error/y.size)
    return weights,losses


def predict(weights,obs):
    import numpy as np
    return np.clip(forward(weights,obs)[2],-1,1).astype(np.float32)


def load_policy(path):
    """Read numeric weights for simulation without deserializing Python objects."""
    import numpy as np
    shapes=[(20,64),(64,),(64,64),(64,),(64,4),(4,)]
    with np.load(path,allow_pickle=False) as archive:
        weights=[archive[f'arr_{i}'] for i in range(len(shapes))]
    if any(w.shape!=s or w.dtype!=np.float32 or not np.isfinite(w).all() for w,s in zip(weights,shapes)):
        raise ValueError('Invalid policy weights')
    return weights


def collect(env,pick,seeds,learner=None):
    """Roll out the demonstrator or the learner, labeling visited states with the teacher."""
    import numpy as np
    inputs=[]; targets=[]
    for seed in seeds:
        o,_=env.reset(seed=seed)
        start=o['achieved_goal'].copy()
        for t in range(STEPS):
            x=features(pick,t,o,start)
            action=expert(pick,t,o,start)
            inputs.append(x)
            targets.append(action)
            o,_,term,trunc,_=env.step(action if learner is None else predict(learner,x))
            if term or trunc!=(t==STEPS-1):
                raise ValueError('Unexpected episode length')
    return np.stack(inputs),np.stack(targets)


def frame(env,o):
    # Exact object center in metres for scoring, rounded link positions for the replay.
    state=o['observation']
    data=env.unwrapped.data
    links=[data.body('robot0:'+name+'_link').xpos for name in ('wrist_flex','elbow_flex','shoulder_pan')]
    return [*o['achieved_goal'].tolist(),*[round(float(v)*1000) for vec in (state[:3],state[9:11],*links) for v in vec],
            *[round(float(v)*10000) for v in data.body('object0').xquat]]


def evaluate(env,c,pick,models,seeds):
    import numpy as np
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed+100000)
        row={'seed':seed,'traces':{}}
        for name in policies(c):
            o,_=env.reset(seed=seed)
            start=o['achieved_goal'].copy()
            goal=row.setdefault('goal',o['desired_goal'].tolist())
            if goal!=o['desired_goal'].tolist() or row.setdefault('initial',start.tolist())!=start.tolist():
                raise ValueError('Unmatched simulation reset')
            path=[frame(env,o)]
            for t in range(STEPS):
                if name=='Random':
                    a=rng.uniform(-1,1,4).astype(np.float32)
                elif name=='Scripted':
                    a=expert(pick,t,o,start)
                else:
                    a=predict(models[name],features(pick,t,o,start))
                o,reward,term,trunc,info=env.step(a)
                d=math.dist(o['achieved_goal'],goal)
                if term or trunc!=(t==STEPS-1) or bool(info['is_success'])!=(d<THRESHOLD) or reward!=-int(d>THRESHOLD):
                    raise ValueError('Simulator protocol mismatch')
                path.append(frame(env,o))
            row['traces'][name]=path
        rows.append(row)
    return rows


def run(config,dest):
    c=validate(config)
    import gymnasium as gym
    import gymnasium_robotics as robotics
    import mujoco
    import numpy as np
    from threadpoolctl import threadpool_limits
    gym.register_envs(robotics)
    seeds=splits(c)
    dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError('Choose an empty result directory')
    pick=c['environment']==TASKS[1]
    with threadpool_limits(limits=1),gym.make(c['environment']) as env:
        if env.spec.max_episode_steps!=STEPS or env.unwrapped.distance_threshold!=THRESHOLD or env.unwrapped.dt!=.04:
            raise ValueError('Unexpected Fetch environment')
        x,y=collect(env,pick,seeds['demo'])
        np.savez_compressed(dest/'demonstrations.npz',observations=x,actions=y,seeds=seeds['demo'])
        bc,loss=fit(x,y,c['seed'])
        models={'BC':bc}
        history=[loss]
        print('BC training MSE',loss[-1],flush=True)
        if c['algorithm']!='BC':
            learner=bc
            for batch in np.array_split(seeds['aggregate'],ROUNDS):
                u,v=collect(env,pick,[int(i) for i in batch],learner)
                x=np.concatenate([x,u])
                y=np.concatenate([y,v])
                learner,loss=fit(x,y,c['seed'])
                history.append(loss)
                print('DAgger training MSE',loss[-1],flush=True)
            models['DAgger']=learner
            np.savez_compressed(dest/'aggregate.npz',observations=x,actions=y,seeds=seeds['demo']+seeds['aggregate'])
        for name,weights in models.items():
            np.savez_compressed(dest/(name+'.npz'),*weights)
        models={name:load_policy(dest/(name+'.npz')) for name in models}
        rows=evaluate(env,c,pick,models,seeds['test'])
    metrics={name:summarize(rows,name) for name in policies(c)}
    runtime={v.__name__:v.__version__ for v in (gym,robotics,mujoco,np)}
    report=dict(schema=27,config=c,runtime=runtime,seeds=seeds,history=history,rows=rows,metrics=metrics)
    (dest/'robotics-result.json').write_text(json.dumps(report,allow_nan=False,separators=(',',':')),encoding='utf8')
    print(c['environment'],metrics,flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('job',nargs='?',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    c=json.loads(a.job.read_text(encoding='utf8')) if a.job else JOB
    run(validate(c),a.output or Path(tempfile.mkdtemp(prefix='replica27-',dir='.')))
