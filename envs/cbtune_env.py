"""CBTune environment adapter; preserves historical baseline environment behavior."""
import numpy as np
from .env import Box
from cbtune import reward_value


class CBTuneEnv:
    def __init__(self, db, benchmark, metric_names, alpha=1., penalty=-10000.):
        if not metric_names or len(set(metric_names))!=len(metric_names):
            raise ValueError("explicit unique ordered metric_names are required")
        self.db,self.bm,self.metric_names=db,benchmark,list(metric_names)
        self.alpha,self.penalty=alpha,penalty
        self.action_space=Box(-1,1,(len(db.ordered_knob_list),))
        self.observation_space=Box(-np.inf,np.inf,(len(metric_names),))
        for knob in db.knobs: knob.set_range(-1,1)
        self.default_metrics=None
        self.last_action=None
        self.last_state=np.zeros(len(metric_names),dtype=np.float32)
        self.last_error=None

    def _perf(self):
        # Fixed metric order; collect before/after the actual workload, no detached timers.
        before=self.db.get_internal_metrics()
        external=np.asarray(self.bm.run(self.db.ssh),dtype=float)
        after=self.db.get_internal_metrics()
        if before is None or after is None or external.size<2 or not np.isfinite(external).all() or external[0]<=0:
            raise ValueError("invalid metrics or zero throughput")
        values=[]
        gauges=set(getattr(self.db,"value_type_metrics",[]))
        for name in self.metric_names:
            if name not in before or name not in after: raise ValueError("missing metric: "+name)
            value=float(after[name]) if name in gauges else float(after[name])-float(before[name])
            values.append(value)
        state=np.asarray(values,dtype=np.float32)
        if not np.isfinite(state).all(): raise ValueError("non-finite state")
        return state,external

    def reset(self):
        self.db.reset()
        self.last_action=np.asarray(self.db.get_default_normalized_vector(),dtype=np.float32)
        self.last_state,metrics=self._perf()
        if self.default_metrics is None: self.default_metrics=metrics.copy()
        return self.last_state.copy()

    def step(self,action):
        action=np.asarray(action,dtype=np.float32)
        if action.shape!=self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("invalid action shape or values")
        action=np.clip(action,-1,1)
        try:
            if not self.db.set_knob_normalized_vector(action): raise RuntimeError("configuration failed")
            state,metrics=self._perf()
            reward=reward_value(metrics,self.default_metrics,self.alpha)
        except Exception as exc:
            self.last_error=str(exc)
            restored=False
            try:
                if self.last_action is not None: restored=bool(self.db.set_knob_normalized_vector(self.last_action))
            except Exception as rollback:
                self.last_error+="; rollback: "+str(rollback)
            return self.last_state.copy(),self.penalty,True,{"error":self.last_error,"restored":restored}
        self.last_action=action.copy();self.last_state=state.copy();self.last_error=None
        return state,reward,False,metrics

    def close(self): self.db.close()
