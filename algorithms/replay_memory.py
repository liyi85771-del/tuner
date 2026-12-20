import pickle

import numpy as np


class ReplayMemory(object):

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.data = []
        self.pointer = 0

    def __len__(self):
        return len(self.data)

    def add(self, data):
        if len(self.data) == self.capacity:
            self.data[int(self.pointer)] = data
            self.pointer = (self.pointer + 1) % self.capacity
        else:
            self.data.append(data)

    def sample(self, batch_size):
        batch = []
        idx = np.random.randint(0, len(self.data), size=batch_size)
        for i in idx:
            batch.append(self.data[i])
        return batch, idx

    def size(self):
        return len(self.data)

    def save(self, path):
        f = open(path, "wb")
        pickle.dump(self.data, f)
        f.close()

    def load(self, path):
        with open(path, "rb") as f:
            _memory = pickle.load(f)
        self.data = _memory[-self.capacity:]
        self.pointer = 0

    def sample_batch(self, batch_size):
        batch, _ = self.sample(batch_size)
        states = list(map(lambda x: x[0], batch))
        next_states = list(map(lambda x: x[3], batch))
        actions = list(map(lambda x: x[1], batch))
        rewards = list(map(lambda x: x[2], batch))
        terminates = list(map(lambda x: x[4], batch))

        return states, actions, rewards, next_states, terminates

    def add_batch(self, states, actions, rewards, next_states, terminates):
        for i in range(len(states)):
            self.add((states[i], actions[i], rewards[i], next_states[i], terminates[i]))

    def normalize(self, mean, var):
        std = np.sqrt(var + 0.00000001)
        for i, (state, action, reward, next_state, done) in enumerate(self.data):
            self.data[i] = ((state - mean) / std, action, reward,
                            (next_state - mean) / std, done)
