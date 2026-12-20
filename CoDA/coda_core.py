import random

import multiprocessing as mp
import numpy as np

from utils.misc import batch_block_diag
from functools import reduce
from scipy.sparse.csgraph import connected_components
from itertools import combinations, chain

def powerset(n):
  xs = list(range(n))
  return list(chain.from_iterable(combinations(xs, n) for n in range(n + 1)))

def get_cc_from_mask(mask):
  """
  Converts a mask into a list of CC indices tuples.
  E.g., if mask is [[1,0,0,0],[0,1,0,0],[0,0,1,1],[0,0,1,1]],
  this will return [array([0]), array([1]), array([2, 3])]
  
  Note that the mask should be a square, so in case we have (s, a) x (s2,),
  we should first dummy a2 columns to form a square mask. 
  """
  ccs = connected_components(mask)
  num_ccs, cc_idxs = ccs
  return [np.where(cc_idxs == i)[0] for i in range(num_ccs)]

def reduce_cc_list_by_union(cc_list, max_ccs):
  """Takes a cc list that is too long and merges some components to bring it
  to max_ccs"""
  if max_ccs < 1:
    raise ValueError("max_ccs must be positive")
  while len(cc_list) > max_ccs:
    i, j = np.random.choice(len(cc_list), 2, replace=False)
    cc_list[i] = np.union1d(cc_list[i], cc_list[j])
    del cc_list[j]
  return cc_list

def disentangled_components(cc_lst):
  """Converts connected component list into a list of disentangled subsets
  of the indices.
  """
  subsets = powerset(len(cc_lst))
  res = []
  for subset in subsets:
    res.append(reduce(np.union1d, [cc_lst[i] for i in subset], np.array([])).astype(np.int64))
  return set(map(tuple, res))

def get_dcs_from_mask(mask, max_ccs = 6):
  cc = get_cc_from_mask(mask)
  return disentangled_components(reduce_cc_list_by_union(cc, max_ccs))

def transitions_and_masks_to_proposals(t1,
                                       t2,
                                       m1,
                                       m2,
                                       max_samples=10,
                                       max_ccs=6):
  """ 
  assumes set-based s and a... so shape should be (n_components, *component_shape)
  Takes two transitions with their masks, and combines them
  using connected-component relabeling to form proposals

  Returns a list of tuples of ((s1, a1, s2) proposal, disconnected_component_idxs).
  """
  sa1, s21 = t1
  sa2, s22 = t2

  # get_dcs_from_mask should return a set of tuples of indices, inc. the empty tuple
  # where the subgraph represented by each tuple is disconnected from the result of 
  # the graph. Note that mask should be square, so columns corresp. to action idxs are 
  # dummy columns.
  #
  # E.g., if mask is [[1,0,0,0],[0,1,0,0],[0,0,1,1],[0,0,1,1]],
  # this function should return:
  #   set([ (,), (0,), (1,), (0,1), (2, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2, 3)  ])

  dc1 = get_dcs_from_mask(m1, max_ccs)
  dc2 = get_dcs_from_mask(m2, max_ccs)

  # get shared connected components in random order
  shared_dc = list(dc1.intersection(dc2))
  random.shuffle(shared_dc)

  # subsample shared_dc down to max_samples
  if len(shared_dc) > max_samples:
    shared_dc = shared_dc[:max_samples]

  all_idxs = set(range(len(sa1)))

  res = []
  for dc in shared_dc:
    not_dc = list(all_idxs - set(dc))
    dc = list(dc) # (0, 2)

    proposed_sa = np.zeros_like(sa1)
    proposed_s2 = np.zeros_like(sa1)

    proposed_sa[dc]     = sa1[dc]
    proposed_sa[not_dc] = sa2[not_dc]
    proposed_s2[dc]     = s21[dc]
    proposed_s2[not_dc] = s22[not_dc]

    proposed_t = (proposed_sa, proposed_s2)
    res.append((proposed_t, tuple(dc)))

  return res

def relabel_generic(args):
  return transitions_and_masks_to_proposals(*args)

def enlarge_dataset_generic(states, actions, next_states, num_pairs, relabel_samples_per_pair,
                    batch_get_mask, pool=True, max_cpus=16, add_bad_dcs=False, threshold=0.02):
  """
  This does random coda on generic data, using the following types:

  Inputs:
    states, next_states: [batch, n_components, state_feats]             # NOTE: assumes 1d state feats
    actions: [batch, action_feats] or [batch, n_components, action_feats]
    custom_get_mask: (batch_states, batched_actions) -> [batch_dim, state_feats + action_feats, state_feats + action_feats]

  Returns:
    (new_states, new_actions, new_next_states) with same shapes as inputs (except batch_dim)
  """
  if pool:
    mp_pool = mp.Pool(max(1, min(mp.cpu_count() - 1, max_cpus)))
    map_fn  = mp_pool.map
  else:
    map_fn  = map

  data_len, n_state_components, n_state_feats = states.shape
  squeeze_on_return = False
  if len(actions.shape) == 2:
    n_action_components = 1
    squeeze_on_return = True
    actions = actions[:, None]
  else:
    n_action_components = actions.shape[1]

  masks = batch_get_mask.get_mask(states, actions,THRESH=threshold)
  
  assert masks.shape[1] == masks.shape[2] == n_state_components + n_action_components

  bad_dcs = set([(), tuple(list(range(n_state_components + n_action_components)))])

  Is = np.random.randint(data_len, size=(num_pairs,))
  Js = np.random.randint(data_len, size=(num_pairs,))

  t1s = list(zip(batch_block_diag(states[Is], actions[Is]), batch_block_diag(next_states[Is], actions[Is])))
  t2s = list(zip(batch_block_diag(states[Js], actions[Js]), batch_block_diag(next_states[Js], actions[Js])))

  m1s = masks[Is]
  m2s = masks[Js]

  args = [(t1, t2, m1, m2, relabel_samples_per_pair) for t1, t2, m1, m2 in zip(t1s, t2s, m1s, m2s)]

  proposals_and_dcs = map_fn(relabel_generic, args)
  proposals_and_dcs = sum(proposals_and_dcs, []) # [((sa1, sa2), dc), ... ]

  new_s1s = []
  new_a1s = []
  new_s2s = []
  dcs     = []

  for (sa1, sa2), dc in proposals_and_dcs:
    if (not add_bad_dcs) and (dc in bad_dcs):
      continue
    new_s1s.append(sa1[:n_state_components, :n_state_feats])
    new_a1s.append(sa1[n_state_components:, n_state_feats:])
    new_s2s.append(sa2[:n_state_components, :n_state_feats])
    dcs.append(dc)
  

  new_s1s = np.array(new_s1s)
  new_a1s = np.array(new_a1s)
  new_s2s = np.array(new_s2s)

  if not len(new_s1s):
    if pool:
      mp_pool.close()
      mp_pool.join()
    return (new_s1s, new_a1s, new_s2s)

  masks = batch_get_mask.get_mask(new_s1s, new_a1s,THRESH=threshold)
  pdcs  = map_fn(get_dcs_from_mask, masks)

  # Now verify that proposals are valid
  valid_idxs = []
  for i, (pdc, dc) in enumerate(zip(pdcs, dcs)):
    if dc in pdc:
      valid_idxs.append(i)

  new_s1s = new_s1s[valid_idxs]
  new_a1s = new_a1s[valid_idxs]
  new_s2s = new_s2s[valid_idxs]

  if squeeze_on_return:
    new_a1s = new_a1s.squeeze(1)

  if pool:
    mp_pool.close()
    mp_pool.join()

  return (new_s1s, new_a1s, new_s2s)
