"""[Kuan project] Convert AsprinChina's 62 + 146 = 208 bus36 topology actions into Grid2Op action vectors.

Source: github.com/Aspirin96/L2RPN_NIPS_2020_a_PPO_Solution (MPL-2.0), submission/actions62.npy and
actions146.npy (NeurIPS 2020 L2RPN Track 1, 2nd place). Each row is a 494-dim vector; their agent decodes
it with `action_space({'change_bus': array[236:413]})` (only the 177-element change_bus part is used), and
so do we.

Outputs (same names as Frank's protocol, team/data/):
  bus36_asprin208.npy     208 rows, for baselines.py --agent greedy
  bus36_asprin208_rl.npy  209 rows (row 0 = do nothing), for RL2Grid --action-file

Usage: python make_asprin_actions.py <dir with actions62.npy and actions146.npy>
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
import grid2op  # noqa: E402
from lightsim2grid import LightSimBackend  # noqa: E402

src = sys.argv[1]
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(out_dir, exist_ok=True)

raw = np.concatenate([np.load(os.path.join(src, f), allow_pickle=False) for f in ("actions62.npy", "actions146.npy")])
assert raw.shape == (208, 494), raw.shape
assert not raw[:, :236].any() and not raw[:, 413:].any(), "expected only the change_bus part to be used"

env = grid2op.make("l2rpn_neurips_2020_track1_small", backend=LightSimBackend())
space = env.action_space
assert space.dim_topo == 177, space.dim_topo

vects, subs = [], set()
for row in raw:
    act = space({"change_bus": row[236:413].astype(bool)})
    v = act.to_vect().astype(np.float32)
    assert space.from_vect(v) == act, "round trip failed"
    subs.update(np.flatnonzero(act.get_topological_impact()[1]).tolist())
    vects.append(v)
vects = np.stack(vects)

noop = space({}).to_vect().astype(np.float32)
assert space.from_vect(noop) == space({})
rl = np.concatenate([noop[None], vects])

np.save(os.path.join(out_dir, "bus36_asprin208.npy"), vects)
np.save(os.path.join(out_dir, "bus36_asprin208_rl.npy"), rl)
n_unique = len({v.tobytes() for v in vects})
print(f"saved {vects.shape} and {rl.shape} to {out_dir}")
print(f"vector length {space.size()}, unique actions {n_unique}/208, substations covered {len(subs)}/36: {sorted(subs)}")
