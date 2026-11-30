import os
for fn in ['steady_state_outputs.csv', 'ss_obs.csv']:
    if os.path.exists(fn):
        os.remove(fn)
