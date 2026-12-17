import pandas as pd
df = pd.read_csv('steady_state_outputs.csv')
df.insert(0, 'row', range(len(df)))
df.to_csv('ss_obs.csv', index=False)
