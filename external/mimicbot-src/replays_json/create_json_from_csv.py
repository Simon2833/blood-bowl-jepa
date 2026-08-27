import fumbblreplay
import json
import pandas as pd

REPLAY_ID = 'replay_id'

df = pd.read_csv('fumbbl_data/dataBB_human.csv', index_col=0)
for r_id in df[REPLAY_ID]:
    data = fumbblreplay.get_replay_data(r_id)
    with open("fumbbl_replay_" + str(r_id) + ".json", "wt") as file:
        json.dump(data, file, indent=4)
