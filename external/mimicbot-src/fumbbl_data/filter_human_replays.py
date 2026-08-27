import pandas as pd

TEAM_1_RACE = 'team1_race_name'
TEAM_2_RACE = 'team2_race_name'

df = pd.read_csv('fumbbl_data/dataBB.csv', index_col=0)
# both teams must have a human race (can be 'Human' or 'Humans')
human_filter = ((df[TEAM_1_RACE] == 'Human') | (df[TEAM_1_RACE] == 'Humans'))\
    & ((df[TEAM_2_RACE] == 'Human') | (df[TEAM_2_RACE] == 'Humans'))
df_human = df[human_filter]
df_human = df_human.reset_index()
# convert replay_id to int to discard '.0' at end
df_human['replay_id'] = df_human['replay_id'].astype('int')
df_human.to_csv('fumbbl_data/dataBB_human.csv')
