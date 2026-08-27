import os
import json
from select import select
import pandas as pd

import botbowl
import numpy as np
from itertools import count

def import_fumbbl_data(path):
    """
    Import all human vs human game data from json files generated from fumbbl.com import
    """
    dataset = {
        'X_spatial': [],
        'X_non_spatial': [],
        'Y': []
    }

    for file in os.listdir(path):

        if not file.endswith('.json'):
            continue
        
        with open("ai-for-bloodbowl/replays_json/"+file, "rb") as f:
            replay = json.load(f)
            print('Loaded ', (f))

            # get information for all steps in the game:

            # save current half and round:
            current_half = 1
            current_round = 1

            current_weather = ""

            team_home_id = 0
            team_away_id = 0
            active_player = -1

            for servermessage in replay:
                # check if this part contains general game info:
                if servermessage["netCommandId"] == "serverGameState":
                    info = servermessage["game"]
                    team_away_id = info["teamAway"]["teamId"]
                    team_home_id = info["teamHome"]["teamId"]

                # check if this part contains game steps:
                if servermessage["netCommandId"] == "serverReplay":
                    commands = servermessage["commandArray"]

                    spatial_observations = []
                    non_spatial_observations = []
                    selected_action = []

                    # (1) get non-spatial observations

                    for command in commands:
                        if command["netCommandId"] == "serverModelSync":
                            if command["reportList"] != None and command["reportList"]["reports"] != None:
                                for r in command["reportList"]["reports"]:
                                    if "half" in r.keys() and r["half"] != None and r["half"] == 2:
                                        current_half = 2
                                    if "weather" in r.keys() and r["weather"] != None:
                                        current_weather = r["weather"]
                            if command["modelChangeList"] != None and command["modelChangeList"]["modelChangeArray"] != None:
                                for change in command["modelChangeList"]["modelChangeArray"]:
                                    if "modelChangeId" in change.keys() and change["modelChangeId"] != None and change["modelChangeId"] == "turnDataSetTurnNr":
                                        current_round = change["modelChangeValue"]
                                    if "modelChangeId" in change.keys() and change["modelChangeId"] != None and change["modelChangeId"] == "actingPlayerSetPlayerId":
                                        active_player = change["modelChangeValue"]

                    non_spatial_observations.append(current_half - 1.0)                                 # 0     half        checked
                    non_spatial_observations.append(current_round / 8.0)                                # 1     round       checked

                    non_spatial_observations.append(1.0 * (current_weather == "Sweltering Heat"))       # 2     weather     checked
                    non_spatial_observations.append(1.0 * (current_weather == "Very Sunny"))            # 3     weather     checked
                    non_spatial_observations.append(1.0 * (current_weather == "Nice Weather"))          # 4     weather     checked
                    non_spatial_observations.append(1.0 * (current_weather == "Pouring Rain"))          # 5     weather     checked
                    non_spatial_observations.append(1.0 * (current_weather == "Blizzard"))              # 6     weather     checked



                    dataset['X_non_spatial'].append(non_spatial_observations)

                    # (2) get spatial observations

                    dataset['X_spatial'].append(spatial_observations)

                    # (3) get selected actions

                    dataset['Y'].append(selected_action)

    return dataset

d = import_fumbbl_data("ai-for-bloodbowl/replays_json")
