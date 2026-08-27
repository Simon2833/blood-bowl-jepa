# Master Project - Group 15

## Contribution

We workder on the following files and folders:

* botbowl_replay/: this folder is an attemp on how to comvert the Bot Bowl III replays
* demo/: demonstration of our bots
* fumbbl_data/: this folder is an attemp on how to comvert the FUMBBL replays
* mcts/: this folder contains the MnMs agent and a copy of the MCTS agent (this one is from botbowl). The files `bbhash.py` and `mcts.py` have been copied and adapted from the botbowl framework.
* mimicbot/: this folder contains the MimicBot agent. Some files (like `scripted_bot.py`) have been adapted from the botbowl framework, while others are adaptation of Carlos' work
* replays_json/: this folder is also an attemp on how to comvert the FUMBBL replays

## How to run

### Demo

From the demo folder, run `python3 demo.py -h` for help.
The file `run.sh` is an example on how to run the demo. It starts the game server with a game with the given bots.

### MnMs evaluation

From the mcts folder, run `python3 evaluation.py -h` for help.
The file `eval.sh` contains three examples on how to run it. This does not start the game server, but it simply run 
the given number of games between the bots. This is repeat on both sides of the board.

### MimicBot training and evaluation

**TODO write about MimicBot**


