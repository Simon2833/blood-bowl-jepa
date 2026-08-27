# Replay

## Non-spatial observations (115)

Notes:

* 1.0 * (something) is used to convert bool to float
* `opp` refers to the opposite team
* `len` is the length, it is used to count items/players
* Values are generally normalized
* Unknown observation are set to 0
* _There is one observation missing_

Info about the rounds (2):

* 0: half - 1.0
* 1: round / 8.0

Info about the weather (5):

* 2: 1.0 * (weather == WeatherType.SWELTERING_HEAT)
* 3: 1.0 * (weather == WeatherType.VERY_SUNNY)
* 4: 1.0 * (weather == WeatherType.NICE)
* 5: 1.0 * (weather == WeatherType.POURING_RAIN)
* 6: 1.0 * (weather == WeatherType.BLIZZARD)

Info about the teams (9):

* 7: 1.0 * (current_team == active_team)                                   -> Who is playng
* 8: 1.0 * (kicking_first_half == active_team)                             -> Who was kiking
* 9: 1.0 * (kicking_this_drive == active_team)
* 10: len(get_reserves(active_team)) / 16.0
* 11: len(get_knocked_out(active_team)) / 16.0
* 12: len(get_casualties(active_team)) / 16.0
* 13: len(get_reserves(get_opp_team(active_team))) / 16.0
* 14: len(get_knocked_out(get_opp_team(active_team))) / 16.0
* 15: len(get_casualties(get_opp_team(active_team))) / 16.0

Info about the resources of the current team (11): 

* 16: active_team.state.score / 16.0
* 17: active_team.state.turn / 8.0
* 18: active_team.state.rerolls_start / 8.0                                -> Max rerolls, I guess
* 19: active_team.state.rerolls / 8.0                                      -> Rerolls available
* 20: active_team.state.ass_coaches / 8.0                                  -> No idea
* 21: active_team.state.cheerleaders / 8.0
* 22: active_team.state.bribes / 4.0
* 23: active_team.state.babes / 4.0                                        -> No idea
* 24: active_team.state.apothecaries / 2                                   -> Cure injured players
* 25: 1.0 * (not active_team.state.reroll_used)                            -> Reroll still available
* 26: active_team.state.fame / 2

Info about the resources of the opponent team team (11): 

* 27: opp_team.state.score / 16.0
* 28: opp_team.state.turn / 8.0
* 29: opp_team.state.rerolls_start / 8.0
* 30: opp_team.state.rerolls / 8.0
* 31: opp_team.state.ass_coaches / 8.0
* 32: opp_team.state.cheerleaders / 8.0
* 33: opp_team.state.bribes / 4.0
* 34: opp_team.state.babes / 4.0
* 35: active_team.state.apothecaries / 2
* 36: 1.0 * (not opp_team.state.reroll_used)
* 37: opp_team.state.fame / 2
        
Info about the special actions available for this turn (6):

* 38: 1.0 * game.is_blitz_available()
* 39: 1.0 * game.is_pass_available()
* 40: 1.0 * game.is_handoff_available()
* 41: 1.0 * game.is_foul_available()
* 42: 1.0 * game.is_blitz()                                                -> TODO check if it is "blitz available" or if this is during a blitz
* 43: 1.0 * game.is_quick_snap()                                           -> No idea
       
Info about the action being performed by the player (6):                   -> Not sure if it is correct

* 44: 1.0 * (player_action_type == PlayerActionType.MOVE)
* 45: 1.0 * (player_action_type == PlayerActionType.BLOCK)
* 46: 1.0 * (player_action_type == PlayerActionType.BLITZ)
* 47: 1.0 * (player_action_type == PlayerActionType.PASS)
* 48: 1.0 * (player_action_type == PlayerActionType.HANDOFF)
* 49: 1.0 * (player_action_type == PlayerActionType.FOUL)

Info about the procedures (binary) (23):                                   -> Complex actions/game mechanics, can be nested

* 50: procedure.StartGame
* 51: procedures.CoinTossFlip
* 52: procedures.CoinTossKickReceive
* 53: procedures.Setup
* 54: procedures.PlaceBall
* 55: procedures.HighKick
* 56: procedures.Touchback
* 57: procedures.Turn
* 58: procedures.MoveAction
* 59: procedures.BlockAction
* 60: procedures.BlitzAction
* 61: procedures.PassAction
* 62: procedures.HandoffAction
* 63: procedures.FoulAction
* 64: procedures.ThrowBombAction                                           -> I don't think humans have bombs
* 65: procedures.Block
* 66: procedures.Push
* 67: procedures.FollowUp
* 68: procedures.Apothecary
* 69: procedures.PassAttempt
* 70: procedures.Interception
* 71: procedures.Reroll
* 72: procedures.Ejection
        
Info about the available actions (only the type)
Note: if setup phase -> set everything to 1)
Note: if it is not a valid setup ignore END_SETUP

* 73: ActionType.START_GAME                                                -> Start of simple actions
* 74: ActionType.HEADS
* 75: ActionType.TAILS
* 76: ActionType.KICK
* 77: ActionType.RECEIVE
* 78: ActionType.END_PLAYER_TURN
* 79: ActionType.USE_REROLL
* 80: ActionType.DONT_USE_REROLL
* 81: ActionType.USE_SKILL
* 82: ActionType.DONT_USE_SKILL
* 83: ActionType.END_TURN
* 84: ActionType.STAND_UP
* 85: ActionType.SELECT_ATTACKER_DOWN
* 86: ActionType.SELECT_BOTH_DOWN
* 87: ActionType.SELECT_PUSH
* 88: ActionType.SELECT_DEFENDER_STUMBLES
* 89: ActionType.SELECT_DEFENDER_DOWN
* 90: ActionType.SELECT_NONE
* 91: ActionType.USE_BRIBE
* 92: ActionType.DONT_USE_BRIBE
* -> **Formation actions** <-                                              -> 4 in the example script
* 97: ActionType.PLACE_BALL                                                -> Start of positional actions
* 98: ActionType.PUSH
* 99: ActionType.FOLLOW_UP
* 100: ActionType.MOVE
* 101: ActionType.BLOCK
* 102: ActionType.PASS
* 103: ActionType.FOUL
* 104: ActionType.HANDOFF
* 105: ActionType.LEAP
* 106: ActionType.STAB
* 107: ActionType.SELECT_PLAYER
* 108: ActionType.START_MOVE
* 109: ActionType.START_BLOCK
* 110: ActionType.START_BLITZ
* 111: ActionType.START_PASS
* 112: ActionType.START_FOUL
* 113: ActionType.START_HANDOFF

## Action Mask (8116)

Use the non-spatial observation for the simple action and the spatial observation
for the positional actions, apply `> 0.0`.

Each action id contains all the information.



## Spatial observations (44)

Notes:

* Each observation is a matrix 17x28
* The shape of the spatial observations is 44x17x28


Available actions (1 if the action can be performed on this position or player)(17): 

* 0: ActionType.PLACE_BALL
* 1: ActionType.PUSH
* 2: ActionType.FOLLOW_UP
* 3: ActionType.MOVE
* 4: ActionType.BLOCK
* 5: ActionType.PASS
* 6: ActionType.FOUL
* 7: ActionType.HANDOFF
* 8: ActionType.LEAP
* 9: ActionType.STAB
* 10: ActionType.SELECT_PLAYER
* 11: ActionType.START_MOVE
* 12: ActionType.START_BLOCK
* 13: ActionType.START_BLITZ
* 14: ActionType.START_PASS
* 15: ActionType.START_FOUL
* 16: ActionType.START_HANDOFF

Board features (1 or 0 if it is about some characteristics of the players)(27):

* 17: OccupiedLayer                                                        -> Doesn't matter which team
* 18: OwnPlayerLayer
* 19: OppPlayerLayer
* 20: OwnTackleZoneLayer                                                   -> For each player: +0.125 around them if they can tackle
* 21: OppTackleZoneLayer
* 22: UpLayer                                                              -> Player is up
* 23: StunnedLayer
* 24: UsedLayer
* 25: RollProbabilityLayer                                                 -> See the code
* 26: BlockDiceLayer                                                       -> See the code
* 27: ActivePlayerLayer
* 28: TargetPlayerLayer
* 29: MALayer                                                              -> 0.1 * numerical_property
* 30: STLayer
* 31: AGLayer
* 32: AVLayer
* 33: MovementLeftLayer                                                    -> 0.1 * movement_left (no sprint)
* 34: GFIsLeftLayer                                                        -> 0.1 * sprint_left, there is also the skill "SPRINT"
* 35: BallLayer
* 36: OwnHalfLayer
* 37: OwnTouchdownLayer
* 38: OppTouchdownLayer(),
* 39: SkillLayer(Skill.BLOCK)                                              -> 1 if player has this skill
* 40: SkillLayer(Skill.DODGE)
* 41: SkillLayer(Skill.SURE_HANDS)
* 42: SkillLayer(Skill.CATCH)
* 43: SkillLayer(Skill.PASS)
