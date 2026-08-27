# Outcome types

The reports in the replays contains only the outcome types and not the exact actions (or action types).
The outcomes depends on the actions or on the procedures.

For each game state there could be 0, 1 or more outcomes :c.

Moreover, some procedures depends on the game rng, which is not available. These procedures are CoinTossFlip and ThrowARock.
The second one might be not used. We might be able to reproduce everything that depends on dice.

* __Outcome id - Outcome type: Action id - Action type__

## Start game

This include different procedures (e.g., StartGame, Fans, WeatherTable)

* 90 - GAME_STARTED: 1 - START_GAME				(always 1st action, performed by away team)
* 3 - WEATHER_SWELTERING_HEAT: no 				(always 2nd outcome, depends on dice)
* 4 - WEATHER_VERY_SUNNY: no
* 5 - WEATHER_NICE: no
* 6 - WEATHER_POURING_RAIN: no
* 7 - WEATHER_BLIZZARD: no
* 126 - TEAM_SPECTATORS: no 					(3rd and 4th outcome, depends on dice)
* 92 - SPECTATORS: no 							(5th outcome, depends on TEAM_SPECTATORS)
* 93 - FAME: no 								(6th and 7th outcome, depends on SPECTATORS)


## CoinTossFlip procedure
The action is choosing HEADS or TAILS. The oucome depends on the coin flip.

This is the 8th outcome.

* 1 - HEADS_WON: 3 - HEADS 						(if rng.rand(1)[0] >= 0.5)
* 87 - TAILS_LOSS: 3 - HEADS					(else)
* 86 - TAILS_WON: 4 - TAILS						(if rng.rand(1)[0] >= 0.5)
* 2 - HEADS_LOSS: 4 - TAILS						(else)

## CoinTossKickReceive procedure
Here we decide who kicks and who receives.

This is the 9th outcome.

* 84 - HOME_RECEIVE: 5 - KICK / 6 - RECEICE		(depends on who is home/away and on who won the coin flip)
* 85 - AWAY_RECEIVE: 5 - KICK / 6 - RECEICE

## Setup procedure
Here we place the players. There are actions to select the predefined formations.
END_SETUP ends the procedure if there is a valid formation.


* 9 - PLAYER_PLACED: 7 - PLACE_PLAYER 
* 9 - PLAYER_PLACED: 50 - SETUP_FORMATION_WEDGE (predefined formation, many PLAYER_PLACED)
* 9 - PLAYER_PLACED: 51 - SETUP_FORMATION_LINE 
* 9 - PLAYER_PLACED: 52 - SETUP_FORMATION_ZONE 
* 9 - PLAYER_PLACED: 53 - SETUP_FORMATION_SPREAD 
* 10 - ILLEGAL_SETUP_NUM: 8 - END_SETUP			(not enough players)
* 11 - ILLEGAL_SETUP_SCRIMMAGE: 8 - END_SETUP 	(wrong formation on the scrimmage line)
* 12 - ILLEGAL_SETUP_WINGS: 8 - END_SETUP		(wrong number of players on the wings)
* 38 - SETUP_DONE: 8 - END_SETUP 				(legal setup)

## Kicking
Now we start the game. This is before the first turn.
Multiple procedures are included (e.g., PlaceBall, Scatter)
These events have an effect on the game.

These events are reported **AFTER** their effects.

* KICKOFF_GET_THE_REF: no 						(events during kickoff)
	* Causes EXTRA_BRIBE
* KICKOFF_RIOT: no
	* Causes TURN_ADDED	or TURN_SKIPPED
* KICKOFF_PERFECT_DEFENSE: no
	* Causes Setup procedure (see setup actions)
* KICKOFF_HIGH_KICK: no
	* Action SELECT_NONE						(do nothing)
	* PLAYER_PLACED_HIGH_KICK: SELECT_PLAYER    (move player to ball)
	* SETUP_DONE: END_SETUP						(do nothing (?))
* KICKOFF_CHEERING_FANS: no
	* Causes CHEERING_FANS_ROLL
	* Causes EXTRA_REROLL
* KICKOFF_CHANGING_WHEATHER: no 				(change wheather)
	* Causes weather outcome
* KICKOFF_BRILLIANT_COACHING: no
	* Causes BRILLIANT_COACHING_ROLL
	* Causes EXTRA_REROLL
* KICKOFF_QUICK_SNAP: no
	* Causes an extra turn for the receiving team (see turn actions)
* KICKOFF_BLITZ: no
	* Causes an extra turn for the kicking team (see turn actions)
* KICKOFF_THROW_A_ROCK: no
	* Causes THROW_A_ROCK_ROLL
	* Causes HIT_BY_ROCK 						(hit random players with a rock)
* KICKOFF_PITCH_INVASION: no
	* Causes KNOCKED_OUT, STUNNED or PLAYER_READY
	* Causes Apothecary procedure (see apothecary)		

* TOUCHBACK: no
	* Cause TOUCHBACK_BALL_PLACED: SELECT_PLAYER (game.rng if all players down)
* BALL_HIT_GROUND: no
	* Causes BALL_BOUNCED, touchback procedure, 
	* Causes BALL_BOUNCE_PLAYER or BALL_BOUNCE_GROUND
* BALL_HIT_PLAYER: no
	* Causes catch procedure

* 13 - BALL_PLACED: 9 - PLACE_BALL				(this ends the kickoff phase)
* 91 - BALL_SCATTER: no 						(after kicking but also other events)
* 95 - KICK_OPP_HALF: ???						(might happen in this phase)
* 96 - GENTLE_GUST_OUT_OF_BOUNDS: ???			
* 97 - GENTLE_GUST_IN_BOUNDS: ???
* 98 - GENTLE_GUST_OPP_HALF: ???
* 34 - KICK_IN_BOUNDS: no 						(result of kicking)
* 35 - KICK_OUT_OF_BOUNDS: no 


## Apothecary

Cure a player when knocked out or when a casualty happens.

Knock out:

* APOTHECARY_USED_KO: USE_APOTHECARY			(We cannot directly distinguish this)
* APOTHECARY_USED_KO: DONT_USE_APOTHECARY

Casualty:

* CASUALTY_APOTHECARY: USE_APOTHECARY
* Actions: SELECT_FIRST_ROLL, SELECT_SECOND_ROLL
	* Causes casualty procedure (see casualty)
	
## Turn
The turn of a player, between `TURN_START` and `TURNOVER` or `END_OF_TURN` (_sometimes the end is missing, I don't know why yet_)
Kincking for the second half generate `TURN_START` but no `TUNRONVER` or `END_OF_TURN`.

## Casualty

## Catch

## Move


