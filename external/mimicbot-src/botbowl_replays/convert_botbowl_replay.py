import pickle
import time
import os
from typing import Dict, Any, Union, List
from botbowl import (
    # Replays
    Replay,
    ReplayStep,
    get_data_path,
    Outcome,
    # Game model
    Agent,
    Player,
    PlayerState,
    Team,
    TeamState,
    Game,
    GameState,
    Square,
    Clock,
    Dugout,
    Ball,
    Bomb,
    Pitch,
    TwoPlayerArena,
    # Actions
    Action,
    # Enumerators
    CasualtyEffect,
    Skill,
    WeatherType,
    OutcomeType,
    RollType,
    ActionType,
    # Dice
    D3,
    D6,
    D8,
    BBDie,
    BBDieResult,
    DiceRoll,
    # Others
    load_config,
    load_rule_set,
)


def log(verbose, text):
    if verbose:
        print(text)


try:
    import ffai

    def update_replay_framework(replay_id: str):
        """
        Save the raplays by using objects from the current version of botbowl

        Args:
            replay_id (str): name of the replay in the replays folder. This does
                not include the ".rep" at the end

        Returns:
            None.

        """
        # Load
        replay = Replay(replay_id, load=True)

        # Substitute the steps
        steps = {i: ReplayStep(j.game, j.num_reports) for i, j in replay.steps.items()}
        replay.steps = steps

        # Substitute the reports
        # TODO
        # replay.reports contains the concrete objectes (i.e. team, player, etc,... from ffai)

        # Copied from Replay.dump
        directory = get_data_path("replays")
        filename = os.path.join(directory, f"{replay_id}_botbowl.rep")
        with open(filename, "wb") as f:
            pickle.dump(replay, f)


except:
    print("The replays are pickle objects from the ffai package.")
    print("To install:")
    print("wget https://github.com/njustesen/botbowl/archive/refs/tags/v0.3.1.tar.gz")
    print("python -m pip install v0.3.1.tar.gz")

# Things to set
# ActionChoice
# Action    -> missing


class FakeGenerator:
    # TODO define the other methods
    def __init__(self, value):
        self.value = value

    def randint(self, **args):
        return int(self.value)


def none_or_get(keys: str, info, ref_table):
    """
    Return the object by id if the info contains its id.
    Otherwise return None

    Args:
        keys: object(s) to find.
        info: dictionary with the descriptions
        ref_table: objects by id

    Returns:
        Objects

    """
    item = info[keys]
    if item is not None:
        item = ref_table[item]
    return item


def _build_roll(info: Dict, ref_table: Dict[str, Any]) -> Outcome:
    get = {"D3": D3, "D6": D6, "D8": D8, "BB": BBDie}

    roll = DiceRoll.__new__(DiceRoll)

    roll.sum = info.get("sum", 0)
    roll.modifier = info.get("modifier", 0)
    roll.target = info.get("target")

    roll.d68 = False

    roll.target_higher = info.get("target_higher", True)
    roll.target_lower = info.get("target_lower", False)

    roll.highest_succeed = info.get("highest_succeed", True)
    roll.lowest_fail = info.get("lowest_fail", True)

    roll.roll_type = RollType[info["roll_type"]]

    roll.dice = [get[i["die_type"]](None) for i in info["dice"]]

    if len(roll.dice) == 2:
        if set(roll.dice) == {D6, D8}:
            roll.d68 = True
    return roll


def _build_outcome(info: Dict, ref_table: Dict[str, Any]) -> Outcome:
    pos = info["pos"]
    if pos is not None:
        pos = Square(pos["x"], pos["y"], False)
    skill = info["skill"]
    if skill is not None:
        skill = Skill[skill]
    rolls = [_build_roll(i, ref_table) for i in info["rolls"]]
    outcome = Outcome(
        outcome_type=OutcomeType[info["outcome_type"]],
        position=pos,
        player=none_or_get("player_id", info, ref_table),
        opp_player=none_or_get("opp_player_id", info, ref_table),
        rolls=rolls,
        team=none_or_get("team_id", info, ref_table),
        n=info["n"],
        skill=skill,
    )
    return outcome


def _build_agent(info: Dict, ref_table: Dict[str, Any], force_human=True) -> Agent:
    """
    Create an Agent given its description.
    The new object is added to ref_table

    Args:
        info (Dict): DESCRIPTION.
        ref_table (Dict[str, Any]): set of ids and objects
        force_human: the agents are set to human, but we have to manually select the actions

    Returns:
        Agent
    """
    human = info["human"] or force_human

    agent = Agent(info["name"], human, info["agent_id"])
    ref_table[agent.agent_id] = agent
    return agent


def _build_timelimits(info: Dict, ref_table: Dict[str, Any]):
    pass


def _build_clock(info: Dict, ref_table: Dict[str, Any]):
    team = ref_table[info["team_id"]]
    clock = Clock(team, info.get("seconds", 0), info.get("is_primary", False))

    clock.started_at = info.get("started_at", time.time())  # This could cause problems
    clock.paused_at = (
        None if info.get("is_running") else clock.started_at + 1
    )  # Info missing
    clock.paused_seconds = info.get("paused_seconds")

    return clock


def _build_gamestate(game: Game, info: Dict, ref_table: Dict[str, Any]):

    "available_actions",
    "reports",
    "player_action_type",

    # Game is needed only for the pitch size
    game.state.half = info.get("half", 1)

    # TODO use none_or_get(..., info, ref_table)
    kicking_first_half = info.get("kicking_first_half")
    if kicking_first_half is not None:
        game.state.kicking_first_half = ref_table.get(kicking_first_half)

    receiving_first_half = info.get("receiving_first_half")
    if receiving_first_half is not None:
        game.state.receiving_first_half = ref_table.get(receiving_first_half)

    kicking_this_drive = info.get("kicking_this_drive")
    if kicking_this_drive is not None:
        game.state.kicking_this_drive = ref_table.get(kicking_this_drive)

    receiving_this_drive = info.get("receiving_this_drive")
    if receiving_this_drive is not None:
        game.state.receiving_this_drive = ref_table.get(receiving_this_drive)

    game.state.game_over = info.get("game_over")
    game.state.weather = WeatherType[info.get("weather", "NICE")]
    game.state.gentle_gust = info.get("gentle_gust", False)

    current_team_id = info.get("current_team_id")
    if current_team_id is not None:
        game.state.current_team = ref_table.get(current_team_id)

    game.state.round = info.get("round", 0)
    game.state.spectators = info.get("spectators", 0)

    active_player_id = info.get("active_player_id")
    if active_player_id is not None:
        game.state.current_team = ref_table.get(active_player_id)

    game.state.clocks = [_build_clock(i, ref_table) for i in info.get("clocks", [])]

    game.state.dugout = {}
    home_dugout = _build_dugout(info["home_dugout"], ref_table)
    away_dugout = _build_dugout(info["away_dugout"], ref_table)
    game.state.dugout[game.state.home_team.team_id] = home_dugout
    game.state.dugout[game.state.away_team.team_id] = away_dugout

    game.state.pitch = _build_pitch(info["pitch"], ref_table)


def _build_game(info: Dict, ref_table: Dict[str, Any], config_file="bot-bowl-iii"):
    [
        "state",
        "stack",  # From state, stack is just the list of names
        "squares_moved",  # squares moved by the active player: gamestate.active_player.state.squares_moved
        "can_home_team_use_reroll",  # function output, depends on stack
        "can_away_team_use_reroll",
        "time_limits",  # depens on config
        "active_other_player_id",  # function output, depends on stack
    ]

    # Missing:
    # self.last_request_time = None
    # self.last_action_time = None
    # self.action = None
    # self.trajectory = Trajectory()
    # square_shortcut

    # No action needed:
    # arena: load from config, only visual + size
    # actor: from the agent of the active team

    config = load_config(config_file)
    ruleset = load_rule_set(info["ruleset"])
    home_team = _build_team(ruleset, info["state"]["home_team"], ref_table)
    away_team = _build_team(ruleset, info["state"]["away_team"], ref_table)

    home_agent = _build_agent(info["home_agent"], ref_table)
    away_agent = _build_agent(info["away_agent"], ref_table)

    game = Game(
        game_id=info.get("game_id"),
        home_team=home_team,
        away_team=away_team,
        home_agent=home_agent,
        away_agent=away_agent,
        config=config,
        # arena: Optional[TwoPlayerArena] = None,
        ruleset=ruleset,
        # state: Optional[GameState] = None,
        seed=None,
        record=False,
    )

    game.start_time = info["start_time"]
    game.end_time = info["end_time"]

    # actor_id = info.get("actor_id")
    # if actor_id is None:
    #     game.actor = None
    # else:
    #     game.actor = ref_table[actor_id]  # agent

    ref_table[game.game_id] = game
    # game.init()
    _build_gamestate(game, info["state"], ref_table)
    return game


def _build_playerstate(info: Dict, ref_table: Dict[str, Any]) -> PlayerState:
    """
    Create a PlayerState given its description.
    The new object is added to ref_table

    Args:
        info (Dict): DESCRIPTION.
        ref_table (Dict[str, Any]): set of ids and objects

    Returns:
        PlayerState
    """
    state = PlayerState()
    # Try to set the values, use the default ones if missing
    state.up = info.get("up", True)
    state.in_air = info.get("in_air", False)
    state.used = info.get("used", False)
    state.spp_earned = info.get("spp_earned", 0)
    state.moves = info.get("moves", 0)
    state.stunned = info.get("stunned", False)
    state.bone_headed = info.get("bone_headed", False)
    state.hypnotized = info.get("hypnotized", False)
    state.really_stupid = info.get("really_stupid", False)
    state.heated = info.get("heated", False)
    state.knocked_out = info.get("knocked_out", False)
    state.ejected = info.get("ejected", False)
    state.injuries_gained = [CasualtyEffect[i] for i in info.get("injuries_gained", [])]
    state.wild_animal = info.get("wild_animal", False)
    state.taken_root = info.get("taken_root", False)
    state.blood_lust = info.get("blood_lust", False)
    state.picked_up = False  #  Not saved in current or previous version
    state.used_skills = set()  # Not saved in current or previous version
    state.squares_moved = [
        Square(i["x"], i["y"], False) for i in info.get("squares_moved", [])
    ]
    state.has_blocked = info.get("has_blocked", False)
    state.failed_nega_trait_this_turn = info.get(
        "failed_nega_trait_this_turn", False
    )  # Note saved in previous version
    return state


def _build_player(ruleset, info, ref_table):
    # No action needed:
    # - role_skills
    # - niggling_injuries

    position = info.get("position")
    if position is not None:
        position = Square(position["x"], position["y"], False)
    team = ref_table.get(info["team_id"])
    if team is None:
        print(f"Missing team for {info.get('player_id')}-{info.get('name')}")

    p = Player(
        info.get("player_id"),
        role=ruleset.get_role(info["role"], "Human"),
        name=info.get("name", "Player"),
        nr=info.get("nr", 1),
        team=team,  # Set later
        extra_skills=[Skill[i] for i in info.get("extra_skills", [])],
        extra_ma=0,
        extra_st=0,
        extra_ag=0,
        extra_av=0,
        niggling_injuries=0,  # Appended to injuries
        mng=info.get("mng", False),
        spp=info.get("spp", 0),
        injuries=[CasualtyEffect(i) for i in info.get("injuries", [])],
        position=position,
    )
    # Add player to the reference table
    ref_table[p.player_id] = p

    # Correct missing extra stats
    if info.get("ag") is not None:
        while p.get_ag() != info["ag"]:
            p.extra_ag += 1

    if info.get("av") is not None:
        while p.get_av() != info["av"]:
            p.extra_av += 1

    if info.get("ma") is not None:
        while p.get_ma() != info["ma"]:
            p.extra_ma += 1

    if info.get("st") is not None:
        while p.get_st() != info["st"]:
            p.extra_st += 1

    p.state = _build_playerstate(info["state"], ref_table)
    return p


def _build_teamstate(team: Team, info: Dict, ref_table: Dict[str, Any]) -> TeamState:
    """
    Create a TeamState given its description.
    The new object is added to ref_table

    Args:
        team: (Team)
        info (Dict): DESCRIPTION.
        ref_table (Dict[str, Any]): set of ids and objects

    Returns:
        TeamState
    """
    ts = TeamState(team)
    # TODO check that there are no unexpected keys
    for key, value in info.items():
        ts.__setattr__(key, value)
    return ts


def _build_team(ruleset, info, ref_table):
    t = Team(
        team_id=info.get("team_id"),
        name=info.get("name", "Team"),
        race=info.get("race", "Human"),
        players=None,
        treasury=info.get("treasury", 0),
        apothecaries=info.get("apothecaries", 0),
        rerolls=info.get("rerolls", 0),
        ass_coaches=info.get("ass_coaches", 0),
        cheerleaders=info.get("cheerleaders", 0),
        fan_factor=info.get("fan_factor", 0),
    )
    t.state = _build_teamstate(t, info["state"], ref_table)
    ref_table[t.team_id] = t

    players = [
        _build_player(ruleset, v, ref_table) for k, v in info["players_by_id"].items()
    ]
    t.players = players
    return t


def _build_dugout(info, ref_table):
    team = ref_table[info["team_id"]]
    d = Dugout(team)
    d.kod = [ref_table[i] for i in info["kod"]]
    d.casualties = [ref_table[i] for i in info["casualties"]]
    d.dungeon = [ref_table[i] for i in info["dungeon"]]
    d.reserves = [ref_table[i] for i in info["reserves"]]
    return d


def _build_catchable(cls, info, ref_table):
    position = info.get("position")
    if position is not None:
        position = Square(position["x"], position["y"], False)
    return cls(position, info.get("on_ground", True), info.get("is_carried", False))


def _build_pitch(info, ref_table):
    balls = [_build_catchable(Ball, i, ref_table) for i in info["balls"]]
    bomb = info.get("bomb")
    if bomb is not None:
        bomb = _build_catchable(Bomb, bomb, ref_table)

    board = info["board"]
    for i in range(len(board)):
        for j in range(len(board[i])):
            if board[i][j] is not None:
                board[i][j] = ref_table[board[i][j]]
    height = len(board)
    width = len(board[0])

    pitch = Pitch(width, height)
    pitch.bomb = bomb
    pitch.balls = balls

    return pitch


def _set_dice(replay):
    get = {"D3": D3, "D6": D6, "D8": D8, "BB": BBDie}

    # Reset
    clear_dice()

    last = replay.last()
    # Rolls of outcomes with rolls
    rolls = [i["rolls"] for i in last.game["state"]["reports"] if len(i["rolls"]) != 0]

    for roll in rolls:
        for r in roll:  # Every roll can have multiple sub-rolls
            dice = r.get("dice", [])
            for i in dice:
                d = get[i["die_type"]]
                if d == BBDie:
                    value = BBDieResult[i["result"]]
                else:
                    value = i["result"]
                d.fix(value)


def set_dice_from_reports(reports, start=0):
    get = {"D3": D3, "D6": D6, "D8": D8, "BB": BBDie}

    # Reset
    clear_dice()

    # Rolls of outcomes with rolls
    rolls = [i.rolls for i in reports if len(i.rolls) != 0]

    for roll in rolls:
        for r in roll:  # Every roll can have multiple sub-rolls
            dice = r.dice
            for i in dice:
                d = get[i.to_json()["die_type"]]
                d.fix(i.value)


def clear_dice():
    for d in [D3, D6, D8, BBDie]:
        d.FixedRolls = []


def _get_outcomes(reports, ref_table):
    return [_build_outcome(i, ref_table) for i in reports]


def reconstruct_game(replay_id, verbose=False):
    log(verbose, "Loading replay")
    replay = Replay(replay_id, load=True)
    log(verbose, "--done")

    first_step = replay.first()
    ref_table = {}

    log(verbose, "Setting dice")
    _set_dice(replay)
    log(verbose, "--done")

    log(verbose, "Building game")
    game = _build_game(first_step.game, ref_table)
    log(verbose, "--done")

    log(verbose, "Building reports")
    reports = _get_outcomes(replay.last().game["state"]["reports"], ref_table)
    log(verbose, "--done")

    log(verbose, "Setting dice")
    _set_dice(replay)
    log(verbose, "--done")
    return game, reports, ref_table


if __name__ == "__main__":
    print("Testing replay")
    game, reports, ref = reconstruct_game("2", True)
    game.init()
    print("Testing replay")
    game, reports, ref = reconstruct_game("2", True)
    game.init()
    print("Testing replay")
    game, reports, ref = reconstruct_game("2", True)
    game.init()
