from functools import partial
from multiprocessing import Process, Pipe
import random
from typing import Tuple, Iterable
from scripted_bot import ScriptedBot

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable

import botbowl
from botbowl.ai.env import BotBowlEnv, RewardWrapper, EnvConf, ScriptedActionWrapper, BotBowlWrapper
from a2c_env import A2C_Reward
from botbowl.ai.layers import *
from behavior_cloning import get_dataloader
from dataset import get_scripted_dataset

from mimicbot import MimicBot, MimicBotAgent

import time

# Torch device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Environment
env_size = 11  # Options are 1,3,5,7,11
env_name = f"botbowl-{env_size}"
env_conf = EnvConf(size=env_size, pathfinding=True)


def make_env():
    env = BotBowlEnv(env_conf)
    # env = ScriptedActionWrapper(env, scripted_func=a2c_scripted_actions)
    env = RewardWrapper(env, home_reward_func=A2C_Reward())
    return env



# C_RL = 10
# C_BC = 40
# batch_size = 5
# num_total_steps = 12_000_000
# num_processes = 20
# steps_per_update = C_RL
# learning_rate = 5e-6
# gamma = 0.99
# entropy_coef = 0.01
# value_loss_coef = 0.5
# max_grad_norm = 0.05
# log_interval = 50
# save_interval = 10

# Training configuration
C_RL = 40
C_BC = 40
batch_size = 5
num_steps = 1_000_000
num_processes = 10
steps_per_update = C_RL
learning_rate = 5e-6
gamma = 0.99
entropy_coef = 0.01
value_loss_coef = 0.5
max_grad_norm = 0.05
log_interval = 15
save_interval = log_interval


reset_steps = 5000  # The environment is reset after this many steps it gets stuck

# Self-play
selfplay = False  # Use this to enable/disable self-play
selfplay_window = 1
selfplay_save_steps = int(num_steps / 10)
selfplay_swap_steps = selfplay_save_steps

# When using A2CAgent, remember to set exclude_pathfinding_moves = False if you train with pathfinding_enabled = True


# Make directories
def ensure_dir(file_path):
    directory = os.path.dirname(file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)


ensure_dir("logs/")
ensure_dir("models/")
ensure_dir("plots/")
exp_id = str(uuid.uuid1())
log_dir = f"logs/{env_name}/"
model_dir = f"models/{env_name}/"
plot_dir = f"plots/{env_name}/"
ensure_dir(log_dir)
ensure_dir(model_dir)
ensure_dir(plot_dir)


class Memory(object):
    def __init__(self, steps_per_update, num_processes, spatial_obs_shape, non_spatial_obs_shape, action_space):
        self.spatial_obs = torch.zeros(steps_per_update + 1, num_processes, *spatial_obs_shape)
        self.non_spatial_obs = torch.zeros(steps_per_update + 1, num_processes, *non_spatial_obs_shape)
        self.rewards = torch.zeros(steps_per_update, num_processes, 1)
        self.returns = torch.zeros(steps_per_update + 1, num_processes, 1)
        action_shape = 1
        self.actions = torch.zeros(steps_per_update, num_processes, action_shape)
        self.actions = self.actions.long()
        self.masks = torch.ones(steps_per_update + 1, num_processes, 1)
        self.action_masks = torch.zeros(steps_per_update + 1, num_processes, action_space, dtype=torch.bool)

    def to_device(self, device):
        self.spatial_obs = self.spatial_obs.to(device)
        self.non_spatial_obs = self.non_spatial_obs.to(device)
        self.rewards = self.rewards.to(device)
        self.returns = self.returns.to(device)
        self.actions = self.actions.to(device)
        self.masks = self.masks.to(device)
        self.action_masks = self.action_masks.to(device)

    def insert(self, step, spatial_obs, non_spatial_obs, action, reward, mask, action_masks):
        self.spatial_obs[step + 1].copy_(torch.from_numpy(spatial_obs).float())
        self.non_spatial_obs[step + 1].copy_(torch.from_numpy(np.expand_dims(non_spatial_obs, axis=1)).float())
        self.actions[step].copy_(action)
        self.rewards[step].copy_(torch.from_numpy(np.expand_dims(reward, 1)).float())
        self.masks[step].copy_(mask)
        self.action_masks[step+1].copy_(torch.from_numpy(action_masks))

    def compute_returns(self, next_value, gamma):
        self.returns[-1] = next_value
        for step in reversed(range(self.rewards.shape[0])):
            self.returns[step] = self.returns[step + 1] * gamma * self.masks[step] + self.rewards[step]


def worker(remote, parent_remote, env: BotBowlWrapper, worker_id):

    parent_remote.close()

    steps = 0
    tds = 0
    tds_opp = 0

    ScriptedBot.register_bot()
    next_opp = botbowl.make_bot(ScriptedBot.BOT_ID)

    #next_opp = botbowl.make_bot('random')

    while True:
        command, data = remote.recv()
        if command == 'step':
            steps += 1
            action = data
            (spatial_obs, non_spatial_obs, action_mask), reward, done, info = env.step(action)

            game = env.game
            tds_scored = game.state.home_team.state.score - tds
            tds_opp_scored = game.state.away_team.state.score - tds_opp
            tds = game.state.home_team.state.score
            tds_opp = game.state.away_team.state.score

            if done or steps >= reset_steps:
                # If we get stuck or something - reset the environment
                if steps >= reset_steps:
                    print("Max. number of steps exceeded! Consider increasing the number.")
                done = True
                env.root_env.away_agent = next_opp
                spatial_obs, non_spatial_obs, action_mask = env.reset()
                steps = 0
                tds = 0
                tds_opp = 0
            remote.send((spatial_obs, non_spatial_obs, action_mask, reward, tds_scored, tds_opp_scored, done))

        elif command == 'reset':
            steps = 0
            tds = 0
            tds_opp = 0
            env.root_env.away_agent = next_opp
            spatial_obs, non_spatial_obs, action_mask = env.reset()
            remote.send((spatial_obs, non_spatial_obs, action_mask, 0.0, 0, 0, False))

        elif command == 'swap':
            next_opp = data
        elif command == 'close':
            break


class VecEnv:
    def __init__(self, envs):
        """
        envs: list of botbowl environments to run in subprocesses
        """
        self.closed = False
        nenvs = len(envs)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])

        self.ps = [Process(target=worker, args=(work_remote, remote, env, envs.index(env)))
                   for (work_remote, remote, env) in zip(self.work_remotes, self.remotes, envs)]

        for p in self.ps:
            p.daemon = True  # If the main process crashes, we should not cause things to hang
            p.start()
        for remote in self.work_remotes:
            remote.close()

    def step(self, actions: Iterable[int]) -> Tuple[np.ndarray, ...]:
        """
        Takes one step in each environment, returns the results as stacked numpy arrays
        """
        for remote, action in zip(self.remotes, actions):
            remote.send(('step', action))
        results = [remote.recv() for remote in self.remotes]
        return tuple(map(np.stack, zip(*results)))

    def reset(self):
        for remote in self.remotes:
            remote.send(('reset', None))
        results = [remote.recv() for remote in self.remotes]
        return tuple(map(np.stack, zip(*results)))

    def swap(self, agent):
        for remote in self.remotes:
            remote.send(('swap', agent))

    def close(self):
        if self.closed:
            return

        for remote in self.remotes:
            remote.send(('close', None))
        for p in self.ps:
            p.join()
        self.closed = True

    @property
    def num_envs(self):
        return len(self.remotes)


def main():
    envs = VecEnv([make_env() for _ in range(num_processes)])

    env = make_env()
    spat_obs, non_spat_obs, action_mask = env.reset()
    spatial_obs_space = spat_obs.shape
    non_spatial_obs_space = non_spat_obs.shape[0]
    action_space = len(action_mask)
    del env, non_spat_obs, action_mask  # remove from scope to avoid confusion further down

    # MODEL
    ac_agent = MimicBot(spatial_obs_space,
                         non_spatial_obs_space)

    ac_agent.to(device)
    print(ac_agent.load_state_dict(torch.load('models/mimicbot.pt', map_location=device)))

    loss_function = nn.NLLLoss()

    # OPTIMIZER
    optimizer = optim.RAdam(ac_agent.parameters(), learning_rate)

    train_dataset, _ = get_scripted_dataset(training_percentage=1)
    dataloader_train = get_dataloader(train_dataset, batch_size=5, num_workers=2)
    dataloader_train_iter = iter(dataloader_train)

    # MEMORY STORE
    memory = Memory(steps_per_update, num_processes, spatial_obs_space, (1, non_spatial_obs_space), action_space)

    # Variables for storing stats
    all_updates = 0
    all_episodes = 0
    all_steps = 0
    episodes = 0
    proc_rewards = np.zeros(num_processes)
    proc_tds = np.zeros(num_processes)
    proc_tds_opp = np.zeros(num_processes)
    episode_rewards = []
    episode_tds = []
    episode_tds_opp = []
    wins = []
    value_losses = []
    policy_losses = []
    log_updates = []
    log_episode = []
    log_steps = []
    log_win_rate = []
    log_td_rate = []
    log_td_rate_opp = []
    log_mean_reward = []

    # self-play
    selfplay_next_save = selfplay_save_steps
    selfplay_next_swap = selfplay_swap_steps
    selfplay_models = 0

    if selfplay:
        model_name = f"{exp_id}_selfplay_0.nn"
        model_path = os.path.join(model_dir, model_name)
        torch.save(ac_agent, model_path)
        self_play_agent = make_agent_from_model(name=model_name, filename=model_path)
        envs.swap(self_play_agent)
        selfplay_models += 1

    # Reset environments
    spatial_obs, non_spatial_obs, action_masks, _, _, _, _ = map(torch.from_numpy, envs.reset())

    # Add first obs to memory
    non_spatial_obs = torch.unsqueeze(non_spatial_obs, dim=1)
    memory.spatial_obs[0].copy_(spatial_obs)
    memory.non_spatial_obs[0].copy_(non_spatial_obs)
    memory.action_masks[0].copy_(action_masks)

    while all_steps < num_steps:
        start = time.time()
        for step in range(steps_per_update):

            _, actions = ac_agent.act(
                Variable(memory.spatial_obs[step]),
                Variable(memory.non_spatial_obs[step]),
                Variable(memory.action_masks[step]))


            action_objects = (action[0] for action in actions.numpy())

            spatial_obs, non_spatial_obs, action_masks, shaped_reward, tds_scored, tds_opp_scored, done = envs.step(action_objects)

            proc_rewards += shaped_reward
            proc_tds += tds_scored
            proc_tds_opp += tds_opp_scored
            episodes += done.sum()

            # If done then clean the history of observations.
            for i in range(num_processes):
                if done[i]:
                    if proc_tds[i] > proc_tds_opp[i]:  # Win
                        wins.append(1)
                    elif proc_tds[i] < proc_tds_opp[i]:  # Loss
                        wins.append(0)
                    else:  # Draw
                        wins.append(0.5)

                    episode_rewards.append(proc_rewards[i])
                    episode_tds.append(proc_tds[i])
                    episode_tds_opp.append(proc_tds_opp[i])
                    proc_rewards[i] = 0
                    proc_tds[i] = 0
                    proc_tds_opp[i] = 0

            # insert the step taken into memory
            masks = torch.FloatTensor([[0.0] if done_ else [1.0] for done_ in done])

            memory.insert(step, spatial_obs, non_spatial_obs, actions.data, shaped_reward, masks, action_masks)
        print('rl took', round(time.time()-start, 4))
        # -- TRAINING -- #

        # bootstrap next value
        next_value = ac_agent(Variable(memory.spatial_obs[-1], requires_grad=False), Variable(memory.non_spatial_obs[-1], requires_grad=False))[0].data

        # Compute returns
        memory.compute_returns(next_value, gamma)

        spatial = Variable(memory.spatial_obs[:-1])
        spatial = spatial.view(-1, *spatial_obs_space)
        non_spatial = Variable(memory.non_spatial_obs[:-1])
        non_spatial = non_spatial.view(-1, non_spatial.shape[-1])

        actions = Variable(torch.LongTensor(memory.actions.view(-1, 1)))
        actions_mask = Variable(memory.action_masks[:-1])
        actions_mask = actions_mask.view(-1, action_space)

        # Evaluate the actions taken
        action_log_probs, values, dist_entropy = ac_agent.evaluate_actions(spatial, non_spatial, actions, actions_mask)

        #print(values)

        values = values.view(steps_per_update, num_processes, 1)
        action_log_probs = action_log_probs.view(steps_per_update, num_processes, 1)

        advantages = Variable(memory.returns[:-1]) - values
        value_loss = advantages.pow(2).mean()
        #value_losses.append(value_loss)

        # Compute loss
        action_loss = -(Variable(advantages.data) * action_log_probs).mean()
        #policy_losses.append(action_loss)

        optimizer.zero_grad()

        total_loss = (value_loss * value_loss_coef + action_loss - dist_entropy * entropy_coef)
        total_loss.backward()

        nn.utils.clip_grad_norm_(ac_agent.parameters(), max_grad_norm)

        optimizer.step()

        memory.non_spatial_obs[0].copy_(memory.non_spatial_obs[-1])
        memory.spatial_obs[0].copy_(memory.spatial_obs[-1])
        memory.action_masks[0].copy_(memory.action_masks[-1])

        # Updates
        all_updates += 1
        print(all_updates, end='\r')
        # Episodes
        all_episodes += episodes
        episodes = 0
        # Steps
        all_steps += num_processes * steps_per_update

        # Self-play save
        if selfplay and all_steps >= selfplay_next_save:
            selfplay_next_save = max(all_steps+1, selfplay_next_save+selfplay_save_steps)
            model_name = f"{exp_id}_selfplay_{selfplay_models}.nn"
            model_path = os.path.join(model_dir, model_name)
            print(f"Saving {model_path}")
            torch.save(ac_agent, model_path)
            selfplay_models += 1

        # Self-play swap
        if selfplay and all_steps >= selfplay_next_swap:
            selfplay_next_swap = max(all_steps + 1, selfplay_next_swap+selfplay_swap_steps)
            lower = max(0, selfplay_models-1-(selfplay_window-1))
            i = random.randint(lower, selfplay_models-1)
            model_name = f"{exp_id}_selfplay_{i}.nn"
            model_path = os.path.join(model_dir, model_name)
            print(f"Swapping opponent to {model_path}")
            envs.swap(make_agent_from_model(name=model_name, filename=model_path))

        # ============================================================
        # === Behavior Cloning
        # ============================================================
        for bc_step in range(C_BC):
            # get one batch from the dataset
            try:
                spatial_obs, non_spatial_obs, actions = next(dataloader_train_iter)
            except StopIteration:  # if the iterator is empty, restart
                dataloader_train_iter = iter(dataloader_train)
                spatial_obs, non_spatial_obs, actions = next(dataloader_train_iter)

            spatial_obs = spatial_obs.to(device)
            non_spatial_obs = non_spatial_obs.to(device)
            actions = actions.flatten().to(device)

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            _, action_log_probs, = ac_agent.get_action_log_probs(spatial_obs, non_spatial_obs)
            loss = loss_function(action_log_probs, actions)
            loss.backward()
            optimizer.step()

            train_loss = loss.item()

            all_steps += batch_size

        # Logging
        if len(episode_rewards) >= num_processes:
            td_rate = np.mean(episode_tds)
            td_rate_opp = np.mean(episode_tds_opp)
            episode_tds.clear()
            episode_tds_opp.clear()
            mean_reward = np.mean(episode_rewards)
            episode_rewards.clear()
            win_rate = np.mean(wins)
            wins.clear()

            log_updates.append(all_updates)
            log_episode.append(all_episodes)
            log_steps.append(all_steps)
            log_win_rate.append(win_rate)
            log_td_rate.append(td_rate)
            log_td_rate_opp.append(td_rate_opp)
            log_mean_reward.append(mean_reward)

            log = "Updates: {}, Episodes: {}, Timesteps: {}, Win rate: {:.2f}, TD rate: {:.2f}, TD rate opp: {:.2f}, Mean reward: {:.3f}" \
                .format(all_updates, all_episodes, all_steps, win_rate, td_rate, td_rate_opp, mean_reward)

            log_to_file = "{}, {}, {}, {}, {}, {}\n" \
                .format(all_updates, all_episodes, all_steps, win_rate, td_rate, td_rate_opp, mean_reward)

            # Save to files
            log_path = os.path.join(log_dir, f"{exp_id}.dat")
            print(f"Save log to {log_path}")
            with open(log_path, "a") as myfile:
                myfile.write(log_to_file)

            print(log)

            episodes = 0
            value_losses.clear()
            policy_losses.clear()

            # # Save model
            model_name = f"{exp_id}.nn"
            model_path = os.path.join(model_dir, model_name)
            torch.save(ac_agent.state_dict(), model_path)

            if all_updates % log_interval == 0:
                # plot
                n = 3
                fig, axs = plt.subplots(1, n, figsize=(4*n, 5))
                axs[0].ticklabel_format(axis="x", style="sci", scilimits=(0,0))
                axs[0].plot(log_steps, log_mean_reward)
                axs[0].set_title('Reward')
                #axs[0].set_ylim(bottom=0.0)
                axs[0].set_xlim(left=0)
                axs[1].ticklabel_format(axis="x", style="sci", scilimits=(0,0))
                axs[1].plot(log_steps, log_td_rate, label="Learner")
                axs[1].set_title('TD/Episode')
                axs[1].set_ylim(bottom=0.0)
                axs[1].set_xlim(left=0)
                if selfplay:
                    axs[1].ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
                    axs[1].plot(log_steps, log_td_rate_opp, color="red", label="Opponent")
                axs[2].ticklabel_format(axis="x", style="sci", scilimits=(0,0))
                axs[2].plot(log_steps, log_win_rate)
                axs[2].set_title('Win rate')
                axs[2].set_yticks(np.arange(0, 1.001, step=0.1))
                axs[2].set_xlim(left=0)

                fig.tight_layout()
                plot_name = f"{exp_id}_{'_selfplay' if selfplay else ''}.png"
                plot_path = os.path.join(plot_dir, plot_name)
                fig.savefig(plot_path)
                plt.close('all')

    model_name = f"{exp_id}.nn"
    model_path = os.path.join(model_dir, model_name)
    torch.save(ac_agent.state_dict(), model_path)
    envs.close()


if __name__ == "__main__":
    main()
