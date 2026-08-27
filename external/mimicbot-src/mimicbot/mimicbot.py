import numpy as np

import torch
from torch import nn
from torch.nn import functional as F

import botbowl
from botbowl.ai.env import EnvConf

DEFAULT_MODEL_PATH = 'models/mimicbot.pt'

DEFAULT_NUM_HIDDEN_NODES = 1024
DEFAULT_CNN_KERNEL_CHANNELS = [128, 64, 17]

# See env.py: EnvConf.simple_action_types
# 20 simple actions + 4 formations for a 11 player game
NUM_NON_SPACIAL_ACTIONS = 24

class MimicBot(nn.Module):
    def __init__(self, spatial_shape, non_spatial_inputs, hidden_nodes=DEFAULT_NUM_HIDDEN_NODES, kernels=DEFAULT_CNN_KERNEL_CHANNELS):
        super().__init__()

        # Spatial input stream
        self.conv_init = nn.Conv2d(in_channels=spatial_shape[0], out_channels=kernels[0], kernel_size=3, stride=1, padding='same')
        self.r0 = ResidualBlock()
        self.r1 = ResidualBlock()
        self.r2 = ResidualBlock()
        self.r3 = ResidualBlock()
 
        self.ac0 = AttentionConvolution(spatial_shape[0] + kernels[0], kernels[1])
        self.ac1 = AttentionConvolution(kernels[1], kernels[1])
        self.ac2 = AttentionConvolution(kernels[1], kernels[2])
 
        # Non-spatial input stream
        self.linear_h0 = nn.Linear(non_spatial_inputs, hidden_nodes)
        self.linear_h1 = nn.Linear(hidden_nodes, hidden_nodes)
        self.linear_h2 = nn.Linear(hidden_nodes, hidden_nodes)
        self.linear_h3 = nn.Linear(hidden_nodes, hidden_nodes)
 
        fc_size = kernels[0] * spatial_shape[1] * spatial_shape[2] + hidden_nodes
        self.linear_h4 = nn.Linear(fc_size, hidden_nodes)
        self.linear_h5 = nn.Linear(hidden_nodes, hidden_nodes)
        self.linear_h6 = nn.Linear(hidden_nodes, hidden_nodes)
        self.linear_h7 = nn.Linear(hidden_nodes, hidden_nodes)
 
        # Linear attention layers
        self.linear_a0 = nn.Linear(hidden_nodes, kernels[1])
        self.linear_a1 = nn.Linear(hidden_nodes, kernels[1])
        self.linear_a2 = nn.Linear(hidden_nodes, kernels[2])
 
        # Non-spatial Actor
        self.linear_ha = nn.Linear(hidden_nodes, NUM_NON_SPACIAL_ACTIONS)
 
        # The outputs
        self.critic = nn.Linear(hidden_nodes, 1)
 
        self.reset_parameters()
 
    def forward(self, spatial_input, non_spatial_input):
        """
        The forward functions defines how the data flows through the graph (layers)
        """
        # Add a batch dimension for single inputs
        if len(spatial_input.shape) == 3:
            spatial_input = torch.reshape(spatial_input, (1, 44, 17, 28))
        if len(non_spatial_input) == 1:
            non_spatial_input = torch.reshape(non_spatial_input, (1, 115))
        c_init_out = self.conv_init(spatial_input)
        r0_out = self.r0(c_init_out)
        r1_out = self.r1(r0_out)
        r2_out = self.r2(r1_out)
        r3_out = self.r3(r2_out)
 
        # Concatenate spatial input with residual blocks stream
        spatial_concatenated = torch.cat((spatial_input, r3_out), dim=1)  # is this right??
       
        # Non-Spatial input through linear stream
        h0_out = self.linear_h0(non_spatial_input)    # h0
        h0_out = F.leaky_relu(h0_out)
        h1_out = self.linear_h1(h0_out)    # h1
        h1_out = F.leaky_relu(h1_out)
        h2_out = self.linear_h2(h1_out)    # h2
        h2_out = F.leaky_relu(h2_out)
        h3_out = self.linear_h3(h2_out)    # h3
        h3_out = F.leaky_relu(h3_out)
 
        # Concatenate the input streams
        flatten_r3_out = r3_out.flatten(start_dim=1)
        flatten_h3_out = h3_out.flatten(start_dim=1)
        concatenated = torch.cat((flatten_r3_out, flatten_h3_out), dim=1)
 
        # Flatten & concatenate linear stream
        h4_out = self.linear_h4(concatenated)    # h4
        h4_out = F.leaky_relu(h4_out)
        h5_out = self.linear_h5(h4_out)   # h5
        h5_out = F.leaky_relu(h5_out)
        h6_out = self.linear_h6(h5_out)   # h6
        h6_out = F.leaky_relu(h6_out)
        h7_out = self.linear_h7(h6_out)   # h7
        h7_out = F.leaky_relu(h7_out)
 
        # Convolutions with Channel Attention
        a0_out = self.linear_a0(h7_out)  
        a0_out = F.leaky_relu(a0_out)   # a0
 
        ac0_out = self.ac0(spatial_concatenated, a0_out) #AC0 output
 
        a1_out = self.linear_a1(h7_out)
        a1_out = F.leaky_relu(a1_out)
 
        ac1_out = self.ac1(ac0_out, a1_out)   # AC1 output
 
        a2_out = self.linear_a2(h7_out)
        a2_out = F.leaky_relu(a2_out)
 
        ac2_out = self.ac2(ac1_out, a2_out)   # AC2 output
       
        # Output streams
        value = self.critic(h7_out)
 
        ha_out = self.linear_ha(h7_out)
 
        flatten_ac2_out = ac2_out.flatten(start_dim=1)
        flatten_ha_out = ha_out.flatten(start_dim=1)
        concatenated = torch.cat((flatten_ac2_out, flatten_ha_out), dim=1)
 
        return value, concatenated # critic, actor

    def reset_parameters(self):
        linear_gain = nn.init.calculate_gain('linear')
        leaky_relu_gain = nn.init.calculate_gain('leaky_relu')
        self.conv_init.weight.data.mul_(leaky_relu_gain)
        self.r0.reset_parameters()
        self.r1.reset_parameters()
        self.r2.reset_parameters()
        self.r3.reset_parameters()

        self.linear_h0.weight.data.mul_(leaky_relu_gain)
        self.linear_h1.weight.data.mul_(leaky_relu_gain)
        self.linear_h2.weight.data.mul_(leaky_relu_gain)
        self.linear_h3.weight.data.mul_(leaky_relu_gain)
        self.linear_h4.weight.data.mul_(leaky_relu_gain)
        self.linear_h5.weight.data.mul_(leaky_relu_gain)
        self.linear_h6.weight.data.mul_(leaky_relu_gain)
        self.linear_h7.weight.data.mul_(leaky_relu_gain)

        self.linear_a0.weight.data.mul_(leaky_relu_gain)
        self.linear_a1.weight.data.mul_(leaky_relu_gain)
        self.linear_a2.weight.data.mul_(leaky_relu_gain)

        self.ac0.reset_parameters()
        self.ac1.reset_parameters()
        self.ac2.reset_parameters()

        self.linear_ha.weight.data.mul_(linear_gain)
 
        self.critic.weight.data.mul_(linear_gain)
 
    def act(self, spatial_inputs, non_spatial_input, action_mask):
        values, action_probs = self.get_action_probs(spatial_inputs, non_spatial_input, action_mask)
        actions = action_probs.multinomial(1)
        return values, actions
 
    def evaluate_actions(self, spatial_inputs, non_spatial_input, actions, actions_mask):
        value, policy = self(spatial_inputs, non_spatial_input)
        # actions_mask = actions_mask.view(-1, 1, actions_mask.shape[2]).squeeze().bool()
        policy[~actions_mask] = float('-inf')
        log_probs = F.log_softmax(policy, dim=1).to(next(self.parameters()).device)
        probs = F.softmax(policy, dim=1)
        action_log_probs = log_probs.gather(1, actions)
        log_probs = torch.where(log_probs[None, :] == float('-inf'), torch.tensor(0.).to(next(self.parameters()).device), log_probs)
        dist_entropy = -(log_probs * probs).sum(-1).mean()
        return action_log_probs, value, dist_entropy
 
    def get_action_probs(self, spatial_input, non_spatial_input, action_mask):
        values, actions = self(spatial_input, non_spatial_input)
        # Masking step: Inspired by: http://juditacs.github.io/2018/12/27/masked-attention.html
        if action_mask is not None:
            if len(action_mask.shape) == 1:
                action_mask = torch.reshape(action_mask, (1, -1))
            actions[~action_mask] = float('-inf')
        action_probs = F.softmax(actions, dim=1)
        return values, action_probs
 
    def get_action_log_probs(self, spatial_input, non_spatial_input, action_mask=None):
        values, actions = self(spatial_input, non_spatial_input)
        # Masking step: Inspired by: http://juditacs.github.io/2018/12/27/masked-attention.html
        if action_mask is not None:
            actions[~action_mask] = float('-inf')
        log_probs = F.log_softmax(actions, dim=1)
        return values, log_probs

class ResidualBlock(nn.Module):
    def __init__(self, in_channels=128, out_channels=128):
        super().__init__()
        self.conv0 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same')
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same')
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same')
 
    def forward(self, x):
        identity = x
        x = self.conv0(x)
        x = F.leaky_relu(x)
        x = self.conv1(x)
        x = F.leaky_relu(x)
        x = self.conv2(x)
        x = F.leaky_relu(x)
 
        x += identity
        return x
 
    def reset_parameters(self):
        leaky_relu_gain = nn.init.calculate_gain('leaky_relu')
        self.conv0.weight.data.mul_(leaky_relu_gain)
        self.conv1.weight.data.mul_(leaky_relu_gain)
        self.conv2.weight.data.mul_(leaky_relu_gain)
 
class AttentionConvolution(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding='same')
 
    def forward(self, spatial_input, attention):
        x = self.conv(spatial_input)
        sigmoid = torch.sigmoid(attention)
        sigmoid = sigmoid.view(sigmoid.size()[0], sigmoid.size()[1], 1, 1)
        x = torch.multiply(x, sigmoid)
        return x

    def reset_parameters(self):
        sigmoid_gain = nn.init.calculate_gain('sigmoid')
        self.conv.weight.data.mul_(sigmoid_gain)


class MimicBotAgent(botbowl.Agent):
    '''
    A botbowl agent wrapper for MimicBot to be used in playouts.
    '''

    BOT_ID = 'mimicbot'

    def __init__(self, name='MimicBot', env_conf: EnvConf=EnvConf(size=11, pathfinding=True), model_path=DEFAULT_MODEL_PATH):
        super().__init__(name)

        self.action_queue = []

        self.env = botbowl.BotBowlEnv(env_conf)
        self.env.reset()
        
        spatial_obs, non_spatial_obs, action_mask = self.env.get_state()
        spatial_shape = spatial_obs.shape
        num_non_spatial = non_spatial_obs.shape[0]
        num_actions = len(action_mask)

        self.model = MimicBot(spatial_shape, num_non_spatial)
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval() # activate evaluation mode
        self.model.to(self.device)

    def new_game(self, game, team):
        '''
        Called when creating a new game.
        '''
        self.own_team = team
        self.opp_team = game.get_opp_team(team)
        self.is_home = team == game.state.home_team

    def act(self, game):
        '''
        Called for every game step in order to determine the action to take.
        '''
        if len(self.action_queue) > 0:
            return self.action_queue.pop(0)

        self.env.game = game
        spatial_obs, non_spatial_obs, action_mask = self.env.get_state()
        spatial_obs = torch.from_numpy(np.stack(spatial_obs)[np.newaxis]).float().to(self.device)
        non_spatial_obs = torch.from_numpy(np.stack(non_spatial_obs)[np.newaxis]).float().to(self.device)
        action_mask = torch.tensor(action_mask, dtype=torch.bool).to(self.device)

        _, actions = self.model.act(spatial_obs, non_spatial_obs, action_mask)
        # Create action from output
        action_idx = actions[0]
        
        action_objects = self.env._compute_action(action_idx.cpu().numpy()[0], flip=not self.is_home)
 
        # Return action to the framework
        self.action_queue = action_objects
        return self.action_queue.pop(0)

    def end_game(self, game):
        '''
        Called when the game ends.
        '''
        winner = game.get_winning_team()
        if winner is None:
            print("It's a draw")
        elif winner == self.own_team:
            print(f'I ({self.name}) won.')
            print(self.own_team.state.score, '-', self.opp_team.state.score)
        else:
            print(f'I ({self.name}) lost.')
            print(self.own_team.state.score, '-', self.opp_team.state.score)

    @staticmethod
    def register_bot(path=DEFAULT_MODEL_PATH):
        """
        Adds the bot to the registered bots if not already done.
        """
        if MimicBotAgent.BOT_ID.lower() not in botbowl.list_bots():
            botbowl.register_bot(MimicBotAgent.BOT_ID, lambda name: MimicBotAgent(name=name, model_path=path))
