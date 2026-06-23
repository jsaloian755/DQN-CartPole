import random
import copy
from collections import deque

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


# the replay buffer stores past experiences so DQN can learn from them later
# learning from random replay samples reduces correlation between steps, making training more stable
class ReplayBuffer:
    def __init__(self, capacity):
        # deque automatically removes oldest items when the buffer is full.
        self.buffer = deque(maxlen=capacity)

    # helper to add to buffer
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    # helper to sample a batch of experiences from the buffer
    def sample(self, batch_size):

        # sample batch at random
        batch = random.sample(self.buffer, batch_size)

        # store each replay experience component in array for training
        states, actions, rewards, next_states, dones = zip(* batch)

        # return as numpy arrays
        return (np.array(states, dtype=np.float32), np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32), np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),)

    def __len__(self):
        return len(self.buffer)


# the DQN network approximates the Q-value function
# it takes a state as input and returns one Q-value for each possible action
# the network learns to predict how good each action is from the current state
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()

        # create the neural network structure
        self.network = nn.Sequential(
            # input layer
            nn.Linear(state_size, 64),
            nn.ReLU(),
            # hidden layer
            nn.Linear(64, 64),
            nn.ReLU(),
            # output layer
            nn.Linear(64, action_size),
        )

    # helper to run forward pass through network (outputs Q-values for each action)
    def forward(self, x):
        return self.network(x)
    

# helper function to select action using exploration vs exploitation approach.
def select_action(state, expl_prob):
    # choose random action if under exploration probability
    if random.random() < expl_prob:
        return env.action_space.sample()

    # otherwise use exploitation
    state_tensor = torch.from_numpy(state).unsqueeze(0)

    # disable gradient calculation since not necessary
    with torch.no_grad():
        q_values = policy_net(state_tensor)

    # return action with largest Q-value
    return torch.argmax(q_values, dim=1).item()


# perform optimization step using batch from replay memory.
def optimize_model():
    if len(memory) < BATCH_SIZE:
        return

    states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)

    states = torch.from_numpy(states)
    actions = torch.from_numpy(actions).unsqueeze(1)
    rewards = torch.from_numpy(rewards)
    next_states = torch.from_numpy(next_states)
    dones = torch.from_numpy(dones)

    # compute Q-values for current states
    q_values = policy_net(states)

    # get predicted Q-values for actions from sampled transitions
    state_action_values = q_values.gather(1, actions).squeeze(1)

    # disable gradient calculation and compute target Q-values
    with torch.no_grad():
        next_q_values = target_net(next_states)
        max_next_q_values = next_q_values.max(1)[0]
        target_values = rewards + DISC_FACTOR * (1 - dones) * max_next_q_values

    # calculate loss between predicted and target Q-values
    loss = F.mse_loss(state_action_values, target_values)

    # clear gradients
    optimizer.zero_grad()

    # backpropagate loss to compute gradients for network weights
    loss.backward()

    # update network weights
    optimizer.step()


# helper function to evaluate the current policy over a number of episodes
# ignores exploration and focuses on exploiting the best learned policy
def evaluate_policy(network, eval_env, episodes):
    # set network to eval mode
    network.eval()

    # accumulate rewards for each episode
    rewards = []

    # iterate through episodes
    for _ in range(episodes):
        # reset environment and get initial state
        state, _ = eval_env.reset()
        done = False
        total_reward = 0.0

        # run episode until done
        while not done:

            # convert state to tensor for network input
            state_tensor = torch.from_numpy(state).unsqueeze(0)

            # disable gradient calculation since not necessary for evaluation
            with torch.no_grad():
                q_values = network(state_tensor)

            # select action with best Q-value (exploitation)
            action = torch.argmax(q_values, dim=1).item()

            # take action then observe next state and reward
            next_state, reward, terminated, truncated, _ = eval_env.step(action)

            # store whether episode is done
            done = terminated or truncated

            # move agent to next state and accumulate reward
            state = next_state
            total_reward += reward

        rewards.append(total_reward)

    # set network back to training mode
    network.train()

    # return average reward
    return np.mean(rewards)


# main method
if __name__ == "__main__":
    # define hyperparameters
    DISC_FACTOR = 0.99
    LEARNING_RATE = 0.001
    EPISODES = 500

    # episodes between target network updates
    TARGET_UPDATE = 10

    # number of transitions sampled per training step
    BATCH_SIZE = 64

    # number of transitions to store in replay buffer
    BUFFER_SIZE = 10000

    # start with full exploration and decay over time to a minimum value.
    EXPL_START = 1.0
    EXPL_MIN = 0.01
    EXPL_DECAY = 0.99

    # create cartpole environment and en environment for evaluation
    env = gym.make("CartPole-v1")
    eval_env = gym.make("CartPole-v1")

    # get the 4 state features (cart position, cart velocity, pole angle, pole angular velocity)
    state_size = env.observation_space.shape[0]

    # get the 2 actions (move left, move right)
    action_size = env.action_space.n

    print("State Size:", state_size)
    print("Action Size:", action_size)

    # create policy and target networks using DQN class
    policy_net = DQN(state_size, action_size)
    target_net = DQN(state_size, action_size)

    # copy weights from policy network to target network
    target_net.load_state_dict(policy_net.state_dict())

    # set to target network to eval mode since it is not used for training
    target_net.eval()

    # create adam optimizer for training the policy network
    optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)

    # create replay buffer for experience replay
    memory = ReplayBuffer(BUFFER_SIZE)

    # initialize exploration probability
    expl_prob = EXPL_START

    # accumulate episode rewards for plotting
    ep_rew = []

    # track best reward
    best_avg_reward = 0.0
    best_policy = None

    # iterate through episodes for training
    for episode in range(1, EPISODES + 1):
        # reset environment with a fresh state
        state, _ = env.reset()

        total_reward = 0.0
        done = False

        # run episode until done
        while not done:
            # choose action
            action = select_action(state, expl_prob)

            # take action, observe next state, and get reward
            next_state, reward, terminated, truncated, _ = env.step(action)

            # store whether episode is done
            done = terminated or truncated

            # add transition to replay buffer
            memory.push(state, action, reward, next_state, done)

            # move agent to next state and accumulate reward.
            state = next_state
            total_reward += reward

            # learn from batch of past transitions.
            optimize_model()

        # reduce exploration probability between episodes
        expl_prob = max(EXPL_MIN, expl_prob * EXPL_DECAY)

        # add total reward to reward list
        ep_rew.append(total_reward)

        # periodically copy policy network weights to target network.
        if episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # print status every 10 episodes and evaluate the best policy in the eval environment
        if episode % 10 == 0:
            avg_reward = np.mean(ep_rew[-10:])

            # print episode info
            print(f"Episode {episode:03d} | Reward: {total_reward:.1f} | "
                f"Avg10: {avg_reward:.2f} | Expl_Prob: {expl_prob:.3f}")

            # evaluate current policy in eval environment
            current_avg_reward = evaluate_policy(policy_net, eval_env, episodes=5)

            # if current policy is best seen so far, save learned weights/policy
            if current_avg_reward > best_avg_reward:
                best_avg_reward = current_avg_reward
                best_policy = copy.deepcopy(policy_net.state_dict())

            # print average reward of policy using only exploitation in eval environment
            print(f"\t    | Eval Avg Reward: {current_avg_reward:.2f}")

    # load best model weights for evaluation
    if best_policy is not None:
        policy_net.load_state_dict(best_policy)


    # evaluate the best policy over 10 episodes
    eval_rewards = []

    print("\n\nEvaluating best policy...\n")

    for episode in range(10):

        state, _ = env.reset()

        done = False
        total_reward = 0

        while not done:

            state_tensor = torch.from_numpy(state).unsqueeze(0)

            with torch.no_grad():
                q_values = policy_net(state_tensor)

            action = torch.argmax(q_values, dim=1).item()

            next_state, reward, terminated, truncated, _ = env.step(action)

            done = terminated or truncated

            state = next_state
            total_reward += reward

        eval_rewards.append(total_reward)

        print(f"Eval Episode {episode + 1} Reward: {total_reward}")

    print(f"\nAverage Eval Reward: {np.mean(eval_rewards):.2f}")

    env.close()

    # plot total rewards per episode for training visualization
    plt.plot(ep_rew)
    plt.title("DQN Training Rewards")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.show()

    