# import argparse
# from torch.distributed.tensor._ops import new_factory_strategy
# import itertools
# import flappy_bird_gymnasium
# import gymnasium as gym
# import torch
# import torch.nn as nn
# import torch.optim as optim
# import yaml
# import random
# from dqn import DQN
# from experience_replay import Replay_Memory  # used while training
# import itertools # we want to train our model indefin
# import argparse
# import os



# # checking for gpu in mac 
# if torch.backends.mps.is_available():
#     device = "mps"
# elif torch.cuda.is_available():# checking for gpu in nvidia 
#     device = "cuda"
# else:
#     device = "cpu" # default use cpu 

# print(device)
# RUNS_DIR = "runs" 
# os.makedirs(RUNS_DIR,exist_ok=True)

# class Agent():
#     def __init__(self,param_set):
#         self.param_set = param_set
#         with open("parameters.yaml","r") as f:
#             all_param_set = yaml.safe_load(f)
#             params = all_param_set[param_set]
        
#         self.alpha = params["alpha"]
#         self.gamma = params["gamma"]

#         self.epsilon_init = params["epsilon_init"]
#         self.epsilon_min = params["epsilon_min"]
#         self.epsilon_decay = params["epsilon_decay"]

#         self.replay_memory_size = params["replay_memory_size"]
#         self.mini_batch_size = params["mini_batch_size"]

#         self.network_sync_rate = params["network_sync_rate"]
#         self.reward_threshold = params["reward_threshold"]


#         # loss function
#         self.loss_fn = nn.MSELoss()
#         self.optimizer = None #  after on update
        
#         self.LOG_FILE = os.path.join(RUNS_DIR,f"{self.param_set}.log")
#         self.MODEL_FILE = os.path.join(RUNS_DIR,f"{self.param_set}.pt")

#     def run(self,is_training = True,render = False):

#         env = gym.make("FlappyBird-v0", render_mode="human" if render else None)
#         num_states = env.observation_space.shape[0] 
#         num_actions = env.action_space.n

#         # define the policy
#         policy_dqn = DQN(num_states,num_actions).to(device)
    

#         if is_training:
#             memory = Replay_Memory(self.replay_memory_size)
#             epsilon = self.epsilon_init
#             # create the target network
#             target_dqn = DQN(num_states ,num_actions).to(device)
#             # copy the weights
#             target_dqn.load_state_dict(policy_dqn.state_dict())

#             steps = 0
#             self.optimizer = optim.Adam(policy_dqn.parameters(),lr = self.alpha)
#             best_reward = float("-inf")
        
#         else :
#             # we are testing our model
#             policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
#             policy_dqn.eval()
            

#         for episode in itertools.count(): # indefinite running
#             state, _ = env.reset()

#             # converting state to tensor and moving it to device
#             state = torch.tensor(state, dtype = torch.float32,device = device)

#             episode_reward = 0
#             terminated = False
#             while (not terminated and episode_reward < self.reward_threshold) :

#                 if is_training and random.random() < epsilon:
#                     action = env.action_space.sample() # explore
#                     action = torch.tensor(action,dtype = torch.long,device=device)
#                 else :
#                     # there is no learning happening here
#                     with torch.no_grad():
#                         # dqn accept state in 2D
#                         action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()
#                         action = torch.tensor(action, dtype=torch.long, device=device)# exploit

#                 next_state,reward,terminated, _, info = env.step(action.item())
#                 next_state = torch.tensor(next_state, dtype = torch.float32,device = device)
#                 reward = torch.tensor(reward, dtype = torch.float32,device = device)

#                 if is_training : 
#                     # new experience in memory of dqn
#                     memory.append((state,action,next_state,reward,terminated))
#                     steps += 1
                
#                 state = next_state
#                 episode_reward += reward

#                 # Checking if the player is still alive
#                 # if terminated:
#                 #     break

#             # print(f"for episode = {episode+1} total rewards = {episode_reward} at epsilon: {epsilon}") epsilon define for training
#             if is_training:
#                 print(f"Episode {episode+1} | Reward: {episode_reward} | Epsilon: {epsilon:.4f}")
#             else:
#                 print(f"Episode {episode+1} | Reward: {episode_reward}")
            
#             if is_training :
#                 # epsilon decay after each episode
#                 epsilon = max(epsilon*self.epsilon_decay,self.epsilon_min)
#                 if episode_reward > best_reward :
#                     # we will save our model
#                     log_msg = f"best reward = {episode_reward} for episode = {episode+1}"
#                     with open(self.LOG_FILE,"a") as f :
#                         f.write(log_msg+"\n")

#                     torch.save(policy_dqn.state_dict(),self.MODEL_FILE)
#                     best_reward = episode_reward


#             if is_training and len(memory) > self.mini_batch_size :
#                 # get the sample
#                 mini_batch = memory.sample(self.mini_batch_size)

#                 # train our model :- 1.get experience 2. compute the traget Q_val 3. y pred calc 4. loss 5. backprop
#                 self.optimize(mini_batch,policy_dqn,target_dqn)

#                 # sync the network
#                 if steps > self.network_sync_rate:
#                     target_dqn.load_state_dict(policy_dqn.state_dict())
#                     steps = 0


#         # env.close() --> we want to manually stop the training of model

#     def optimize(self,mini_batch,policy_dqn,target_dqn):
#         # get the experience
#         # for state,action,next_state,reward,terminated in mini_batch:
#         #     if terminated:
#         #         target_q = reward
#         #     else :
#         #         with torch.no_grad():
#         #             target_q = reward + self.gamma * target_dqn(next_state.unsqueeze(0)).squeeze(0).max().item()
            
#         #     current_q = policy_dqn(state.unsqueeze(0)).squeeze(0)

#         #     # calc the loss 
#         #     loss = self.loss_fn(current_q,target_q)
#         #     # back prop
#         #     self.optimizer.zero_grad()
#         #     loss.backward()
#         #     self.optimizer.step()




#         # # to train faster train in batches
        
#         states,actions,next_states,rewards,terminations = zip(*mini_batch)

#         # convert the data into tensors
#         states = torch.stack(states).to(device)
#         actions = torch.stack(actions).to(device)
#         next_states = torch.stack(next_states).to(device)
#         rewards = torch.stack(rewards).to(device)
#         terminations = torch.tensor(terminations, dtype = torch.bool,device = device)

#         # calculate the target Q-values if terminated then target q = reward else target q = reward + gamma * max_q of next state
#         with torch.no_grad():
#             max_next_q = target_dqn(next_states).max(dim = 1)[0]
#             target_q = rewards + self.gamma * max_next_q * (~terminations)
        
#         # get the current q values
#         current_q = policy_dqn(states).gather(dim = 1,index = actions.unsqueeze(1)).squeeze(1)

#         # calculate the loss 
#         loss = self.loss_fn(current_q,target_q)
#         # back prop
#         self.optimizer.zero_grad()
#         loss.backward()
#         self.optimizer.step()

        


# if __name__ == "__main__":
#     # Parse the command Line inputs
#     parser = argparse.ArgumentParser(description='Train or test model.')
#     parser.add_argument('hyperparameters',help='')
#     parser.add_argument('--train',action='store_true',help='Training mode')
   
#     args = parser.parse_args()

#     dql = Agent(param_set = args.hyperparameters)
#     if args.train:
#         dql.run(is_training = True,render = False)
#     else:
#         dql.run(is_training = False,render = True)


# import os
# import random
# import itertools
# import yaml
# import gymnasium as gym
# import flappy_bird_gymnasium
# import torch
# import torch.nn as nn
# import torch.optim as optim
# from dqn import DQN
# from experience_replay import Replay_Memory  # used while training
# import argparse
# import matplotlib.pyplot as plt


# # checking for gpu in mac 
# if torch.backends.mps.is_available():
#     device = "mps"
# elif torch.cuda.is_available():# checking for gpu in nvidia 
#     device = "cuda"
# else:
#     device = "cpu" # default use cpu 

# print(device)
# RUNS_DIR = "runs" 
# os.makedirs(RUNS_DIR,exist_ok=True)

# class Agent():
#     def __init__(self,param_set):
#         self.param_set = param_set
#         with open("parameters.yaml","r") as f:
#             all_param_set = yaml.safe_load(f)
#             params = all_param_set[param_set]
        
#         self.alpha = params["alpha"]
#         self.gamma = params["gamma"]

#         self.epsilon_init = params["epsilon_init"]
#         self.epsilon_min = params["epsilon_min"]
#         self.epsilon_decay = params["epsilon_decay"]

#         self.replay_memory_size = params["replay_memory_size"]
#         self.mini_batch_size = params["mini_batch_size"]

#         self.network_sync_rate = params["network_sync_rate"]
#         self.reward_threshold = params["reward_threshold"]


#         # loss function
#         # self.loss_fn = nn.MSELoss()
#         # ✅ Huber loss — clips large gradients, more stable
#         self.loss_fn = nn.SmoothL1Loss()
        
#         self.optimizer = None #  after on update
        
#         self.LOG_FILE = os.path.join(RUNS_DIR,f"{self.param_set}.log")
#         self.MODEL_FILE = os.path.join(RUNS_DIR,f"{self.param_set}.pt")

#     def run(self,is_training = True,render = False):

#         env = gym.make("FlappyBird-v0", render_mode="human" if render else None)
#         num_states = env.observation_space.shape[0] 
#         num_actions = env.action_space.n

#         # define the policy
#         policy_dqn = DQN(num_states,num_actions).to(device)
    

#         if is_training:
#             memory = Replay_Memory(self.replay_memory_size)
#             epsilon = self.epsilon_init
#             # create the target network
#             target_dqn = DQN(num_states ,num_actions).to(device)
#             # copy the weights
#             target_dqn.load_state_dict(policy_dqn.state_dict())

#             steps = 0
#             self.optimizer = optim.Adam(policy_dqn.parameters(),lr = self.alpha)
#             best_reward = float("-inf")
#             reward_history = []
        
#         else :
#             # we are testing our model
#             policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
#             policy_dqn.eval()
            

#         for episode in itertools.count(): # indefinite running
#             state, _ = env.reset()

#             # converting state to tensor and moving it to device
#             state = torch.tensor(state, dtype = torch.float32,device = device)

#             episode_reward = 0
#             terminated = False
#             while (not terminated and episode_reward < self.reward_threshold) :
                
#                 if is_training and random.random() < epsilon:
#                     action = env.action_space.sample() # explore
#                     action = torch.tensor(action,dtype = torch.long,device=device)
#                 else :
#                     # there is no learning happening here
#                     with torch.no_grad():
#                         # dqn accept state in 2D
#                         action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax()
#                         action = torch.tensor(action, dtype=torch.long, device=device)# exploit

#                 next_state,reward,terminated, _, info = env.step(action.item())
#                 next_state = torch.tensor(next_state, dtype = torch.float32,device = device)
#                 reward = torch.tensor(reward, dtype = torch.float32,device = device)

#                 if is_training : 
#                     # new experience in memory of dqn
#                     memory.append((state,action,next_state,reward,terminated))
#                     steps += 1

#                     # train our model every step :- 1.get experience 2. compute the traget Q_val 3. y pred calc 4. loss 5. backprop
#                     if len(memory) > self.mini_batch_size:
#                         # get the sample
#                         mini_batch = memory.sample(self.mini_batch_size)
#                         self.optimize(mini_batch,policy_dqn,target_dqn)

#                         # sync the network
#                         if steps % self.network_sync_rate == 0:
#                             target_dqn.load_state_dict(policy_dqn.state_dict())
                
#                 state = next_state
#                 episode_reward += reward

#                 # Checking if the player is still alive
#                 # if terminated:
#                 #     break

#             # print(f"for episode = {episode+1} total rewards = {episode_reward} at epsilon: {epsilon}") epsilon define for training
#             if is_training:
#                 print(f"Episode {episode+1} | Reward: {episode_reward} | Epsilon: {epsilon:.4f}")
#             else:
#                 print(f"Episode {episode+1} | Reward: {episode_reward}")
            
#             if is_training :
#                 # epsilon decay after each episode
#                 epsilon = max(epsilon*self.epsilon_decay,self.epsilon_min)
#                  # track ALL episode rewards
#                 reward_history.append(episode_reward.item() if torch.is_tensor(episode_reward) else episode_reward)
                
#                 # plot every 100 episodes
#                 if episode % 100 == 0 and episode > 0:
#                     plt.figure()
#                     plt.plot(reward_history)
#                     plt.xlabel("Episode")
#                     plt.ylabel("Reward")
#                     plt.title(f"Training Progress — {len(reward_history)} episodes")
#                     plt.savefig(os.path.join(RUNS_DIR, f"{self.param_set}_reward_plot.png"))
#                     plt.close()
#                 if episode_reward > best_reward :
#                     log_msg = f"best reward = {episode_reward} for episode = {episode+1}"
#                     with open(self.LOG_FILE,"a") as f :
#                         f.write(log_msg+"\n")
#                     torch.save(policy_dqn.state_dict(),self.MODEL_FILE)
#                     best_reward = episode_reward

#             if not is_training:
#                 break


#         # env.close() --> we want to manually stop the training of model

#     def optimize(self,mini_batch,policy_dqn,target_dqn):
#         # get the experience
#         # for state,action,next_state,reward,terminated in mini_batch:
#         #     if terminated:
#         #         target_q = reward
#         #     else :
#         #         with torch.no_grad():
#         #             target_q = reward + self.gamma * target_dqn(next_state.unsqueeze(0)).squeeze(0).max().item()
            
#         #     current_q = policy_dqn(state.unsqueeze(0)).squeeze(0)

#         #     # calc the loss 
#         #     loss = self.loss_fn(current_q,target_q)
#         #     # back prop
#         #     self.optimizer.zero_grad()
#         #     loss.backward()
#         #     self.optimizer.step()




#         # # to train faster train in batches
        
#         states,actions,next_states,rewards,terminations = zip(*mini_batch)

#         # convert the data into tensors
#         states = torch.stack(states).to(device)
#         actions = torch.stack(actions).to(device)
#         next_states = torch.stack(next_states).to(device)
#         rewards = torch.stack(rewards).to(device)
#         terminations = torch.tensor(terminations, dtype = torch.bool,device = device)

#         # calculate the target Q-values if terminated then target q = reward else target q = reward + gamma * max_q of next state
#         with torch.no_grad():
#             max_next_q = target_dqn(next_states).max(dim = 1)[0]
#             target_q = rewards + self.gamma * max_next_q * (~terminations)
        
#         # get the current q values
#         current_q = policy_dqn(states).gather(dim = 1,index = actions.unsqueeze(1)).squeeze(1)

#         # calculate the loss 
#         loss = self.loss_fn(current_q,target_q)
#         # back prop
#         self.optimizer.zero_grad()
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(policy_dqn.parameters(), max_norm=1.0)  # add 
#         self.optimizer.step()

        


# if __name__ == "__main__":
#     # Parse the command Line inputs
#     parser = argparse.ArgumentParser(description='Train or test model.')
#     parser.add_argument('hyperparameters',help='')
#     parser.add_argument('--train',action='store_true',help='Training mode')
   
#     args = parser.parse_args()

#     dql = Agent(param_set = args.hyperparameters)
#     if args.train:
#         dql.run(is_training = True,render = False)
#     else:
#         dql.run(is_training = False,render = True)







import flappy_bird_gymnasium
import gymnasium as gym
from dqn import DQN
from experience_replay import ReplayMemory 
import itertools
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import os
import argparse
import random

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else: 
    device = "cpu"

RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok=True)

class Agent:
    def __init__(self, param_set):
        self.param_set = param_set

        with open("parameters.yaml", "r") as f:
            all_param_set = yaml.safe_load(f)
            params = all_param_set[param_set]

        self.alpha = params["alpha"]
        self.gamma = params["gamma"]

        self.epsilon_init = params["epsilon_init"]
        self.epsilon_min = params["epsilon_min"]
        self.epsilon_decay = params["epsilon_decay"]

        self.replay_memory_size = params["replay_memory_size"]
        self.mini_batch_size = params["mini_batch_size"]

        self.reward_threshold = params["reward_threshold"]
        self.network_sync_rate = params["network_sync_rate"]
        self.mini_batch_size = params["mini_batch_size"]

        self.loss_fn = nn.MSELoss()
        self.optimizer = None

        self.LOG_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.log")
        self.MODEL_FILE = os.path.join(RUNS_DIR, f"{self.param_set}.pt")


    def run(self, is_training=True, render=False):

        env = gym.make("FlappyBird-v0", render_mode="human" if render else None)

        num_states = env.observation_space.shape[0] # input dim
        num_actions = env.action_space.n # output dim

        policy_dqn = DQN(num_states, num_actions).to(device)

        if is_training:
            memory = ReplayMemory(self.replay_memory_size)
            epsilon = self.epsilon_init

            target_dqn = DQN(num_states, num_actions).to(device)
            # copy the wt & bias vals from policy => target
            target_dqn.load_state_dict(policy_dqn.state_dict())

            steps = 0

            self.optimizer = optim.Adam(policy_dqn.parameters(), lr=self.alpha)

            best_reward = float("-inf")

        else:
            # best policy load
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))
            policy_dqn.eval()

        for episode in itertools.count():
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float, device=device)

            episode_reward = 0
            terminated = False

            while (not terminated and episode_reward < self.reward_threshold):
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample() # explore
                    action = torch.tensor(action, dtype=torch.long, device=device)
                else:
                    with torch.no_grad():
                        action = policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax() # exploit

                next_state, reward, terminated, _, _ = env.step(action.item())
                
                episode_reward += reward

                # create tensors
                reward = torch.tensor(reward, dtype=torch.float, device=device)
                next_state = torch.tensor(next_state, dtype=torch.float, device=device)

                if is_training:
                    memory.append((state, action, next_state, reward, terminated))
                    steps += 1

                state = next_state
                
            print(f"episode={episode+1} with total reward={episode_reward} & epsilon={epsilon}")

            if is_training:
                # epsilon decay
                epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)

                if episode_reward > best_reward:
                    log_msg = f"best reward = {episode_reward} for episode={episode+1}"

                    with open(self.LOG_FILE, "a") as f:
                        f.write(log_msg + "\n")

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward


            if is_training and len(memory) > self.mini_batch_size:
                # get sample
                mini_batch = memory.sample(self.mini_batch_size)

                self.optimize(mini_batch, policy_dqn, target_dqn)

                # sync the network
                if steps > self.network_sync_rate:
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    steps = 0

            # env.close() - manually stop

    
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # get batch of experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # calculate target Q-values - if terminations=true => zero
        with torch.no_grad():
            target_q = rewards + (1-terminations) * self.gamma * target_dqn(next_states).max(dim=1)[0]

            
        # calculate y_pred i.e. Q-value from current policy
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # compute loss
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


if __name__ == "__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)