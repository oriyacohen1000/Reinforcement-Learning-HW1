"""
    Based on: https://www.gymlibrary.dev/environments/classic_control/cart_pole/
    The goal of the CartPole environment is to balance the pole on the cart by moving the cart left or right.
    The environment is considered solved if the pole is balanced for 200 time steps.
    The environment is considered failed if the pole falls down or the cart moves out of bounds.
    The CartPole environment is considered solved if the average reward is greater than or equal to 195.0 over 100 consecutive episodes.
    The average reward is calculated as the sum of rewards in 100 consecutive episodes divided by 100.

    The code will open a window and you will see the cartpole environment in action.
    The cartpole environment will be rendered for 200 time steps.
    The agent will choose an action based on the custom agent's policy.
    The agent will take the chosen action and the environment will return the next state, reward, and done flag.

    The CartPole environment has the following 4 observations:
        1. Cart Position
        2. Cart Velocity
        3. Pole Angle
        4. Pole Angular Velocity

    The CartPole environment has 2 actions:
        1. Move the cart to the left - Action 0
        2. Move the cart to the right - Action 1
        
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

class CustomAgent:
    def __init__(self, observation_space):
        self.observation_space = observation_space
        self.weights = np.random.uniform(-1, 1, size=self.observation_space.shape)

    def get_action(self, observation):
        observation_weight_product = np.dot(observation, self.weights)
        return 1 if observation_weight_product >= 0 else 0

    def set_weights(self, new_weights):
        self.weights = new_weights

def run_single_episode(env, agent):
    observation, info = env.reset()
    total_reward = 0
    for _ in range(200):
        action = agent.get_action(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    return total_reward

def random_search(env, agent, num_samples=10000):
    """Part 4: sample num_samples weight vectors and keep the best."""
    best_weights = agent.weights.copy()
    best_score = -np.inf
    for _ in range(num_samples):
        new_weights = np.random.uniform(-1, 1, size=env.observation_space.shape)
        agent.set_weights(new_weights)
        score = run_single_episode(env, agent)
        if score > best_score:
            best_score = score
            best_weights = new_weights.copy()
    agent.set_weights(best_weights)
    return best_weights, best_score

def train_and_evaluate():
    # יצירת סביבה ללא תצוגה גרפית לטובת מהירות
    env = gym.make('CartPole-v1')
    agent = CustomAgent(env.observation_space)

    # Part 4: 10000-sample random search
    print("Running random search with 10000 samples...")
    best_weights, best_score = random_search(env, agent, num_samples=10000)
    print(f"Best weights: {best_weights}, best score: {best_score}\n")

    num_searches = 1000
    max_episodes_per_search = 10000  # safety cap
    episodes_needed = []

    print(f"Starting {num_searches} search experiments...")

    for experiment in range(num_searches):
        count = 0
        found_solution = False
        
        while not found_solution and count < max_episodes_per_search:
            count += 1
            # דגימה אקראית חדשה
            new_weights = np.random.uniform(-1, 1, size=env.observation_space.shape)
            agent.set_weights(new_weights)
            
            reward = run_single_episode(env, agent)
            
            if reward >= 200:
                episodes_needed.append(count)
                found_solution = True
        
        if not found_solution:
            episodes_needed.append(max_episodes_per_search)

        if (experiment + 1) % 100 == 0:
            print(f"Completed {experiment + 1}/{num_searches} searches...")

    env.close()
    
    # חישוב הממוצע
    avg_episodes = np.mean(episodes_needed)
    print(f"\nAverage episodes to reach score 200: {avg_episodes:.2f}")

    # יצירת ההיסטוגרמה
    plt.figure(figsize=(12, 6))
    plt.hist(episodes_needed, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    
    # הוספת קו אנכי לממוצע
    plt.axvline(avg_episodes, color='red', linestyle='dashed', linewidth=2, 
                label=f'Mean: {avg_episodes:.2f}')
    
    max_val = int(max(episodes_needed))
    plt.xticks(np.arange(0, max_val + 5, 5))
    
    # עיצוב וכותרות
    plt.title('Histogram of Episodes Required to Reach Score 200 (Random Search)')
    plt.xlabel('Number of Episodes')
    plt.ylabel('Frequency')
    plt.legend() # מציג את המקרא עם הערך של הממוצע
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    return episodes_needed

if __name__ == "__main__":
    results = train_and_evaluate()