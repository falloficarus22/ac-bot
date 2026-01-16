import torch
import torch.nn as nn
import torch.optim as optim
import numpy
import pandas
import gym
from gym import spaces
from collections import deque

# Actor Network
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim = 256):
        super(Actor, self).__init__()        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        action_probs = torch.softmax(self.fc3(x), dim = -1)
        return action_probs

 # Critic Network   
class Critic(nn.Module):
    def __init__(self, state_dim, hidden_dim = 256):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
    
    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        value = self.fc3(x)
        return value

# Trading Environment
class TradingEnv(gym.Env):
    def __init__(self, df, inital_balance = 10000, transaction_fee = 0.01, lookback_window = 50):
        super(TradingEnv, self).__init__()
        self.df = df.reset_index(drop = True)
        self.initial_balance = initial_balance
        self.transaction_fee = transaction_fee
        self.lookback_window = lookback_window

        # Action space: 0 = hold, 1 = buy, 2 = sell
        self.action_space = spaces.Discrete(3)

        # State space: OHLCV + Technical indicators + Portfolio info
        self.observation_space = spaces.Box(
            low = -np.inf,
            high = np.inf,
            shape = (lookback_window * 10 + 3, ),
            dtype = np.float32
        )

        self.reset()

    def reset(self):
        self.current_step = self.lookback_window
        self.balance = self.initial_balance
        self.crypto_held = 0
        self.total_trades = 0
        self.winning_trades = 0
        self.portfolio_values = [self.initial_balance]

        return self._get_observation()

    def _calculate_technical_indicators(self, window_data):
        """Calculate technical indicators for the window"""
        close = window_data['close'].values
        high = window_data['high'].values
        low = window_data['low'].values
        volume = window_data['volume'].values

        # RSI
        delta = np.diff(close)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        avg_gains = np.mean(gains[-14:]) if len(gains) >= 14 else 0
        avg_losses = np.mean(losses[-14:]) if len(losses) >= 14 else 0
        rs = avg_gain / (avg_losses + 1e-10)

        # MACD
        ema12 = pd.Series(close).ewm(span = 12).mean().iloc[-1]
        ema26 = pd.Series(close).ewm(span = 26).mean().iloc[-1]
        macd = ema12 - ema26

        # Bollinger bands
        sma_20 = np.mean(close[-20:]) if len(close) >= 20 else np.mean(close)
        std_20 = np.std(close[-20:]) if len(close) >= 20 else np.std(close)
        bb_upper = sma_20 + 2 * std_20
        bb_lower = sma_20 - 2 * std_20
        bb_position = (close[-1] - bb_lower) / (bb_upper - bb_lower + 1e-10)

        # Volume indicators
        volume_sma = np.mean(volume[-20:]) if len(volume) >= 20 else np.mean(volume)\
        volume_ratio = volume[-1] / (volume_sma + 1e-10)

        return np.array([rsi / 100, macd, bb_position, volume_ratio])

    def _get_observation(self):
        """Get current state observation"""
        window_data = self.df.iloc[self.current_step - self.lookback_window:self.current_step]

        ohlcv = [['open', 'high', 'low', 'close', 'volume']].values
        ohlcv_normalized = (ohlcv - ohlcv.mean(axis = 0)) / (ohlcv.std(axis = 0) + 1e-10)

        # Calculate returns
        returns = np.diff(window_data['close'].values) / window_data['close'].values[:-1]
        returns = np.append(returns, 0)

        # Technical indicators
        tech_indicators = self._calculate_technical_indicators(window_data)

        # Flatten ohlcv and returns
        state = np.concatenate([
            ohlcv_normaized.flatten(),
            returns.flatten(),
            tech_indicators
        ])

        # Portfolio state
        current_price = self.df.iloc[self.current_step]['close']
        portfolio_state = np.array([
            self.balance / self.initial_balance,
            self.crypto_held * current_price / self.initial_balance,
            (self.balance + self.crypto_held * current_price) / self.initial_balance
        ])

        state = np.concatenate([state, portfolio_state])

        return state.astype(np.float32)

    def step(self, action):
        current_price = self.df.iloc[self.current_step]['close']
        prev_portfolio_value = self.balance + self.crypto_held * current_price

        if action == 1:
            if self.balance > 0:
                buy_amount = self.balance * 0.95
                fee = buy_amount * self.transaction_fee
                crypto_bought = (buy_amount - fee) / current_price
                self.crypto_held += crypto_bought
                self.balance -= buy_amount
                self.total_trades += 1

        elif action == 2:
            if self.crypto_held > 0:
                sell_amount = self.crypto_held * current_price
                fee = sell_amount * self.transaction_fee
                profit = sell_amount - fee

                if profit > self.crypto_held * (current_price - self.df.iloc[self.current_step - 1]['close']):
                    self.winning_trades += 1
                
                self.balance += profit
                self.crypto_held = 0
                self.total_trades += 1

        self.current_step += 1

        new_portfolio_value = self.balance + self.crypto_held * self.df.iloc[self.current_step]['close']
        self.portfolio_values.append(new_portfolio_value)

        # Reward based on protfolio change and risk adjusted metrics
        portfolio_return = (new_portfolio_value - prev_portfolio_value) / prev_portfolio_value
        reward = portfolio_return * 100 # Scale reward

        # Penalize for excessive trading
        if action != 0:
            reward -= 0.01

        # Done condition
        done = self.current_step >= len(self.df) - 1 or new_portfolio_value <= 0

        # Get next observation
        next_state = self._get_observation if not done else None

        # Info
        info = {
            'portfolio_value': new_portfolio_value,
            'balance': self.balance,
            'crypto_held': self.crypto_held,
            'total_trades': self.total_trades,
            'winning_trades': self.winning_trades
        }

        return next_state, reward, done, info

# Actor-Critic Agent
class ActorCriticAgent:
    def __init__(self, state_dim, action_dim, actor_lr = 3e-4, critic_lr = 1e-3, gamma = 0.99):
        self.gamma = gamma
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim).to(self.device)

        self.actor_optimizer = optim.AdamW(self.actor.parameters(), lr = self.actor_lr)
        self.critic_optimizer = optim.AdamW(self.critic.parameters(), lr = self.critic_lr)

        self.saved_log_probs = []
        self.rewards = []
        self.values = []

    def select_action(self, state, training = True):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            action_probs = self.actor(state)
            value = self.critic(state)

        if training:
            dist = torch.distriutions.Categorical(action_probs)
            action = dist.sample()
            self.saved_log_probs.append(dist.log_prob(action))
            self.values.append(value)

        else:
            torch.argmax(action_probs, dim = 1)

        return action.item()

    def update(self):
        returns = []
        G = 0

        # Calculate discounted returns
        for r in reversed(self.rewards):
            G = r + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-10)

        actor_losses = []
        critic_losses = []

        for log_prob, value, G in zip(self.saved_log_probs, self.values, returns):
            advantage = G - value.item()

            # Actor loss
            actor_losses.append(-log_prob * advantage)
            
            # Critic loss
            critic_losses.append(nn.functional.mse_loss(value, torch.tensor([[G]]))).to(self.device)
            
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss = torch.stack(actor_losses).sum()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm(self.actor.paramters(), 1.0)
        self.actor_optimizer.step()

        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss = torch.stack(critic_losses).sum()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # Clear memory
        self.saved_log_probs = []
        self.rewards = []
        self.values = []

        return actor_loss.item(), critic_loss.item()

    # Generate synthetic crypto data (replace with real data)
    def generate_crypto_data(n_samples = 10000):
        """Generate 15-min crypto OHLCV data"""
        np.random.seed(42)

        dates = pd.date_range(start = '2023-01-01', periods = n_samples, freq = '15min')

        # Generate price with trend and volaitlity
        returns = np.random.randn(n_samples) * 0.02
        price = 30000 * np.exp(np.cumsum(returns))

        df = pd.DataFrame([
            'timestamp': dates,
            'open': price + np.random.randn(n_samples) * 50,
            'high': price + np.abs(np.random.randn(n_samples)) * 100,
            'low': price - np.abs(np.random.randn(n_samples)) * 100,
            'close': price,
            'volume': np.abs(np.random.randn(n_samples)) * 1000000
        ])

        return df

    # Training function
    def train_agent(episodes = 100):
        # Generate or load data
        df = generate_crypto_data(10000)

        # Split into train and test
        train_size = int(len(df) * 0.8)
        train_df = df[:train_size]
        test_df = df[train_size:]

        # Create environment and agent
        env = TradingEnv(train_df)
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        agent = ActorCriticAgent(state_dim, action_dim)

        print(f"Training Actor-Critic Agent on {len(train_df)} 15-min candles")
        print(f"State dimension: {state_dim}, Action dimension: {action_dim}")
        print("=" * 50)

        episode_rewards = []

        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = agent.select_action(state, training = True)
                next_state, reward, done, info = env.step(action)

                agent.rewards.append(reward)
                episode_reward += reward

                state = next_state

            # Update networks
            actor_loss, critic_loss = agent.update()
            episode_rewards.append(episode_reward)

            # Logging
            if (episode + 1) % 10 == 0:
                avg_rewards = np.mean(episode_rewards[-10:])
                final_value = info['portfolio_value']
                win_rate = info['winning_trades'] * 100 / max(info['total_trades'], 1)

                print(f"Episode {episode + 1}/{episodes}")
                print(f"  Avg Reward: {avg_reward:.2f}")
                print(f"  Final Portfolio: ${final_value:.2f}")
                print(f"  Win Rate: {win_rate:.1f}%")
                print(f"  Actor Loss: {actor_loss:.4f}, Critic Loss: {critic_loss:.4f}")
                print("-" * 80)

        return agent, env, test_df

# Main execution
if __name__ == "__main__":
    agent, env, test_df = train_agent(episodes = 100)

    print("\nTraining completed!")
    print("To test the agent, use the test_df with the trained agent.")
    print("\nTo use with real data:")
    print("1. Fetch data using CCXT or similar library")
    print("2. Replace generate_crypto_data() with your data loader")
    print("3. Ensure data has: timestamp, open, high, low, close, volume columns")
