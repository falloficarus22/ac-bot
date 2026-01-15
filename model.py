import torch
import torch.nn as nn
import torch.optim as optim
import numpy
import pandas
import gym
from gym import spaces
from collections import deque

# Actor Critic Network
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
        sma20_ = np.mean()

    def _get_observation(self):
