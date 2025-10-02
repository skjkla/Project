# Exercise 1: Print "hello world" to the console
print("hello world")

# Exercise 2: Print "hello world" to the console using a variable
greeting = "hello world"
print(greeting)

# Exercise 2: Random number between 1 and 10
import random
random_number = random.randint(1, 10)
# Print the random number
print(random_number)

# Exercise 3: Generate numbers from a normal distribution
import numpy as np
# Generate 10 random numbers from a normal distribution with mean 
# 0 and standard deviation 1
normal_numbers = np.random.normal(0, 1, 10)
# Print the generated numbers
print(normal_numbers)

# Exercise 4: Simulate and plot Brownian motion
import numpy as np
import matplotlib.pyplot as plt

def brownian_motion(steps=1000, delta=1):
    """Simulate Brownian motion."""
    # Generate random steps
    random_steps = np.random.normal(0, delta, steps)
    # Calculate the cumulative sum to get the position
    position = np.cumsum(random_steps)
    return position
bm = brownian_motion()
print(bm)
plt.plot(bm)
plt.title("Simulated Brownian Motion")
plt.xlabel("Step")
plt.ylabel("Position")
plt.show()

# Exercise 5: Simulate and plot geometric Brownian motion
import numpy as np
import matplotlib.pyplot as plt
# Consider a gBm
# dS = mu*S dt + sigma*S dW
# The solution is:
# S_{t+dt} = S_t*exp((mu-0.5*sigma^2)dt + \sigma sqrt(dt)*Z)
def geometric_brownian_motion(steps=1000, T=1, mu=0.1, sigma=0.2,
                              S_0=1):
    dt = T / steps
    Z = np.random.randn(steps)
    increments = (mu-0.5*sigma**2)*dt + sigma * np.sqrt(dt) * Z 
    logS = np.log(S_0) + np.cumsum(increments)
    S = np.empty(steps+1)
    S[0] = S_0
    S[1:] = np.exp(logS)
    return S, dt

steps = 1000
T = 1
S, dt = geometric_brownian_motion(steps=steps, T=T, mu=0.1, sigma=0.2,
                              S_0=1)
time = np.linspace(0,T,steps +1)
plt.plot(time, S)
plt.title("Simulated Geometric Brownian Motion")
plt.xlabel("Time")
plt.ylabel("S(t)")
plt.xlim(0, T)
plt.show()



# Black--Scholes formula
from scipy.stats import norm

def bs_call_price(S,K,r,sigma,T,t=0):
    tau = T-t
    if tau <= 0:
        return max(S-K,0)
    sqrttau = np.sqrt(tau)
    d_1 = (np.log(S/K) + (r+0.5*sigma**2)*tau) / (sigma * sqrttau)
    d_2 = d_1 - sigma*sqrttau
    return S * norm.cdf(d_1) - K * np.exp(-r * tau) * norm.cdf(d_2)

S_0 = 100.0
K = 105.0
r = 0.02
sigma = 0.250
T = 1.0

price = bs_call_price(S_0, K, r, sigma, T)
print(f"Call price = {price:.4f}")



