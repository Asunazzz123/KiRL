"""Serial terminal GAE. A masked timestep breaks the recurrence on both sides."""

import torch


@torch.no_grad()
def gae(rewards, values, mask, gamma=0.99, gae_lambda=0.95):
    mask = mask.bool()
    values = values.float().masked_fill(~mask, 0)
    advantages = torch.zeros_like(values)
    next_value = carry = values.new_zeros(values.shape[0])
    decay = gamma * gae_lambda
    for t in reversed(range(values.shape[1])):
        delta = rewards[:, t].float() + gamma * next_value - values[:, t]
        carry = torch.where(mask[:, t], delta + decay * carry, 0.0)
        advantages[:, t] = carry
        next_value = values[:, t]
    return advantages, advantages + values
