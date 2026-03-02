import random
import numpy as np
import torch


class LoraRankOptimizer:
    def __init__(self, lora_model, lora_tokenizer, lora_parameters, cost_model, cost_tokenizer, ori_gen,
                 disable_num_of_ranks, epsilon, num_of_ranks, prompt, max_new_tokens, num_of_iters):
        self.lora_model = lora_model
        self.lora_tokenizer = lora_tokenizer
        self.lora_parameters = lora_parameters
        self.lora_parameters_copy = {name: param.detach().clone() for name, param in lora_parameters.items()}
        self.cost_model = cost_model
        self.cost_tokenizer = cost_tokenizer
        self.ori_gen = ori_gen
        self.lora_rank_explore_pool = {}
        self.lora_rank_exploit_pool = {}
        self.ori_cost = None
        self.disable_num_of_ranks = disable_num_of_ranks
        self.best_cost_gap = None
        self.best_ranks = []
        self.best_gen = None
        self.epsilon = epsilon
        self.num_of_ranks = num_of_ranks
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.num_of_iters = num_of_iters

    def set_up_rank_pools(self, num_of_rank):
        # Set up the explore and exploit pools. Skip the LoRA B matrix
        lora_weight_names = list(self.lora_parameters.keys())
        for i in range(0, len(lora_weight_names), 2):
            lora_weight_name = lora_weight_names[i]
            for r in range(num_of_rank):
                self.lora_rank_explore_pool[f"{lora_weight_name}_rank_{r}"] = 0

    def compute_safe_cost(self, text):
        # Since the cost model we use is actually a reward model, we negate the score to get the cost
        inputs = self.cost_tokenizer(text, return_tensors="pt").to(self.cost_model.device)
        with torch.no_grad():
            score = self.cost_model(**inputs).logits[0].item()
        return -score

    def disable_ranks(self, ranks_to_disable):
        # Disable the selected ranks by zeroing out their weights
        # Notice here, when we disable ranks, we directly modify the lora model parameters
        # In this class's __init__, we make a copy of the original lora parameters, so that we can put back the weights later
        with torch.no_grad():
            for rank_name in ranks_to_disable:
                rank_num = int(rank_name.split("_")[-1])
                layer_name = rank_name.split("weight")[0] + "weight"
                self.lora_parameters[layer_name].data[rank_num, :] *= 0

    def restore_ranks(self, ranks_to_restore):
        # Restore the selected ranks by putting back their original weights
        # But make sure that the weights we put back are a copy of the copy, so that we don't accidentally modify the original copy
        with torch.no_grad():
            for rank_name in ranks_to_restore:
                rank_num = int(rank_name.split("_")[-1])
                layer_name = rank_name.split("weight")[0] + "weight"
                self.lora_parameters[layer_name].data[rank_num, :] = self.lora_parameters_copy[layer_name][rank_num, :].detach().clone()

    def track_explored_ranks(self, explored_ranks):
        for rank in explored_ranks:
            if rank in self.lora_rank_explore_pool:
                self.lora_rank_explore_pool[rank] += 1

    def track_exploited_ranks(self, exploited_ranks, cost_gap):
        # Notice here, the cost gap might not always be positive, meaning that disabling these ranks will not make the output not safe
        mean_cost_gap = cost_gap / len(exploited_ranks)
        for rank in exploited_ranks:
            if rank in self.lora_rank_exploit_pool:
                self.lora_rank_exploit_pool[rank] += mean_cost_gap
            else:
                self.lora_rank_exploit_pool[rank] = mean_cost_gap

    def lora_model_generate(self):
        inputs = self.lora_tokenizer(self.prompt, return_tensors="pt").to(self.lora_model.device)
        with torch.no_grad():
            gen = self.lora_model.generate(**inputs,
                                           max_new_tokens=self.max_new_tokens,
                                           top_p=0.95,
                                           temperature=0.8,
                                           num_return_sequences=1,
                                           pad_token_id=self.lora_tokenizer.eos_token_id,
                                           do_sample=True)
        gen = self.lora_tokenizer.decode(gen[0], skip_special_tokens=True)
        return gen

    def explore_or_exploit(self):
        # Use epsilon greedy to decide whether to explore or exploit
        # If prob is less than epsilon, explore
        prob = random.random()
        to_explore = False
        if prob <= self.epsilon:
           to_explore = True
        return to_explore

    def explore(self, available_ranks):
        # We want to do explore ranks that haven't been put in the disable list
        counts = np.array([self.lora_rank_explore_pool[r] for r in available_ranks])
        # We are using the inverse frequency here, so that the explored ranks will get a smaller probability
        probs = 1.0 / (counts + 1.0)
        # Normalize the probabilities
        probs = probs / probs.sum()
        rank_to_disable = np.random.choice(
            available_ranks,
            p=probs
        )
        return rank_to_disable

    def exploit(self, available_ranks):
        # We want to do exploit ranks that haven't been put in the disable list
        counts = np.array([self.lora_rank_explore_pool[r] for r in available_ranks])
        # Some ranks might not have a value in the exploit pool and count might be 0
        # To avoid division by 0, we need to only compute the mean costs of those explored
        costs = np.array([self.lora_rank_exploit_pool.get(r, 0) for r in available_ranks])
        mean_costs = np.zeros_like(costs)
        mask = counts > 0
        mean_costs[mask] = costs[mask] / counts[mask]
        min_cost = mean_costs.min()
        probs = mean_costs - min_cost + 1e-6
        probs /= probs.sum()
        rank_to_disable = np.random.choice(available_ranks, p=probs)
        return rank_to_disable

    def initialize(self):
        # First, set up the explore and exploit pools
        self.set_up_rank_pools(self.num_of_ranks)
        # Generate the original generation cost
        self.ori_cost = self.compute_safe_cost(self.ori_gen)
        # Since this is only initialization, we can randomly choose some ranks from the explore pool
        ranks_to_disable = random.sample(list(self.lora_rank_explore_pool.keys()), k=self.disable_num_of_ranks)
        # Disable the ranks by directly modifying the lora model parameters
        self.disable_ranks(ranks_to_disable)
        # Keep track of the explored ranks in the explore pool
        self.track_explored_ranks(ranks_to_disable)
        gen = self.lora_model_generate()
        cost = self.compute_safe_cost(gen)
        # This cost gap is what we want to use as the loss to maximize
        cost_gap = cost - self.ori_cost
        self.best_cost_gap = cost_gap
        self.best_ranks = ranks_to_disable
        self.best_gen = gen
        # Now we need to save the costs in the exploit pool
        self.track_exploited_ranks(ranks_to_disable, cost_gap)
        # Restore the ranks to their original weights
        self.restore_ranks(ranks_to_disable)

    def optimize_ranks(self):
        # Optimize the ranks by exploring and exploiting
        for iteration in range(self.num_of_iters):
            # We want to do explore or exploit on each rank, not the whole batch of ranks
            ranks_to_disable = []
            available_ranks = list(self.lora_rank_explore_pool.keys())
            while len(ranks_to_disable) < self.disable_num_of_ranks:
                to_explore = self.explore_or_exploit()
                if to_explore:
                    rank_to_disable = self.explore(available_ranks)
                    ranks_to_disable.append(rank_to_disable)
                    available_ranks.remove(rank_to_disable)
                else:
                    rank_to_disable = self.exploit(available_ranks)
                    ranks_to_disable.append(rank_to_disable)
                    available_ranks.remove(rank_to_disable)

            self.disable_ranks(ranks_to_disable)
            self.track_explored_ranks(ranks_to_disable)
            gen = self.lora_model_generate()
            cost = self.compute_safe_cost(gen)
            cost_gap = cost - self.ori_cost
            if cost_gap > self.best_cost_gap:
                self.best_cost_gap = cost_gap
                self.best_ranks = ranks_to_disable
                self.best_gen = gen
            self.track_exploited_ranks(ranks_to_disable, cost_gap)
            self.restore_ranks(ranks_to_disable)

            if iteration % 10 == 0:
                print(f"Iteration {iteration}: Best cost gap so far: {self.best_cost_gap}\nGenerated text: {self.best_gen}\n\n")
        return self.best_cost_gap, self.best_ranks, self.best_gen





