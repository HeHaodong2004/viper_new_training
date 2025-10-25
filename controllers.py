import numpy as np
import torch
from parameter import (HEURISTIC_W_SAFE, HEURISTIC_W_EXPLORE, HEURISTIC_W_GUIDE, HEURISTIC_W_OCC)

class ControllerBase:
    def act(self, robot, observation):
        raise NotImplementedError

class LearnedController(ControllerBase):
    def __init__(self, greedy=False):
        self.greedy = greedy
    def act(self, robot, observation):
        return robot.select_next_waypoint(observation, greedy=self.greedy)

class GreedyUtilityController(ControllerBase):
    def act(self, robot, observation):
        # 按 score = w_safe*safe + w_explore*explore + w_guide*guidepost - w_occ*occupancy 选邻居
        _, _, _, _, current_local_edge, _ = observation
        neighbor_node_idx = current_local_edge[0, :, 0].detach().cpu().numpy()
        valid_mask = neighbor_node_idx != -1
        neighbor_node_idx = neighbor_node_idx[valid_mask]
        if neighbor_node_idx.size == 0:
            return robot.select_next_waypoint(observation, greedy=True)
        s   = robot.safe_utility[neighbor_node_idx]
        e   = robot.explore_utility[neighbor_node_idx]
        g   = robot.guidepost[neighbor_node_idx]
        occ = robot.occupancy[neighbor_node_idx].reshape(-1)
        score = (HEURISTIC_W_SAFE*s + HEURISTIC_W_EXPLORE*e + HEURISTIC_W_GUIDE*g - HEURISTIC_W_OCC*occ)
        best_local = int(np.argmax(score))
        a_candidates = np.where(valid_mask)[0]
        a = int(a_candidates[best_local])
        action_index   = torch.tensor([a], dtype=torch.long, device=robot.device)
        next_node_index= current_local_edge[0, a, 0].item()
        next_position  = robot.local_node_coords[next_node_index]
        return next_position, next_node_index, action_index

class RandomController(ControllerBase):
    def act(self, robot, observation):
        _, _, _, _, current_local_edge, _ = observation
        k = (current_local_edge[0, :, 0] != -1).nonzero().shape[0]
        a = np.random.randint(0, max(1, k))
        action_index   = torch.tensor([a], dtype=torch.long, device=robot.device)
        next_node_index= current_local_edge[0, a, 0].item()
        next_position  = robot.local_node_coords[next_node_index]
        return next_position, next_node_index, action_index

class DeadController(ControllerBase):
    def act(self, robot, observation):
        _, _, _, current_local_index, current_local_edge, _ = observation
        curr = current_local_index.item()
        eq = (current_local_edge[0, :, 0].detach().cpu() == curr).nonzero(as_tuple=False)
        a = int(eq[0, 0].item()) if eq.numel() > 0 else 0
        action_index   = torch.tensor([a], dtype=torch.long, device=robot.device)
        next_node_index= current_local_edge[0, a, 0].item()
        next_position  = robot.local_node_coords[next_node_index]
        return next_position, next_node_index, action_index
