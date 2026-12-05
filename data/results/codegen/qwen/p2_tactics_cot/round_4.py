import math
import random

class Controller:
    def __init__(self):
        self.last_seen_enemy = None
        self.safe_zone_entered = False
        self.walls = None

    def act(self, obs):
        if self.walls is None:
            self.walls = obs['walls']

        if obs['t'] < 40 * 15:  # First 40 seconds
            if not self.safe_zone_entered:
                target_x, target_y = 8, 8
                return self.move_towards(obs, target_x, target_y)
            else:
                target_x, target_y = self.get_safe_target(obs)
                return self.move_towards(obs, target_x, target_y)
        else:  # After 40 seconds
            if not self.safe_zone_entered:
                self.safe_zone_entered = True
                target_x, target_y = 8, 8
                return self.move_towards(obs, target_x, target_y)
            else:
                target_x, target_y = self.get_safe_target(obs)
                return self.move_towards(obs, target_x, target_y)

    def move_towards(self, obs, target_x, target_y):
        dx, dy = target_x - obs['x'], target_y - obs['y']
        distance = math.sqrt(dx**2 + dy**2)
        if distance > 1.0:
            angle_to_target = math.atan2(dy, dx)
            drive = 1 if abs(angle_to_target - obs['heading']) < math.pi / 2 else -1
            turn = 1 if angle_to_target > obs['heading'] else -1
            return {'drive': drive, 'turn': turn, 'turret': 0, 'fire': False}
        else:
            return {'drive': 0, 'turn': 0, 'turret': 0, 'fire': False}

    def get_safe_target(self, obs):
        if obs['zone_half'] <= 2:
            return 8, 8  # Center of the safe zone
        else:
            return random.uniform(8 - obs['zone_half'], 8 + obs['zone_half']), \
                   random.uniform(8 - obs['zone_half'], 8 + obs['zone_half'])

    def predict_shell_path(self, shell, time_to_hit):
        vx, vy = shell['vx'], shell['vy']
        x, y = shell['x'] + vx * time_to_hit, shell['y'] + vy * time_to_hit
        return x, y

    def avoid_shells(self, obs):
        min_distance = float('inf')
        best_turn = 0
        for shell in obs['shells']:
            if shell['own']:
                continue
            time_to_hit = max(abs(shell['x'] - obs['x']) / abs(shell['vx']), 
                              abs(shell['y'] - obs['y']) / abs(shell['vy']))
            predicted_x, predicted_y = self.predict_shell_path(shell, time_to_hit)
            dx, dy = predicted_x - obs['x'], predicted_y - obs['y']
            distance = math.sqrt(dx**2 + dy**2)
            if distance < min_distance:
                min_distance = distance
                best_turn = 1 if dy < 0 else -1
        return best_turn

    def aim_at_enemy(self, obs):
        if obs['enemy'] is not None:
            enemy_x, enemy_y = obs['enemy']['x'], obs['enemy']['y']
            dx, dy = enemy_x - obs['x'], enemy_y - obs['y']
            angle_to_enemy = math.atan2(dy, dx)
            turret_angle = (angle_to_enemy - obs['heading'] + math.pi) % (2 * math.pi) - math.pi
            turret_turn = 1 if turret_angle > 0 else -1
            return turret_turn
        return 0

    def fire_if_possible(self, obs):
        if obs['reload'] <= 0 and obs['shells_left'] > 0:
            return True
        return False
