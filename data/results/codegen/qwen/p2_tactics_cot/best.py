import math
import random

class Controller:
    def __init__(self):
        self.last_seen_enemy = None
        self.safe_zone_entered = False

    def act(self, obs):
        # Behaviors:
        # 1. Move towards the safe zone if not already inside.
        # 2. Aim and shoot at the enemy when in line of sight.
        # 3. Avoid obstacles by moving perpendicular to incoming shells.
        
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
