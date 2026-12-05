import math
import random

class Controller:
    def __init__(self):
        self.target_heading = 0
        self.target_turret = 0
        self.fire = False
        self.shoot_cooldown = 0
        self.safe_zone_start_time = 0
        self.safe_zone_half_width = 16

    def act(self, obs):
        try:
            # Update target based on observation
            self.update_target(obs)

            # Calculate actions
            drive = self.calculate_drive(obs['heading'], self.target_heading)
            turn = self.calculate_turn(obs['heading'], self.target_heading)
            turret = self.calculate_turret(obs['turret'], self.target_turret)
            fire = self.calculate_fire(obs['reload'])

            return {
                'drive': drive,
                'turn': turn,
                'turret': turret,
                'fire': fire
            }
        except Exception as e:
            print(f"Error in act(): {e}")
            return {'drive': 0, 'turn': 0, 'turret': 0, 'fire': False}

    def update_target(self, obs):
        if obs['enemy']:
            self.target_heading = math.atan2(obs['enemy']['y'] - obs['y'], obs['enemy']['x'] - obs['x'])
            self.target_turret = math.atan2(obs['enemy']['y'] - obs['y'], obs['enemy']['x'] - obs['x']) - obs['turret']
            self.target_turret = (self.target_turret + math.pi) % (2 * math.pi) - math.pi
        else:
            # Random movement if enemy out of sight
            self.target_heading += random.uniform(-math.pi / 18, math.pi / 18)
            self.target_turret += random.uniform(-math.pi / 18, math.pi / 18)

        # Keep angles within valid range
        self.target_heading = (self.target_heading + math.pi) % (2 * math.pi) - math.pi
        self.target_turret = (self.target_turret + math.pi) % (2 * math.pi) - math.pi

        # Handle safe zone logic
        if obs['t'] >= 40:
            if obs['zone_half'] > 4:
                self.safe_zone_half_width -= 0.1
            else:
                self.safe_zone_half_width = 4

        if obs['t'] > 60:
            if obs['x'] < 8 - self.safe_zone_half_width or obs['x'] > 8 + self.safe_zone_half_width \
               or obs['y'] < 8 - self.safe_zone_half_width or obs['y'] > 8 + self.safe_zone_half_width:
                obs['hp'] -= 1
                if obs['hp'] <= 0:
                    return {'drive': 0, 'turn': 0, 'turret': 0, 'fire': False}

    def calculate_drive(self, current_heading, target_heading):
        diff = target_heading - current_heading
        if abs(diff) > math.pi:
            diff -= 2 * math.pi if diff > 0 else 2 * math.pi
        if diff > 0.1:
            return 1
        elif diff < -0.1:
            return -1
        else:
            return 0

    def calculate_turn(self, current_heading, target_heading):
        diff = target_heading - current_heading
        if abs(diff) > math.pi:
            diff -= 2 * math.pi if diff > 0 else 2 * math.pi
        if diff > 0.1:
            return 1
        elif diff < -0.1:
            return -1
        else:
            return 0

    def calculate_turret(self, current_turret, target_turret):
        if abs(target_turret) > math.pi:
            target_turret -= 2 * math.pi if target_turret > 0 else 2 * math.pi
        if abs(target_turret) > math.pi:
            target_turret -= 2 * math.pi if target_turret > 0 else 2 * math.pi
        if target_turret > 0.1:
            return 1
        elif target_turret < -0.1:
            return -1
        else:
            return 0

    def calculate_fire(self, reload_time):
        if reload_time == 0 and self.shoot_cooldown <= 0:
            self.shoot_cooldown = 0.5
            return True
        elif self.shoot_cooldown > 0:
            self.shoot_cooldown -= obs['dt']
        return False
