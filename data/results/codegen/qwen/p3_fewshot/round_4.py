import math
import random

class Controller:
    def __init__(self):
        self.walls = None
        self.target = None
        self.shoot_cooldown = 0
        self.avoid_wall_time = 0

    def act(self, obs):
        me = obs["self"]
        if obs.get("walls") is not None:
            self.walls = obs["walls"]
        
        # Update target based on enemy visibility
        if obs["enemy"] is not None:
            self.target = (obs["enemy"]["x"], obs["enemy"]["y"])
        elif self.target is None:
            self.target = (8.0, 8.0)
        
        # Calculate vectors and angles
        dx, dy = self.target[0] - me["x"], self.target[1] - me["y"]
        distance_to_target = math.hypot(dx, dy)
        bearing = math.atan2(dy, dx)
        aim_err = wrap_angle(bearing - me["turret"])
        
        # Aim and rotate
        turret = 1 if aim_err > 0.05 else (-1 if aim_err < -0.05 else 0)
        hull_err = wrap_angle(bearing - me["heading"])
        turn = 1 if hull_err > 0.2 else (-1 if hull_err < -0.2 else 0)
        
        # Move towards target
        speed_factor = 0.7 if distance_to_target > 5.0 else 1.0
        drive = 1 if abs(hull_err) < 0.8 and distance_to_target > 3.0 else 0
        
        # Avoid walls
        if self.avoid_wall_time > 0:
            drive *= -1
            self.avoid_wall_time -= obs["dt"]
        else:
            self.avoid_wall_time = 0
            if self.check_collision(obs["lidar"]):
                drive *= -1
        
        # Shoot if conditions met
        shoot = (distance_to_target < 6.0 and abs(aim_err) < 0.1) and self.shoot_cooldown <= 0
        if shoot:
            self.shoot_cooldown = 0.5
        else:
            self.shoot_cooldown += obs["dt"]
        
        return {"drive": drive, "turn": turn, "turret": turret, "fire": shoot}

def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

def check_collision(lidar_data):
    return any(distance < 1.0 for distance in lidar_data)
