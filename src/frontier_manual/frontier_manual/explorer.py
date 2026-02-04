#!/usr/bin/env python3
import math
import heapq
from dataclasses import dataclass

import numpy as np
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry, OccupancyGrid, MapMetaData, Path
from geometry_msgs.msg import Twist, PoseStamped


import os
from datetime import datetime



def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    # yaw from quaternion
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny, cosy)


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def bresenham(x0: int, y0: int, x1: int, y1: int):
    # integer grid line traversal
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    x, y = x0, y0
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    if dx > dy:
        err = dx / 2
        while x != x1:
            yield x, y
            err -= dy
            if err < 0:
                y += sy
                err += dx
            x += sx
    else:
        err = dy / 2
        while y != y1:
            yield x, y
            err -= dx
            if err < 0:
                x += sx
                err += dy
            y += sy
    yield x1, y1


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


class NoSlamFrontierExplorer(Node):
    def __init__(self):
        super().__init__("no_slam_frontier_explorer")

        # ---- parameters ----
        self.declare_parameter("map_resolution", 0.05)       # meters per cell
        self.declare_parameter("map_size_m", 12.0)           # square map size in meters
        self.declare_parameter("scan_stride", 2)             # take every Nth laser ray
        self.declare_parameter("update_hz", 10.0)

        self.declare_parameter("linear_speed", 0.20)
        self.declare_parameter("angular_speed", 1.00)
        self.declare_parameter("obstacle_distance", 0.35)    # hard stop
        self.declare_parameter("goal_tolerance", 0.25)       # meters
        self.declare_parameter("max_goal_failures", 8)

        self.declare_parameter("inflate_radius", 0.18)       # meters inflation around obstacles
        self.declare_parameter("min_goal_distance", 1.0)      # meters, do not pick frontiers closer than this
        self.declare_parameter("turn_in_place_angle", 0.6)    # radians, rotate in place if error larger than this
        self.declare_parameter("kp_yaw", 1.5)                 # proportional gain for turning
        
        self.declare_parameter("map_save_dir", "/home/ubuntu/maps")
        self.declare_parameter("map_save_name", "explore_map")
        self.declare_parameter("save_on_complete", True)
        
        self.declare_parameter("safe_distance", 0.55)      # slow and steer away if closer than this
        self.declare_parameter("blocked_replan_steps", 60) # how long blocked before clearing path and replanning
        self.declare_parameter("avoid_turn_speed", 0.9)    # rad/s turning while blocked
        
        self.blocked_steps = 0
        
        self.goal_pub = self.create_publisher(PoseStamped, "/explore_goal", 10)
        self.path_pub = self.create_publisher(Path, "/explore_path", 10)
        self.goal_world: tuple[float, float] | None = None


        # ---- pubs/subs ----
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.map_pub = self.create_publisher(OccupancyGrid, "/explore_map", 1)

        self.scan_sub = self.create_subscription(LaserScan, "/scan", self.on_scan, 10)
        self.odom_sub = self.create_subscription(Odometry, "/odom", self.on_odom, 10)

        # ---- state ----
        self.pose = Pose2D()
        self.have_pose = False
        self.scan: LaserScan | None = None

        self.res = float(self.get_parameter("map_resolution").value)
        size_m = float(self.get_parameter("map_size_m").value)
        self.w = int(round(size_m / self.res))
        self.h = int(round(size_m / self.res))

        # map origin in odom frame so that robot starts centered
        self.origin_x = -0.5 * self.w * self.res
        self.origin_y = -0.5 * self.h * self.res

        # grid values: -1 unknown, 0 free, 100 occupied
        self.grid = np.full((self.h, self.w), -1, dtype=np.int16)

        self.visited_goals: set[tuple[int, int]] = set()
        self.failed_goals: dict[tuple[int, int], int] = {}

        self.current_goal: tuple[int, int] | None = None
        self.path_world: list[tuple[float, float]] = []
        self.path_i = 0

        hz = float(self.get_parameter("update_hz").value)
        self.timer = self.create_timer(1.0 / hz, self.step)

        self.get_logger().info("No SLAM frontier explorer started")
        self.get_logger().info("Publishes internal map on /explore_map for RViz")
        
        self.map_saved = False
        os.makedirs(str(self.get_parameter("map_save_dir").value), exist_ok=True)

    def publish_goal_and_path(self):
        # publish goal
        if self.current_goal is not None:
            gx, gy = self.current_goal
            xg, yg = self.grid_to_world(gx, gy)

            g = PoseStamped()
            g.header.stamp = self.get_clock().now().to_msg()
            g.header.frame_id = "odom"
            g.pose.position.x = float(xg)
            g.pose.position.y = float(yg)
            g.pose.orientation.w = 1.0
            self.goal_pub.publish(g)

        # publish path
        if self.path_world:
            path = Path()
            path.header.stamp = self.get_clock().now().to_msg()
            path.header.frame_id = "odom"
            for (x, y) in self.path_world:
                ps = PoseStamped()
                ps.header = path.header
                ps.pose.position.x = float(x)
                ps.pose.position.y = float(y)
                ps.pose.orientation.w = 1.0
                path.poses.append(ps)
            self.path_pub.publish(path)


    def sector_min(self, start_rad: float, end_rad: float) -> float:
                if self.scan is None or not self.scan.ranges:
                    return float("inf")

                best = float("inf")
                a = self.scan.angle_min
                inc = self.scan.angle_increment

                for i, r in enumerate(self.scan.ranges):
                    ang = a + i * inc
                    if start_rad <= ang <= end_rad:
                        if (not math.isinf(r)) and r > 0.0:
                            best = min(best, r)
                return best

    def save_map_to_pgm_yaml(self, reason: str = "complete"):
        if self.map_saved:
            return
        if not bool(self.get_parameter("save_on_complete").value):
            return

        save_dir = str(self.get_parameter("map_save_dir").value)
        base_name = str(self.get_parameter("map_save_name").value)
        os.makedirs(save_dir, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(save_dir, f"{base_name}_{reason}_{stamp}")

        pgm_path = prefix + ".pgm"
        yaml_path = prefix + ".yaml"

        # Convert occupancy values to PGM grayscale like ROS map_saver
        # occupied -> 0 black, free -> 254 white, unknown -> 205 gray
        img = np.full((self.h, self.w), 205, dtype=np.uint8)
        img[self.grid == 0] = 254
        img[self.grid >= 50] = 0

        # Flip vertically so the saved image matches ROS map conventions
        img = np.flipud(img)

        # Write binary PGM P5
        with open(pgm_path, "wb") as f:
            header = f"P5\n{self.w} {self.h}\n255\n".encode("ascii")
            f.write(header)
            f.write(img.tobytes())

        # YAML metadata compatible with map_server and nav2_map_server
        yaml_text = (
            f"image: {os.path.basename(pgm_path)}\n"
            f"mode: trinary\n"
            f"resolution: {self.res}\n"
            f"origin: [{self.origin_x}, {self.origin_y}, 0.0]\n"
            f"negate: 0\n"
            f"occupied_thresh: 0.65\n"
            f"free_thresh: 0.25\n"
        )
        with open(yaml_path, "w") as f:
            f.write(yaml_text)

        self.map_saved = True
        self.get_logger().info(f"Saved map to {yaml_path} and {pgm_path}")


    # -------- ROS callbacks --------
    def on_scan(self, msg: LaserScan):
        self.scan = msg

    def on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pose.x = float(p.x)
        self.pose.y = float(p.y)
        self.pose.yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        self.have_pose = True

    # -------- coordinate helpers --------
    def world_to_grid(self, x: float, y: float) -> tuple[int, int] | None:
        gx = int((x - self.origin_x) / self.res)
        gy = int((y - self.origin_y) / self.res)
        if 0 <= gx < self.w and 0 <= gy < self.h:
            return gx, gy
        return None

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        x = self.origin_x + (gx + 0.5) * self.res
        y = self.origin_y + (gy + 0.5) * self.res
        return x, y

    # -------- mapping from scan --------
    def update_grid_from_scan(self):
        if self.scan is None or not self.have_pose:
            return

        stride = int(self.get_parameter("scan_stride").value)
        scan = self.scan

        start = self.world_to_grid(self.pose.x, self.pose.y)
        if start is None:
            return
        sx, sy = start

        # mark robot cell as free
        self.grid[sy, sx] = 0

        angle = scan.angle_min
        for i in range(0, len(scan.ranges), max(1, stride)):
            r = scan.ranges[i]
            if math.isinf(r) or r <= 0.0:
                angle += scan.angle_increment * max(1, stride)
                continue

            r_use = min(r, scan.range_max)
            theta = self.pose.yaw + angle

            ex = self.pose.x + r_use * math.cos(theta)
            ey = self.pose.y + r_use * math.sin(theta)

            end = self.world_to_grid(ex, ey)
            if end is None:
                angle += scan.angle_increment * max(1, stride)
                continue
            gx1, gy1 = end

            # trace cells along ray as free
            for gx, gy in bresenham(sx, sy, gx1, gy1):
                if 0 <= gx < self.w and 0 <= gy < self.h:
                    self.grid[gy, gx] = 0

            # mark endpoint as occupied only if we hit something
            if r < (scan.range_max * 0.995):
                self.grid[gy1, gx1] = 100

            angle += scan.angle_increment * max(1, stride)

    def inflated_obstacles_mask(self) -> np.ndarray:
        # simple obstacle inflation for planning safety
        inflate_r = float(self.get_parameter("inflate_radius").value)
        rad = int(round(inflate_r / self.res))
        mask = (self.grid >= 50)

        if rad <= 0:
            return mask

        inflated = mask.copy()
        ys, xs = np.where(mask)
        for (y, x) in zip(ys.tolist(), xs.tolist()):
            y0 = max(0, y - rad)
            y1 = min(self.h, y + rad + 1)
            x0 = max(0, x - rad)
            x1 = min(self.w, x + rad + 1)
            inflated[y0:y1, x0:x1] = True
        return inflated

    # -------- frontier detection --------
    def find_frontiers(self) -> list[tuple[int, int]]:
        # frontier: free cell adjacent to unknown
        frontiers: list[tuple[int, int]] = []
        g = self.grid

        # only consider known free cells
        for y in range(1, self.h - 1):
            for x in range(1, self.w - 1):
                if g[y, x] != 0:
                    continue
                neigh = g[y - 1:y + 2, x - 1:x + 2]
                if np.any(neigh == -1):
                    frontiers.append((x, y))
        return frontiers

    def choose_frontier(self, frontiers: list[tuple[int, int]], blocked: np.ndarray) -> tuple[int, int] | None:
        start = self.world_to_grid(self.pose.x, self.pose.y)
        if start is None:
            return None
        sx, sy = start

        min_goal_dist_m = float(self.get_parameter("min_goal_distance").value)

        best = None
        best_d = 1e18
        for gx, gy in frontiers:
            if (gx, gy) in self.visited_goals:
                continue
            if blocked[gy, gx]:
                continue
            if self.failed_goals.get((gx, gy), 0) >= 2:
                continue

            # distance in meters
            dx = gx - sx
            dy = gy - sy
            d_m = math.sqrt(dx * dx + dy * dy) * self.res

            # skip frontiers that are too close to avoid micro goals
            if d_m < min_goal_dist_m:
                continue

            if d_m < best_d:
                best_d = d_m
                best = (gx, gy)

        if best is not None:
            self.visited_goals.add(best)
        return best


    # -------- A star planning --------
    def astar(self, start: tuple[int, int], goal: tuple[int, int], blocked: np.ndarray) -> list[tuple[int, int]]:
        sx, sy = start
        gx, gy = goal

        def h(x: int, y: int) -> int:
            return abs(x - gx) + abs(y - gy)

        open_heap = []
        heapq.heappush(open_heap, (h(sx, sy), 0, (sx, sy)))
        came = {}
        gscore = { (sx, sy): 0 }

        # 8-connected moves
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1),
                 (-1, -1), (-1, 1), (1, -1), (1, 1)]

        while open_heap:
            _, cost, cur = heapq.heappop(open_heap)
            if cur == (gx, gy):
                # reconstruct
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                path.reverse()
                return path

            cx, cy = cur
            for dx, dy in moves:
                nx = cx + dx
                ny = cy + dy
                if not (0 <= nx < self.w and 0 <= ny < self.h):
                    continue
                if blocked[ny, nx]:
                    continue
                if self.grid[ny, nx] == -1:
                    continue  # do not plan through unknown
                step = 14 if dx != 0 and dy != 0 else 10
                ncost = cost + step
                if ncost < gscore.get((nx, ny), 1e18):
                    gscore[(nx, ny)] = ncost
                    came[(nx, ny)] = (cx, cy)
                    heapq.heappush(open_heap, (ncost + 10 * h(nx, ny), ncost, (nx, ny)))

        return []

    # -------- control --------
    def publish_cmd(self, lin: float, ang: float):
        msg = Twist()
        msg.linear.x = float(lin)
        msg.angular.z = float(ang)
        self.cmd_pub.publish(msg)

    def front_distance(self) -> float:
        if self.scan is None:
            return float("inf")
        # min in front sector about 60 degrees
        ang_min = self.scan.angle_min
        inc = self.scan.angle_increment
        rng = self.scan.ranges
        n = len(rng)
        best = float("inf")
        for i in range(n):
            a = ang_min + i * inc
            if abs(a) <= (math.radians(30.0)):
                r = rng[i]
                if (not math.isinf(r)) and r > 0.0:
                    best = min(best, r)
        return best

    def follow_path(self):
        if not self.path_world or self.path_i >= len(self.path_world):
            self.publish_cmd(0.0, 0.0)
            return

        xg, yg = self.path_world[self.path_i]

        dx = xg - self.pose.x
        dy = yg - self.pose.y
        dist = math.hypot(dx, dy)
        
        goal_tol = float(self.get_parameter("goal_tolerance").value)

        if self.goal_world is not None:
            gx, gy = self.goal_world
            dist_goal = math.hypot(gx - self.pose.x, gy - self.pose.y)
            if dist_goal < goal_tol:
                self.get_logger().info(
                    f"Goal reached dist_goal={dist_goal:.2f} pose=({self.pose.x:.2f},{self.pose.y:.2f}) goal=({gx:.2f},{gy:.2f})"
                )
                self.path_world = []
                self.path_i = 0
                self.current_goal = None
                self.goal_world = None
                self.publish_cmd(0.0, 0.0)
                return


        # advance waypoint
        if dist < 0.20 and self.path_i < len(self.path_world) - 1:
            self.path_i += 1
            return

        target_yaw = math.atan2(dy, dx)
        err = target_yaw - self.pose.yaw
        while err > math.pi:
            err -= 2.0 * math.pi
        while err < -math.pi:
            err += 2.0 * math.pi

        lin = float(self.get_parameter("linear_speed").value)
        ang_max = float(self.get_parameter("angular_speed").value)
        kp = float(self.get_parameter("kp_yaw").value)
        turn_in_place_angle = float(self.get_parameter("turn_in_place_angle").value)

        # turn command
        ang_cmd = clamp(kp * err, -ang_max, ang_max)

        # rotate in place if misaligned, prevents circles
        if abs(err) > turn_in_place_angle:
            self.publish_cmd(0.0, ang_cmd)
            return

        # otherwise drive forward while correcting
        lin_cmd = lin * clamp(1.0 - abs(err) / turn_in_place_angle, 0.2, 1.0)
        self.publish_cmd(lin_cmd, ang_cmd)


    def publish_map(self):
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "odom"

        info = MapMetaData()
        info.resolution = float(self.res)
        info.width = int(self.w)
        info.height = int(self.h)
        info.origin.position.x = float(self.origin_x)
        info.origin.position.y = float(self.origin_y)
        info.origin.position.z = 0.0
        info.origin.orientation.w = 1.0
        msg.info = info

        msg.data = self.grid.astype(np.int8).flatten().tolist()
        self.map_pub.publish(msg)

    # -------- main step --------
    def step(self):
        # 1. update map
        self.update_grid_from_scan()

        # publish map at low rate
        if (self.get_clock().now().nanoseconds // 1_000_000_000) % 1 == 0:
            self.publish_map()

        # need pose and scan
        if not self.have_pose or self.scan is None:
            self.publish_cmd(0.0, 0.0)
            return

        # reactive safety and obstacle avoidance
        obs_stop = float(self.get_parameter("obstacle_distance").value)
        safe = float(self.get_parameter("safe_distance").value)
        turn_speed = float(self.get_parameter("avoid_turn_speed").value)
        max_blocked = int(self.get_parameter("blocked_replan_steps").value)

        front = self.sector_min(-math.radians(30), math.radians(30))
        left  = self.sector_min(math.radians(30),  math.radians(90))
        right = self.sector_min(-math.radians(90), -math.radians(30))

        # hard stop zone: rotate away but DO NOT erase the path immediately
        if front < obs_stop:
            self.blocked_steps += 1
            ang = turn_speed if left > right else -turn_speed
            self.publish_cmd(0.0, ang)

            # if blocked too long, clear path and force a replan
            if self.blocked_steps >= max_blocked:
                self.get_logger().warn("Blocked too long. Clearing path and replanning.")
                self.path_world = []
                self.path_i = 0
                self.blocked_steps = 0
            return

        # near obstacle zone: slow down a bit by reducing linear speed later
        self.blocked_steps = 0


        # 2. if we have a path, follow it
        if self.path_world:
            # check goal reached
            if self.path_i >= len(self.path_world):
                self.path_world = []
            else:
                self.follow_path()
                return

        # 3. plan to a new frontier
        blocked = self.inflated_obstacles_mask()
        frontiers = self.find_frontiers()
        if not frontiers:
            self.get_logger().info("No frontiers remain. Saving map and stopping.")
            self.save_map_to_pgm_yaml(reason="no_frontiers")
            self.publish_cmd(0.0, 0.0)
            return

        goal = self.choose_frontier(frontiers, blocked)
        if goal is None:
            self.get_logger().warn("No valid frontier after filtering. Saving map and stopping.")
            self.save_map_to_pgm_yaml(reason="no_frontiers")
            self.publish_cmd(0.0, 0.0)
            return

        start = self.world_to_grid(self.pose.x, self.pose.y)
        if start is None:
            self.publish_cmd(0.0, 0.0)
            return

        path = self.astar(start, goal, blocked)
        
        self.current_goal = goal
        self.goal_world = self.grid_to_world(goal[0], goal[1])
        self.path_world = [self.grid_to_world(x, y) for (x, y) in path]
        self.path_i = 0
        self.publish_goal_and_path()

        if not path:
            self.failed_goals[goal] = self.failed_goals.get(goal, 0) + 1
            if self.failed_goals[goal] >= int(self.get_parameter("max_goal_failures").value):
                self.get_logger().warn("Too many failed goals. Stopping.")
                self.save_map_to_pgm_yaml(reason="no_frontiers")
                self.publish_cmd(0.0, 0.0)
            return

        # convert path to world waypoints
        self.current_goal = goal
        self.path_world = [self.grid_to_world(x, y) for (x, y) in path]
        self.path_i = 0
        self.get_logger().info(f"Planned to frontier cell {goal}, path length {len(path)}")


def main(args=None):
    rclpy.init(args=args)
    node = NoSlamFrontierExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_cmd(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
