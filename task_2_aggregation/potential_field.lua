-- Aggregation (cohesion + separation + obstacle avoidance)
-- + connectivity maintenance (prevents groups drifting apart)

-- ================= parameters =================
local BASE_SPEED  = 7.0
local TURN_GAIN   = 7.0
local MAX_SPEED   = 12.0

-- IMPORTANT: In ARGoS foot-bot Lua, RAB range values are typically in *cm*.
-- So if your .argos rab_range="4" (4 meters), r.range is ~400 cm.
-- Therefore we set these radii in cm:
local R_SEP       = 25       -- 0.25 m  (too close -> separation)
local R_GOOD      = 32       -- 0.32 m  (desired spacing upper band)
local R_COH       = 120      -- 3.2  m  (cohesion neighborhood)
local R_MAX       = 180      -- 3.8  m  (ignore beyond this; must be <= rab_range*100)

local K_SEP       = 2.0      -- separation strength (slightly softer)
local K_COH       = 1.4      -- cohesion strength
local K_OBS       = 1.0      -- obstacle push (base)

-- Connectivity maintenance
local K_HOLD      = 2.2      -- pull toward closest neighbor if group is small
local D_TARGET    = 30       -- 0.30 m target spacing (in cm)
local SMALL_GROUP_MAX = 4    -- apply hold when neighbor_count <= this

-- Reacquire behavior when you just lost neighbors
local REACQUIRE_STEPS = 25
local NO_NEIGHBOR_TURN_PERIOD = 12

-- Force capping (prevents crazy spikes)
local MAX_FORCE   = 250.0
-- =============================================

local step_count = 0
local wander_turn = 0.0

local last_heading = 0.0
local steps_since_seen = 999999

local function clamp(x, lo, hi)
  if x < lo then return lo end
  if x > hi then return hi end
  return x
end

local function normalize_angle(a)
  while a > math.pi do a = a - 2*math.pi end
  while a < -math.pi do a = a + 2*math.pi end
  return a
end

local function clamp_vec(vx, vy, maxmag)
  local n = math.sqrt(vx*vx + vy*vy)
  if n > maxmag and n > 1e-9 then
    local s = maxmag / n
    return vx * s, vy * s
  end
  return vx, vy
end

function init()
  step_count = 0
  wander_turn = 0.0
  last_heading = 0.0
  steps_since_seen = 999999
end

function step()
  step_count = step_count + 1

  -- broadcast presence
  if robot.range_and_bearing and robot.range_and_bearing.set_data then
    robot.range_and_bearing.set_data(1, 1)
  end

  -- final steering vector
  local vx, vy = 0.0, 0.0

  -- cohesion (weighted centroid)
  local cx, cy = 0.0, 0.0
  local wsum = 0.0

  -- separation
  local sx, sy = 0.0, 0.0

  -- nearest neighbor info (for hold)
  local nearest_dist = 1e9
  local nearest_ux, nearest_uy = 0.0, 0.0
  local neighbor_count = 0

  -- obstacle vector (computed separately, applied with gain later)
  local ox, oy = 0.0, 0.0

  -- -------- neighbors from RAB ----------
  if robot.range_and_bearing then
    for _, r in ipairs(robot.range_and_bearing) do
      local dist = r.range
      local ang  = r.horizontal_bearing

      if dist and ang and dist > 0.0 and dist < R_MAX then
        neighbor_count = neighbor_count + 1

        local ux = math.cos(ang)
        local uy = math.sin(ang)

        if dist < nearest_dist then
          nearest_dist = dist
          nearest_ux, nearest_uy = ux, uy
        end

        -- Separation if too close (smooth + capped)
        if dist < R_SEP then
          -- Smooth linear push that grows as you get closer
          local t = (R_SEP - dist) / R_SEP           -- 0..1
          local mag = K_SEP * (0.5 + 2.0*t) * t      -- gentle far, stronger close
          sx = sx - mag * ux
          sy = sy - mag * uy
        end

        -- Cohesion only when too far (implement "do nothing" band up to R_GOOD)
        if dist > R_GOOD and dist < R_COH then
          -- Smooth ramp: 0 at R_GOOD -> 1 near R_COH
          local ramp = (dist - R_GOOD) / (R_COH - R_GOOD)
          ramp = clamp(ramp, 0.0, 1.0)

          -- Weight: closer neighbors still matter more, but in cm scale
          local w = ramp / (dist + 25.0)

          cx = cx + w * dist * ux
          cy = cy + w * dist * uy
          wsum = wsum + w
        end
      end
    end
  end

  -- -------- obstacle avoidance ----------
  local prox = robot.proximity or robot.footbot_proximity
  if prox then
    for _, p in ipairs(prox) do
      local val = p.value
      local ang = p.angle
      -- only front hemisphere so it doesn't "pull you away" from your group from behind
      if math.abs(ang) < (math.pi / 2.0) then
        ox = ox - val * math.cos(ang)
        oy = oy - val * math.sin(ang)
      end
    end
  end

  -- -------- neighbor handling ----------
  if neighbor_count == 0 then
    steps_since_seen = steps_since_seen + 1

    -- if we recently had neighbors, keep last direction for a bit to reconnect
    if steps_since_seen <= REACQUIRE_STEPS then
      local forward = BASE_SPEED * 0.7
      local turn = clamp(TURN_GAIN * last_heading, -MAX_SPEED, MAX_SPEED)
      robot.wheels.set_velocity(
        clamp(forward - turn, -MAX_SPEED, MAX_SPEED),
        clamp(forward + turn, -MAX_SPEED, MAX_SPEED)
      )
      return
    end

    -- otherwise random walk
    if (step_count % NO_NEIGHBOR_TURN_PERIOD) == 0 then
      wander_turn = (robot.random.uniform() * 2.0) - 1.0
    end
    local left  = clamp(BASE_SPEED - 4.0 * wander_turn, -MAX_SPEED, MAX_SPEED)
    local right = clamp(BASE_SPEED + 4.0 * wander_turn, -MAX_SPEED, MAX_SPEED)
    robot.wheels.set_velocity(left, right)
    return
  end

  -- We have neighbors
  steps_since_seen = 0

  -- Apply obstacle avoidance with reduced strength when neighbors exist
  -- (so obstacles don’t shred clusters)
  local obs_gain = K_OBS * 0.55
  vx = vx + obs_gain * ox
  vy = vy + obs_gain * oy

  -- Add cohesion
  if wsum > 0.0 then
    vx = vx + K_COH * (cx / wsum)
    vy = vy + K_COH * (cy / wsum)
  end

  -- Add separation
  vx = vx + sx
  vy = vy + sy

  -- Connectivity maintenance: if group is small, actively hold to nearest neighbor
  if neighbor_count <= SMALL_GROUP_MAX and nearest_dist < 1e9 then
    local err = (nearest_dist - D_TARGET) -- positive if too far -> pull in
    if err > 0.0 then
      local mag = K_HOLD * err / D_TARGET
      vx = vx + mag * nearest_ux
      vy = vy + mag * nearest_uy
    end
  end

  -- Cap force so forward scaling stays sane
  vx, vy = clamp_vec(vx, vy, MAX_FORCE)

  -- Steer toward resulting vector
  local heading = normalize_angle(math.atan2(vy, vx))
  last_heading = heading

  -- Keep forward mostly constant; slow down a bit on sharp turns
  local turn_abs = math.abs(heading)
  local forward = BASE_SPEED * clamp(1.0 - 0.7 * (turn_abs / math.pi), 0.25, 1.0)

  local turn = clamp(TURN_GAIN * heading, -MAX_SPEED, MAX_SPEED)
  local left  = clamp(forward - turn, -MAX_SPEED, MAX_SPEED)
  local right = clamp(forward + turn, -MAX_SPEED, MAX_SPEED)

  robot.wheels.set_velocity(left, right)
end

function reset()
  init()
end

function destroy()
end

