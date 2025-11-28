
# Experiment# 3: Obstacle-Aware Q-Learning for a Walking Robot
import runloop, motor, distance_sensor
from hub import light_matrix, port, motion_sensor
import random
import time

# Q-Learning Parameters
ALPHA = 0.15# Learning rate (increased for faster learning)
GAMMA = 0.9# Discount factor
EPSILON = 0.25# Exploration rate (increased for obstacle exploration)
EPISODES = 25# Number of learning episodes

# Q-table: [state][action] = Q-value
q_table = {}

# ===== PERFORMANCE METRICS STORAGE =====
performance_metrics = {
    'episode_rewards': [],
    'episode_steps': [],
    'episode_times': [],
    'convergence_episode': -1,
    'success_episodes': [],
    'avg_distance_per_episode': [],
    'q_value_changes': [],
    'obstacles_avoided_per_episode': [],
    'safe_paths_found_per_episode': [],
    'efficient_turns_per_episode': [],
}

# ===== EXPERIMENT 3: OBSTACLE-AWARE Q-LEARNING =====
# STATE SPACE (9 states - distance + orientation + obstacle):
# Distance: FAR(0), MEDIUM(1), CLOSE(2)
# Orientation: STRAIGHT(0), TURNING(1), OBSTACLE(2)
# States: 0-8 representing combinations

# ACTION SPACE (7 actions including obstacle avoidance):
# Action 0: Small step forward (20°)
# Action 1: Medium step forward (30°)
# Action 2: Large step forward (40°)
# Action 3: Turn left 45° (find safe path)
# Action 4: Turn right 45° (find safe path)
# Action 5: Turn left 90° (major direction change)
# Action 6: Turn right 90° (major direction change)

# REWARD FUNCTION:
# +30: Found safe path after obstacle
# +25: Reached target (distance < 50mm)
# +20: Moving straight forward efficiently
# +15: Moving closer while staying straight
# +10: Successfully avoiding obstacle
# +5: Correcting orientation
# -5: Moving away or mild turning
# -10: Unnecessary turning when path is clear
# -15: Lost target or excessive turning
# -20: Collision imminent (distance < 20mm)

OBSTACLE_THRESHOLD = 100# mm - distance to consider as obstacle
SAFE_DISTANCE = 150# mm - distance considered safe

def get_state(distance, yaw_change, obstacle_detected):
    """Convert distance, orientation, and obstacle to discrete state"""
    # Determine distance state
    if distance == -1:
        dist_state = 2# Treat as CLOSE/ERROR
    elif distance <= 50:
        dist_state = 2# CLOSE
    elif distance <= 150:
        dist_state = 1# MEDIUM
    else:
        dist_state = 0# FAR

    # Determine orientation/obstacle state
    if obstacle_detected:
        orient_state = 2# OBSTACLE detected
    elif abs(yaw_change) > 5:
        orient_state = 1# TURNING
    else:
        orient_state = 0# STRAIGHT

    # Combine: state = dist_state * 3 + orient_state (0-8)
    return dist_state * 3 + orient_state

def detect_obstacle(distance):
    """Check if obstacle is in path"""
    if distance == -1:
        return False
    return distance < OBSTACLE_THRESHOLD

def is_safe_distance(distance):
    """Check if current distance is safe"""
    if distance == -1:
        return False
    return distance >= SAFE_DISTANCE

def get_q_value(state, action):
    """Get Q-value for state-action pair"""
    if (state, action) not in q_table:
        q_table[(state, action)] = 0.0
    return q_table[(state, action)]

def choose_action(state, obstacle_detected):
    """Epsilon-greedy action selection with obstacle priority"""
    # If obstacle detected, prioritize turning actions (3, 4, 5, 6)
    if obstacle_detected and random.random() > 0.2:# 80% chance to turn when obstacle detected
        return random.choice([3, 4, 5, 6])

    # When no obstacle, prioritize forward actions (0, 1, 2)
    if not obstacle_detected and random.random() > 0.3:# 70% chance for forward when no obstacle
        return random.choice([0, 1, 2])

    if random.random() < EPSILON:
        return random.randint(0, 6)
    else:
        q_values = [get_q_value(state, a) for a in range(7)]
        max_q = max(q_values)
        best_actions = [a for a in range(7) if q_values[a] == max_q]

        # Prefer forward actions when multiple actions have same Q-value
        forward_actions = [a for a in best_actions if a in [0, 1, 2]]
        if forward_actions and not obstacle_detected:
            return random.choice(forward_actions)

        return random.choice(best_actions)

def update_q_value(state, action, reward, next_state):
    """Update Q-table using Q-learning formula"""
    current_q = get_q_value(state, action)
    max_next_q = max([get_q_value(next_state, a) for a in range(7)])
    new_q = current_q + ALPHA * (reward + GAMMA * max_next_q - current_q)

    # Track Q-value change for convergence analysis
    q_change = abs(new_q - current_q)

    q_table[(state, action)] = new_q
    return q_change

async def execute_action(action, legspeed):
    """Execute the chosen action with obstacle avoidance"""
    Lup = 150
    Rup = -170
    Level = 0

    if action == 0:# Small step forward - balanced
        Lfwd, Lbwd = 20, -20
        Rfwd, Rbwd = -20, 20
        cycles = 1
    elif action == 1:# Medium step forward - balanced
        Lfwd, Lbwd = 30, -30
        Rfwd, Rbwd = -30, 30
        cycles = 1
    elif action == 2:# Large step forward - balanced
        Lfwd, Lbwd = 40, -40
        Rfwd, Rbwd = -40, 40
        cycles = 1
    elif action == 3:# Turn left 45° - multiple small turns
        Lfwd, Lbwd = -35, -5
        Rfwd, Rbwd = -35, -5
        cycles = 2
    elif action == 4:# Turn right 45° - multiple small turns
        Lfwd, Lbwd = 35, 5
        Rfwd, Rbwd = 35, 5
        cycles = 2
    elif action == 5:# Turn left 90° - major direction change
        Lfwd, Lbwd = -40, 0
        Rfwd, Rbwd = -40, 0
        cycles = 3
    elif action == 6:# Turn right 90° - major direction change
        Lfwd, Lbwd = 40, 0
        Rfwd, Rbwd = 40, 0
        cycles = 3
    else:
        return

    # Execute walking cycle (multiple times for turns)
    for _ in range(cycles):
        # LEFT SIDE STEP
        await motor.run_to_absolute_position(port.C, Lup, legspeed)
        await motor.run_to_absolute_position(port.A, Lfwd, legspeed)
        await motor.run_to_absolute_position(port.C, Level, legspeed)
        await motor.run_to_absolute_position(port.A, Lbwd, legspeed)
        # RIGHT SIDE STEP
        await motor.run_to_absolute_position(port.C, Rup, legspeed)
        await motor.run_to_absolute_position(port.B, Rfwd, legspeed)
        await motor.run_to_absolute_position(port.C, Level, legspeed)
        await motor.run_to_absolute_position(port.B, Rbwd, legspeed)

async def reverse_and_turn(legspeed, turn_direction):
    """Reverse significantly and then turn in the chosen direction"""
    print(">>> Significant reverse and turn maneuver...")

    # More substantial reverse movement pattern
    Lfwd, Lbwd = -40, 40# Increased for more reverse
    Rfwd, Rbwd = 40, -40# Increased for more reverse

    Lup = 150
    Rup = -170
    Level = 0

    # Execute 3 reverse cycles (reduced from 4 for faster recovery)
    for _ in range(3):
        # LEFT SIDE STEP (reverse)
        await motor.run_to_absolute_position(port.C, Lup, legspeed)
        await motor.run_to_absolute_position(port.A, Lfwd, legspeed)
        await motor.run_to_absolute_position(port.C, Level, legspeed)
        await motor.run_to_absolute_position(port.A, Lbwd, legspeed)
        # RIGHT SIDE STEP (reverse)
        await motor.run_to_absolute_position(port.C, Rup, legspeed)
        await motor.run_to_absolute_position(port.B, Rfwd, legspeed)
        await motor.run_to_absolute_position(port.C, Level, legspeed)
        await motor.run_to_absolute_position(port.B, Rbwd, legspeed)

    # Now execute the turn in the chosen direction
    if turn_direction == 5:# Turn left 90°
        print(">>> Executing left turn after reverse")
        await execute_action(5, legspeed)
    else:# Turn right 90°
        print(">>> Executing right turn after reverse")
        await execute_action(6, legspeed)

    print(">>> Reverse and turn complete")

async def quick_scan_and_escape(legspeed):
    """Perform a quick scan and escape maneuver without excessive movement"""
    print(">>> Performing quick scan for escape path...")

    # Store initial distances
    initial_distance = distance_sensor.distance(port.F)

    # Quick scan to left (turn left 60°)
    await execute_action(3, legspeed)# Turn left 45°
    await execute_action(3, legspeed)# Additional turn for 90° total
    await runloop.sleep_ms(200)
    left_distance = distance_sensor.distance(port.F)

    # Return to center and scan right
    await execute_action(4, legspeed)# Turn right 45° back
    await execute_action(4, legspeed)# Turn right 45° more
    await runloop.sleep_ms(200)
    right_distance = distance_sensor.distance(port.F)

    # Return to center
    await execute_action(3, legspeed)# Turn left 45° back to center

    print(">>> Quick Scan - Left:", left_distance, "mm | Right:", right_distance, "mm | Front:", initial_distance, "mm")

    # Determine the best escape direction
    if left_distance == -1 and right_distance == -1:
        return 5# Turn left 90° (default)
    elif left_distance == -1:
        return 6# Turn right 90°
    elif right_distance == -1:
        return 5# Turn left 90°
    elif left_distance > right_distance and left_distance > OBSTACLE_THRESHOLD:
        return 5# Turn left 90° (more space)
    elif right_distance > OBSTACLE_THRESHOLD:
        return 6# Turn right 90° (more space)
    else:
        # If both sides are blocked, choose the one with more space
        return 5 if left_distance > right_distance else 6

def calculate_reward(prev_distance, curr_distance, prev_yaw, curr_yaw, obstacle_avoided, found_safe_path, action, efficient_turn=False):
    """Calculate reward based on distance, orientation, and obstacle interaction"""
    yaw_change = abs(curr_yaw - prev_yaw)

    # Found safe path after avoiding obstacle - HIGHEST REWARD
    if found_safe_path:
        return 30

    # Efficient turn bonus
    if efficient_turn:
        return 20

    # Bonus for moving straight forward efficiently
    if action in [0, 1, 2] and yaw_change < 2 and not obstacle_avoided:
        return 20

    # Penalty for unnecessary turning when path is clear
    if action in [3, 4, 5, 6] and prev_distance > SAFE_DISTANCE and not obstacle_avoided:
        return -10

    # Collision imminent - highest penalty
    if curr_distance != -1 and curr_distance < 20:
        return -20

    # Hit obstacle - high penalty
    if curr_distance != -1 and curr_distance < 40:
        return -10

    # Successfully avoided obstacle and moving away
    if obstacle_avoided and curr_distance > prev_distance:
        return 10

    # Handle sensor errors
    if curr_distance == -1:
        if prev_distance != -1:
            return -15# Lost target
        else:
            return -5# Still lost

    if prev_distance == -1:
        return 5# Found target again

    # Reached target
    if curr_distance < 50:
        return 25

    # Base reward for distance change
    if curr_distance < prev_distance:
        reward = 15# Moving closer
    else:
        reward = -5# Moving away

    # Bonus/penalty for orientation
    if yaw_change < 3:
        reward += 5# Bonus for staying straight
    elif yaw_change > 15:
        reward -= 10# Penalty for excessive turning

    return reward

def check_convergence(episode):
    """Check if Q-values have converged (changes are minimal)"""
    if episode < 5:# Need at least 5 episodes
        return False

    # Check last 3 episodes for small Q-value changes
    recent_changes = performance_metrics['q_value_changes'][-3:]
    avg_change = sum(recent_changes) / len(recent_changes)

    # Convergence threshold: average change < 0.5
    return avg_change < 0.5

async def main():
    legspeed = 850

    # Track overall training time
    training_start_time = time.ticks_ms()

    # Zero all motors
    await motor.run_to_absolute_position(port.A, 0, legspeed)
    await motor.run_to_absolute_position(port.B, 0, legspeed)
    await motor.run_to_absolute_position(port.C, 0, legspeed)

    # Reset orientation sensor
    motion_sensor.reset_yaw(0)
    await light_matrix.write("Q-OBS")
    await runloop.sleep_ms(2000)

    print("\n=== EXPERIMENT 3: OBSTACLE-AWARE Q-LEARNING ===")
    print("State Space: 9 states (3 distance x 3 conditions)")
    print("Action Space: Fwd(0-2), Turn45(3-4), Turn90(5-6)")
    print("Learning Rate (α):", ALPHA)
    print("Discount Factor (γ):", GAMMA)
    print("Exploration Rate (ε):", EPSILON)
    print("Obstacle Threshold:", OBSTACLE_THRESHOLD, "mm")
    print("Safe Distance:", SAFE_DISTANCE, "mm")
    print("Episodes:", EPISODES)
    print("\n")

    # Wait for initial target detection
    print("Waiting for target...")
    distance = distance_sensor.distance(port.F)
    while distance > 200 or distance == -1:
        await runloop.sleep_ms(100)
        distance = distance_sensor.distance(port.F)

    print("Target detected at", distance, "mm")
    await light_matrix.write("GO")
    await runloop.sleep_ms(1000)

    # Q-LEARNING LOOP
    for episode in range(EPISODES):
        episode_start_time = time.ticks_ms()

        print("\n=== EPISODE", episode + 1, "/", EPISODES, "===")

        # Reset robot position and orientation
        await motor.run_to_absolute_position(port.A, 0, legspeed)
        await motor.run_to_absolute_position(port.B, 0, legspeed)
        await motor.run_to_absolute_position(port.C, 0, legspeed)
        motion_sensor.reset_yaw(0)
        await runloop.sleep_ms(500)

        # Get initial state
        distance = distance_sensor.distance(port.F)
        yaw = motion_sensor.tilt_angles()[0]
        obstacle = detect_obstacle(distance)
        state = get_state(distance, 0, obstacle)

        total_reward = 0
        steps = 0
        max_steps = 25
        obstacles_avoided = 0
        safe_paths_found = 0
        efficient_turns = 0
        consecutive_forward_actions = 0
        episode_q_changes = []
        episode_distances = []
        success = False

        # Episode loop
        while steps < max_steps:
            prev_distance = distance
            prev_yaw = yaw
            prev_obstacle = obstacle

            # If obstacle detected, perform quick escape maneuver
            if obstacle:
                await light_matrix.write("ESC")
                print(">>> OBSTACLE DETECTED! Initiating quick escape...")
                consecutive_forward_actions = 0

                # Quick scan for the best escape direction
                turn_direction = await quick_scan_and_escape(legspeed)

                # Perform reverse and turn
                await reverse_and_turn(legspeed, turn_direction)

                action = turn_direction
                efficient_turns += 1
                print(">>> Escape maneuver completed with turn:", "LEFT" if action == 5 else "RIGHT")
            else:
                # Normal action selection with forward bias
                action = choose_action(state, obstacle)

                # Track consecutive forward actions
                if action in [0, 1, 2]:
                    consecutive_forward_actions += 1
                else:
                    consecutive_forward_actions = 0

                # If we've been moving forward successfully, strongly prefer to continue
                if consecutive_forward_actions >= 3 and random.random() < 0.8:
                    action = random.choice([0, 1, 2])# 80% chance to continue forward

                await execute_action(action, legspeed)

            # Small delay for sensor stabilization
            await runloop.sleep_ms(150)

            # Observe new state
            distance = distance_sensor.distance(port.F)
            yaw = motion_sensor.tilt_angles()[0]
            yaw_change = abs(yaw - prev_yaw)
            obstacle = detect_obstacle(distance)

            # Track distance for metrics
            if distance != -1:
                episode_distances.append(distance)

            # Track obstacle avoidance
            obstacle_avoided = prev_obstacle and not obstacle
            if obstacle_avoided:
                obstacles_avoided += 1
                print(">>> Obstacle avoided!")

            # Check if found safe path (was in obstacle state, now safe)
            found_safe_path = prev_obstacle and is_safe_distance(distance)
            if found_safe_path:
                safe_paths_found += 1
                await light_matrix.write("SAFE")
                print(">>> SAFE PATH FOUND!")

            next_state = get_state(distance, yaw_change, obstacle)

            # Calculate reward with efficient turn bonus
            efficient_turn_bonus = (efficient_turns > 0 and obstacle_avoided)
            reward = calculate_reward(prev_distance, distance, prev_yaw, yaw, obstacle_avoided, found_safe_path, action, efficient_turn_bonus)
            total_reward += reward

            # Update Q-table and track changes
            q_change = update_q_value(state, action, reward, next_state)
            episode_q_changes.append(q_change)

            action_names = ["SmF", "MdF", "LgF", "L45", "R45", "L90", "R90"]
            state_names = [
                "FAR-STR", "FAR-TRN", "FAR-OBS",
                "MED-STR", "MED-TRN", "MED-OBS",
                "CLS-STR", "CLS-TRN", "CLS-OBS"
            ]
            print("Step", steps+1, ": State=", state_names[state], "Action=", action_names[action],
                "Reward=", round(reward, 1), "Distance=", distance, "mm", "OBS=", obstacle, "CFA=", consecutive_forward_actions)

            # Check if reached target safely
            if distance < 50 and distance != -1 and not obstacle:
                print("*** TARGET REACHED! ***")
                success = True
                await light_matrix.write("WIN")
                await runloop.sleep_ms(1000)
                break

            # Check if lost target
            if distance == -1:
                print("*** LOST TARGET ***")
                break

            state = next_state
            steps += 1

        # ===== RECORD EPISODE METRICS =====
        episode_end_time = time.ticks_ms()
        episode_duration = time.ticks_diff(episode_end_time, episode_start_time)
        episode_duration_sec = episode_duration / 1000.0

        performance_metrics['episode_rewards'].append(total_reward)
        performance_metrics['episode_steps'].append(steps)
        performance_metrics['episode_times'].append(episode_duration_sec)
        performance_metrics['obstacles_avoided_per_episode'].append(obstacles_avoided)
        performance_metrics['safe_paths_found_per_episode'].append(safe_paths_found)
        performance_metrics['efficient_turns_per_episode'].append(efficient_turns)

        if success:
            performance_metrics['success_episodes'].append(episode + 1)

        # Average distance maintained during episode
        avg_distance = sum(episode_distances) / len(episode_distances) if episode_distances else -1
        performance_metrics['avg_distance_per_episode'].append(avg_distance)

        # Average Q-value change for convergence tracking
        avg_q_change = sum(episode_q_changes) / len(episode_q_changes) if episode_q_changes else 0
        performance_metrics['q_value_changes'].append(avg_q_change)

        # Check for convergence
        if performance_metrics['convergence_episode'] == -1 and check_convergence(episode):
            performance_metrics['convergence_episode'] = episode + 1
            print("*** CONVERGENCE DETECTED AT EPISODE", episode + 1, "***")

        # Episode summary in tabular format
        print("\n" + "="*100)
        print("Episode", episode+1, "Complete")
        print("="*100)
        print("| Total Reward | Steps | Time (s) | Avg Distance | Avg Q-Change | Obs Avoided | Safe Paths | Efficient Turns |")
        print("|--------------|-------|----------|--------------|--------------|-------------|------------|-----------------|")

        reward_str = str(round(total_reward, 1))
        steps_str = str(steps)
        time_str = str(round(episode_duration_sec, 2))
        dist_str = str(round(avg_distance, 1))
        qchange_str = str(round(avg_q_change, 3))
        obs_str = str(obstacles_avoided)
        safe_str = str(safe_paths_found)
        eff_str = str(efficient_turns)

        # Manual padding for alignment
        reward_pad = " " * (12 - len(reward_str)) + reward_str
        steps_pad = " " * (5 - len(steps_str)) + steps_str
        time_pad = " " * (8 - len(time_str)) + time_str
        dist_pad = " " * (12 - len(dist_str)) + dist_str
        qchange_pad = " " * (12 - len(qchange_str)) + qchange_str
        obs_pad = " " * (11 - len(obs_str)) + obs_str
        safe_pad = " " * (10 - len(safe_str)) + safe_str
        eff_pad = " " * (15 - len(eff_str)) + eff_str

        print("|", reward_pad, "|", steps_pad, "|", time_pad, "|", dist_pad, "|", qchange_pad, "|", obs_pad, "|", safe_pad, "|", eff_pad, "|")
        print("="*100)

        await light_matrix.write(str(episode + 1))
        await runloop.sleep_ms(800)

    # ===== CALCULATE FINAL METRICS =====
    training_end_time = time.ticks_ms()
    total_training_time = time.ticks_diff(training_end_time, training_start_time)
    total_training_time_sec = total_training_time / 1000.0

    # Calculate cumulative rewards
    cumulative_rewards = []
    cumulative = 0
    for reward in performance_metrics['episode_rewards']:
        cumulative += reward
        cumulative_rewards.append(cumulative)

    # ===== DISPLAY PERFORMANCE METRICS =====
    print("\n\n=== PERFORMANCE METRICS SUMMARY ===")
    print("=" * 50)
    print("OVERALL TRAINING:")
    print("Total Training Time:", round(total_training_time_sec, 1), "sec")
    print("Total Episodes:", EPISODES)
    print("Convergence Episode:", performance_metrics['convergence_episode'] if performance_metrics['convergence_episode'] != -1 else "Not achieved")
    print("Success Rate:", round(len(performance_metrics['success_episodes'])/EPISODES*100, 1), "%")
    print("Successful Episodes:", performance_metrics['success_episodes'])
    print()

    print("REWARD STATISTICS:")
    print("Total Cumulative Reward:", round(cumulative_rewards[-1], 1))
    print("Average Reward per Episode:", round(sum(performance_metrics['episode_rewards'])/EPISODES, 1))
    print("Max Reward:", round(max(performance_metrics['episode_rewards']), 1))
    print("Min Reward:", round(min(performance_metrics['episode_rewards']), 1))
    print()

    print("EFFICIENCY STATISTICS:")
    print("Average Steps per Episode:", round(sum(performance_metrics['episode_steps'])/EPISODES, 1))
    print("Average Time per Episode:", round(sum(performance_metrics['episode_times'])/EPISODES, 2), "sec")
    print("Average Distance Maintained:", round(sum(performance_metrics['avg_distance_per_episode'])/EPISODES, 1), "mm")
    print()

    print("ENVIRONMENT AWARENESS:")
    print("Total Obstacles Avoided:", sum(performance_metrics['obstacles_avoided_per_episode']))
    print("Total Safe Paths Found:", sum(performance_metrics['safe_paths_found_per_episode']))
    print("Total Efficient Turns:", sum(performance_metrics['efficient_turns_per_episode']))
    print("Avg Obstacles Avoided per Episode:", round(sum(performance_metrics['obstacles_avoided_per_episode'])/EPISODES, 1))
    print("Avg Safe Paths Found per Episode:", round(sum(performance_metrics['safe_paths_found_per_episode'])/EPISODES, 1))
    print()

    # ===== DISPLAY LEARNED Q-TABLE =====
    print("\n=== LEARNED Q-TABLE ===")
    print("State    | Action    | Q-Value")
    print("----------|-------------|--------")

    state_names = [
        "FAR-STR", "FAR-TRN", "FAR-OBS",
        "MED-STR", "MED-TRN", "MED-OBS",
        "CLS-STR", "CLS-TRN", "CLS-OBS"
    ]
    action_names = ["SmallF    ", "MedF    ", "LargeF    ", "Left45    ", "Right45    ", "Left90    ", "Right90    "]

    for state in range(9):
        for action in range(7):
            q_val = get_q_value(state, action)
            q_val_str = str(round(q_val, 2))
            print(state_names[state], "|", action_names[action], "|", q_val_str)

    # ===== EXPORT DATA FOR GRAPHING =====
    print("\n\n=== DATA FOR GRAPH GENERATION ===")
    print("Copy this data to create comparison graphs:")
    print()
    print("EPISODE_REWARDS =", performance_metrics['episode_rewards'])
    print("EPISODE_STEPS =", performance_metrics['episode_steps'])
    print("CUMULATIVE_REWARDS =", cumulative_rewards)
    print("EPISODE_TIMES =", performance_metrics['episode_times'])
    print("AVG_DISTANCES =", performance_metrics['avg_distance_per_episode'])
    print("Q_VALUE_CHANGES =", performance_metrics['q_value_changes'])
    print("OBSTACLES_AVOIDED =", performance_metrics['obstacles_avoided_per_episode'])
    print("SAFE_PATHS_FOUND =", performance_metrics['safe_paths_found_per_episode'])
    print("EFFICIENT_TURNS =", performance_metrics['efficient_turns_per_episode'])
    print()
    print("CONVERGENCE_EPISODE =", performance_metrics['convergence_episode'])
    print("SUCCESS_RATE =", round(len(performance_metrics['success_episodes'])/EPISODES*100, 1))
    print("TOTAL_TRAINING_TIME =", round(total_training_time_sec, 1), "sec")

    # Return to neutral
    await motor.run_to_absolute_position(port.A, 0, legspeed)
    await motor.run_to_absolute_position(port.B, 0, legspeed)
    await motor.run_to_absolute_position(port.C, 0, legspeed)
    await light_matrix.write("DONE")

runloop.run(main())


