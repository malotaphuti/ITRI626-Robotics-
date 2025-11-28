#Experiment 2: Q-Learning with Expanded State-Action Space for a Walking Robot

import runloop, motor, distance_sensor
from hub import light_matrix, port
import random
import time

# ===== Q-LEARNING PARAMETERS =====
ALPHA = 0.2    # Learning rate
GAMMA = 0.9    # Discount factor
EPSILON = 0.3# Exploration rate
EPISODES = 20# Number of training episodes

# Q-table: stores learned values for [state, action] pairs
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
}

# ===== EXPERIMENT 2: EXPANDED STATE-ACTION SPACE =====
# STATE SPACE (4 states based on distance ranges):
# State 0: VERY FAR (distance > 150mm)
# State 1: FAR (100mm < distance <= 150mm)
# State 2: MEDIUM (50mm < distance <= 100mm)
# State 3: CLOSE (distance <= 50mm)
#
# ACTION SPACE (5 actions with varied step sizes):
# Action 0: TINY_STEP (10° - very cautious)
# Action 1: SMALL_STEP (20° - cautious)
# Action 2: MEDIUM_STEP (30° - balanced)
# Action 3: LARGE_STEP (40° - aggressive)
# Action 4: HUGE_STEP (50° - very aggressive)
#
# REWARD FUNCTION:
# +60: Reached target (distance < 50mm)
# +25: Moving closer to target
# +15: Getting very close (distance < 70mm)
# +10: Maintaining good distance (50-100mm)
# -15: Moving away from target
# -25: Too close collision risk (< 30mm)
# -10: Lost target

def get_state(distance):
    """Convert distance to discrete state (4 states)"""
    if distance == -1:
        return 3# Treat as CLOSE (be cautious)
    elif distance > 150:
        return 0# VERY FAR
    elif distance > 100:
        return 1# FAR
    elif distance > 50:
        return 2# MEDIUM
    else:
        return 3# CLOSE

def get_q_value(state, action):
    """Get Q-value for state-action pair (initialize to 0 if new)"""
    if (state, action) not in q_table:
        q_table[(state, action)] = 0.0
    return q_table[(state, action)]

def choose_action(state):
    """Epsilon-greedy action selection"""
    if random.random() < EPSILON:
        return random.randint(0, 4)
    else:
        q_values = [get_q_value(state, a) for a in range(5)]
        max_q = max(q_values)
        best_actions = [a for a in range(5) if q_values[a] == max_q]
        return random.choice(best_actions)

def update_q_value(state, action, reward, next_state):
    """Update Q-table using Q-learning formula"""
    current_q = get_q_value(state, action)
    max_next_q = max([get_q_value(next_state, a) for a in range(5)])
    new_q = current_q + ALPHA * (reward + GAMMA * max_next_q - current_q)

    # Track Q-value change for convergence analysis
    q_change = abs(new_q - current_q)

    q_table[(state, action)] = new_q
    return q_change

async def execute_action(action, legspeed):
    """
    Execute walking action using BOTH legs
    Action 0: Tiny step (10°)
    Action 1: Small step (20°)
    Action 2: Medium step (30°)
    Action 3: Large step (40°)
    Action 4: Huge step (50°)
    """
    Lup = 150
    Rup = -150
    Level = 0

    if action == 0:# TINY_STEP
        Lfwd, Lbwd = 10, -10
        Rfwd, Rbwd = -10, 10
    elif action == 1:# SMALL_STEP
        Lfwd, Lbwd = 20, -20
        Rfwd, Rbwd = -20, 20
    elif action == 2:# MEDIUM_STEP
        Lfwd, Lbwd = 30, -30
        Rfwd, Rbwd = -30, 30
    elif action == 3:# LARGE_STEP
        Lfwd, Lbwd = 40, -40
        Rfwd, Rbwd = -40, 40
    else:# action == 4, HUGE_STEP
        Lfwd, Lbwd = 50, -50
        Rfwd, Rbwd = -50, 50

    # LEFT LEG CYCLE
    await motor.run_to_absolute_position(port.C, Lup, legspeed)
    await motor.run_to_absolute_position(port.A, Lfwd, legspeed)
    await motor.run_to_absolute_position(port.C, Level, legspeed)
    await motor.run_to_absolute_position(port.A, Lbwd, legspeed)

    # RIGHT LEG CYCLE
    await motor.run_to_absolute_position(port.C, Rup, legspeed)
    await motor.run_to_absolute_position(port.B, Rfwd, legspeed)
    await motor.run_to_absolute_position(port.C, Level, legspeed)
    await motor.run_to_absolute_position(port.B, Rbwd, legspeed)

def calculate_reward(prev_distance, curr_distance):
    """Calculate reward based on distance change"""
    # Handle sensor errors
    if curr_distance == -1:
        return -10# Lost target penalty

    # SUCCESS: Reached target!
    if curr_distance < 50:
        return 60

    # DANGER: Too close, collision risk!
    if curr_distance < 30:
        return -25

    # GOOD: Getting very close to target
    if curr_distance < 70:
        reward = 15
    # MAINTAIN: Good distance range
    elif 50 <= curr_distance <= 100:
        reward = 10
    else:
        reward = 0

    # Check if moving closer or farther
    if prev_distance == -1:
        return reward# Can't compare, just return base reward

    if curr_distance < prev_distance:
        reward += 25# BONUS: Moving closer!
    else:
        reward -= 15# PENALTY: Moving away!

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
    legspeed = 720

    # Track overall training time
    training_start_time = time.ticks_ms()

    # ===== INITIAL MOTOR RESET =====
    print("=== RESETTING MOTORS ===")
    await light_matrix.write("RESET")
    motor.reset_relative_position(port.A, 0)
    motor.reset_relative_position(port.B, 0)
    motor.reset_relative_position(port.C, 0)
    await runloop.sleep_ms(200)

    await motor.run_to_absolute_position(port.A, 0, legspeed)
    await motor.run_to_absolute_position(port.B, 0, legspeed)
    await motor.run_to_absolute_position(port.C, 0, legspeed)
    await runloop.sleep_ms(500)

    # ===== DISPLAY EXPERIMENT INFO =====
    await light_matrix.write("EXP2")
    await runloop.sleep_ms(1500)

    print("\n=== EXPERIMENT 2: EXPANDED STATE-ACTION SPACE ===")
    print("State Space: 4 states (VERY FAR, FAR, MEDIUM, CLOSE)")
    print("Action Space: 5 actions (TINY, SMALL, MEDIUM, LARGE, HUGE steps)")
    print("Learning Rate (α):", ALPHA)
    print("Discount Factor (γ):", GAMMA)
    print("Exploration Rate (ε):", EPSILON)
    print("Episodes:", EPISODES)
    print("\n")

    # ===== WAIT FOR TARGET DETECTION =====
    print("Waiting for target...")
    distance = distance_sensor.distance(port.F)
    while distance > 200 or distance == -1:
        await runloop.sleep_ms(100)
        distance = distance_sensor.distance(port.F)

    print("Target detected at", distance, "mm")
    await light_matrix.write("GO")
    await runloop.sleep_ms(1000)

    # ===== Q-LEARNING TRAINING LOOP =====
    for episode in range(EPISODES):
        episode_start_time = time.ticks_ms()

        print("\n=== EPISODE", episode + 1, "/", EPISODES, "===")

        # Reset robot position
        await motor.run_to_absolute_position(port.A, 0, legspeed)
        await motor.run_to_absolute_position(port.B, 0, legspeed)
        await motor.run_to_absolute_position(port.C, 0, legspeed)
        await runloop.sleep_ms(300)

        # Get initial state
        distance = distance_sensor.distance(port.F)
        state = get_state(distance)

        total_reward = 0
        steps = 0
        max_steps = 15
        episode_q_changes = []
        episode_distances = []
        success = False

        # ===== EPISODE LOOP =====
        while steps < max_steps:
            prev_distance = distance

            # Choose and execute action
            action = choose_action(state)
            await execute_action(action, legspeed)
            await runloop.sleep_ms(100)

            # Observe new state
            distance = distance_sensor.distance(port.F)
            next_state = get_state(distance)

            # Track distance for metrics
            if distance != -1:
                episode_distances.append(distance)

            # Calculate reward
            reward = calculate_reward(prev_distance, distance)
            total_reward += reward

            # Update Q-table and track changes
            q_change = update_q_value(state, action, reward, next_state)
            episode_q_changes.append(q_change)

            # Display progress
            action_names = ["TINY", "SMALL", "MEDIUM", "LARGE", "HUGE"]
            state_names = ["VERY_FAR", "FAR", "MEDIUM", "CLOSE"]
            print("Step", steps+1, ": State=", state_names[state], "Action=", action_names[action],
                "Reward=", round(reward, 1), "Distance=", distance, "mm")

            # Check if reached target
            if distance < 50 and distance != -1:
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
        print("\n" + "="*85)
        print("Episode", episode+1, "Complete")
        print("="*85)
        print("| Total Reward | Steps | Time (s) | Avg Distance | Avg Q-Change |")
        print("|--------------|-------|----------|--------------|--------------|")

        reward_str = str(round(total_reward, 1))
        steps_str = str(steps)
        time_str = str(round(episode_duration_sec, 2))
        dist_str = str(round(avg_distance, 1))
        qchange_str = str(round(avg_q_change, 3))

        # Manual padding for alignment
        reward_pad = " " * (12 - len(reward_str)) + reward_str
        steps_pad = " " * (5 - len(steps_str)) + steps_str
        time_pad = " " * (8 - len(time_str)) + time_str
        dist_pad = " " * (12 - len(dist_str)) + dist_str
        qchange_pad = " " * (12 - len(qchange_str)) + qchange_str

        print("|", reward_pad, "|", steps_pad, "|", time_pad, "|", dist_pad, "|", qchange_pad, "|")
        print("="*85)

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

    # ===== DISPLAY LEARNED Q-TABLE =====
    print("\n=== LEARNED Q-TABLE ===")
    print("State    | Action    | Q-Value")
    print("----------|-------------|--------")

    state_names = ["VERY_FAR ", "FAR    ", "MEDIUM", "CLOSE    "]
    action_names = ["TINY_STEP", "SMALL_STEP ", "MEDIUM_STEP", "LARGE_STEP ", "HUGE_STEP"]

    for state in range(4):
        for action in range(5):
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
    print()
    print("CONVERGENCE_EPISODE =", performance_metrics['convergence_episode'])
    print("SUCCESS_RATE =", round(len(performance_metrics['success_episodes'])/EPISODES*100, 1))
    print("TOTAL_TRAINING_TIME =", round(total_training_time_sec, 1), "sec")

    # ===== RETURN TO ZERO =====
    print("\n=== TRAINING COMPLETE ===")
    await motor.run_to_absolute_position(port.A, 0, legspeed)
    await motor.run_to_absolute_position(port.B, 0, legspeed)
    await motor.run_to_absolute_position(port.C, 0, legspeed)
    await light_matrix.write("DONE")

runloop.run(main())